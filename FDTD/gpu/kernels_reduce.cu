/*
*	Copyright (C) 2026 openEMS-GPU contributors
*
*	This program is free software: you can redistribute it and/or modify
*	it under the terms of the GNU General Public License as published by
*	the Free Software Foundation, either version 3 of the License, or
*	(at your option) any later version.
*
*	This program is distributed in the hope that it will be useful,
*	but WITHOUT ANY WARRANTY; without even the implied warranty of
*	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*	GNU General Public License for more details.
*
*	You should have received a copy of the GNU General Public License
*	along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

// Field energy for the end criteria: the device counterpart of the basic
// engine's branch of Engine_Interface_FDTD::CalcFastEnergy
// (engine_interface_fdtd.cpp), see gpu_energy_* in gpu_backend.h.
//
// Each term is the float square the CPU forms (GetVolt()*GetVolt() is a
// float product, flushed like the CPU engines flush) widened to double; the
// terms are summed in double. The CPU adds them one after another; here every
// thread adds its share in a fixed order, a block adds its threads' sums in a
// fixed tree, and a second one-block pass adds the blocks' sums in a fixed
// order and tree. The shape of the work depends only on the grid, so the
// result is the same bits on every call (no atomics), and the rounding error
// is a few ulp of double instead of the CPU's long chain.

#include "gpu_runtime.h"
#include "gpu_backend.h"

#include <new>

namespace
{

inline gpuStream_t to_stream(gpu_stream_t s)
{
	return reinterpret_cast<gpuStream_t>(s);
}

// Pass 1: a block is RED_BY warps-worth of rows; in each row (n,i,j) the
// RED_BX threads of one row stride over k, so the reads are coalesced.
const unsigned RED_BX = 32;
const unsigned RED_BY = 8;
const unsigned RED_THREADS = RED_BX * RED_BY;
// Blocks of pass 1 (fewer for a small grid). A constant, not derived from
// the device, so the result does not depend on the card it ran on.
const unsigned RED_MAX_BLOCKS = 1024;
// Pass 2: one block of this size adds the RED_MAX_BLOCKS partial sums.
const unsigned RED_FINAL_THREADS = 256;

// Fixed tree over the block's RED_THREADS (a power of two) sums in shared
// memory; s[0] and t[0] hold the totals afterwards.
__device__ void block_tree(double* s, double* t, unsigned tid, unsigned n)
{
	for (unsigned w = n / 2; w > 0; w /= 2)
	{
		__syncthreads();
		if (tid < w)
		{
			s[tid] = s[tid] + s[tid + w];
			t[tid] = t[tid] + t[tid + w];
		}
	}
}

// Sums over n < 3, i in [i_begin, i_begin+nxm), j < ny-1, k < nz-1.
// Row r enumerates (n, i_rel, j) as r = (n*nxm + i_rel)*(ny-1) + j.
__global__ void __launch_bounds__(RED_THREADS)
k_energy_partial(unsigned nx, unsigned i_begin, unsigned nxm, unsigned ny, unsigned nz, unsigned nzp, size_t rows,
				 const float* __restrict__ volt, const float* __restrict__ curr,
				 double* __restrict__ partial)
{
	__shared__ double s_e[RED_THREADS];
	__shared__ double s_h[RED_THREADS];
	const unsigned tid = threadIdx.y * RED_BX + threadIdx.x;
	const unsigned nym = ny - 1;
	const unsigned kend = nz - 1;
	const bool rows32 = rows <= 0xffffffffu;

	double e = 0.0, h = 0.0;
	for (size_t r = (size_t)blockIdx.x * RED_BY + threadIdx.y; r < rows; r += (size_t)gridDim.x * RED_BY)
	{
		size_t j, i, n;
		if (rows32)
		{
			const unsigned ru = (unsigned)r;
			const unsigned q = ru / nym;
			j = ru - q * nym;
			n = q / nxm;
			i = q - (unsigned)n * nxm;
		}
		else
		{
			const size_t q = r / nym;
			j = r - q * nym;
			n = q / nxm;
			i = q - n * nxm;
		}
		const size_t base = ((n * nx + (i_begin + i)) * ny + j) * nzp;
		for (unsigned k = threadIdx.x; k < kend; k += RED_BX)
		{
			const float v = volt[base + k];
			const float c = curr[base + k];
			const float v2 = v * v;	// the CPU's float product
			const float c2 = c * c;
			e += (double)v2;
			h += (double)c2;
		}
	}
	s_e[tid] = e;
	s_h[tid] = h;
	block_tree(s_e, s_h, tid, RED_THREADS);
	if (tid == 0)
	{
		partial[blockIdx.x] = s_e[0];
		partial[gridDim.x + blockIdx.x] = s_h[0];
	}
}

// Pass 2, one block: thread t adds partials t, t+RED_FINAL_THREADS, ... in
// that order, then the block tree. result = {E, H}.
__global__ void __launch_bounds__(RED_FINAL_THREADS)
k_energy_final(unsigned blocks, const double* __restrict__ partial, double* __restrict__ result)
{
	__shared__ double s_e[RED_FINAL_THREADS];
	__shared__ double s_h[RED_FINAL_THREADS];
	const unsigned tid = threadIdx.x;
	double e = 0.0, h = 0.0;
	for (unsigned b = tid; b < blocks; b += RED_FINAL_THREADS)
	{
		e += partial[b];
		h += partial[blocks + b];
	}
	s_e[tid] = e;
	s_h[tid] = h;
	block_tree(s_e, s_h, tid, RED_FINAL_THREADS);
	if (tid == 0)
	{
		result[0] = s_e[0];
		result[1] = s_h[0];
	}
}

} // namespace

struct gpu_energy_ws
{
	gpu_core_grid g;
	unsigned i_begin;
	unsigned nxm;
	size_t rows;		// 3*nxm*(ny-1), 0 if the grid has no cell
	unsigned blocks;	// pass-1 blocks
	double* d_partial;	// [2*blocks]: E sums, then H sums
	double* d_result;	// [2]
	double* h_result;	// [2], pinned if possible
	bool h_pinned;
	size_t bytes;
};

gpu_energy_ws* gpu_energy_create_range(const gpu_core_grid& g, unsigned i_begin, unsigned i_end)
{
	if (g.nzp < g.nz || g.nzp % GPU_CORE_ZPAD != 0 || i_begin > i_end || i_end > g.nx)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	gpu_energy_ws* w = new (std::nothrow) gpu_energy_ws();
	if (!w)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	w->g = g;
	w->i_begin = i_begin;
	w->nxm = i_end - i_begin;
	w->rows = (w->nxm > 0 && g.ny > 1 && g.nz > 1) ? (size_t)3 * w->nxm * (g.ny - 1) : 0;
	size_t groups = (w->rows + RED_BY - 1) / RED_BY;
	w->blocks = groups < RED_MAX_BLOCKS ? (unsigned)groups : RED_MAX_BLOCKS;
	if (w->blocks == 0)
		w->blocks = 1;
	size_t b_partial = 2 * (size_t)w->blocks * sizeof(double);
	size_t b_result = 2 * sizeof(double);
	if (!gpu_malloc((void**)&w->d_partial, b_partial) || !gpu_malloc((void**)&w->d_result, b_result))
	{
		gpu_energy_destroy(w);
		return NULL;
	}
	w->bytes = b_partial + b_result;
	// Pinned memory is an optimisation (an asynchronous 16-byte copy).
	w->h_pinned = gpu_try_malloc_host((void**)&w->h_result, b_result);
	if (!w->h_pinned)
	{
		w->h_result = new (std::nothrow) double[2];
		if (!w->h_result)
		{
			gpu_energy_destroy(w);
			GPU_CHECK(gpuErrorInvalidValue);
			return NULL;
		}
	}
	return w;
}

gpu_energy_ws* gpu_energy_create(const gpu_core_grid& g)
{
	return gpu_energy_create_range(g, 0, g.nx > 0 ? g.nx - 1 : 0);
}

void gpu_energy_destroy(gpu_energy_ws* w)
{
	if (!w)
		return;
	gpu_free(w->d_partial);
	gpu_free(w->d_result);
	if (w->h_pinned)
		gpu_free_host(w->h_result);
	else
		delete[] w->h_result;
	delete w;
}

size_t gpu_energy_device_bytes(const gpu_energy_ws* w)
{
	return w ? w->bytes : 0;
}

unsigned gpu_energy_blocks(const gpu_energy_ws* w)
{
	return w ? w->blocks : 0;
}

bool gpu_energy_sum(gpu_energy_ws* w, const float* volt, const float* curr, double* e, double* h,
					gpu_stream_t stream)
{
	if (!w || !e || !h)
		return GPU_CHECK(gpuErrorInvalidValue);
	*e = 0.0;
	*h = 0.0;
	if (w->rows == 0)
		return true;	// no cell: the CPU loop adds nothing either
	const gpu_core_grid& g = w->g;
	dim3 block(RED_BX, RED_BY, 1);
	k_energy_partial<<<w->blocks, block, 0, to_stream(stream)>>>(g.nx, w->i_begin, w->nxm, g.ny, g.nz, g.nzp, w->rows,
																volt, curr, w->d_partial);
	if (!GPU_CHECK_LAUNCH())
		return false;
	k_energy_final<<<1, RED_FINAL_THREADS, 0, to_stream(stream)>>>(w->blocks, w->d_partial, w->d_result);
	if (!GPU_CHECK_LAUNCH())
		return false;
	if (!gpu_memcpy_d2h(w->h_result, w->d_result, 2 * sizeof(double), stream) || !gpu_stream_sync(stream))
		return false;
	*e = w->h_result[0];
	*h = w->h_result[1];
	return true;
}
