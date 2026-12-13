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

// Frequency-domain field dumps on the device (see gpu_backend.h): the
// interpolation of Engine_Interface_FDTD (engine_interface_fdtd.cpp,
// GetRawInterpolatedField / GetRawInterpolatedDualField) and the DFT
// accumulation of ProcessFieldsFD::Process (processfields_fd.cpp), with the
// CPU's operations in the CPU's order. The library is compiled without FMA
// contraction.

#include "gpu_runtime.h"
#include "gpu_backend.h"

#include <cstring>
#include <new>
#include <vector>

namespace
{

inline gpuStream_t to_stream(gpu_stream_t s)
{
	return reinterpret_cast<gpuStream_t>(s);
}

const unsigned FD_BLOCK = 256;

struct fd_geom
{
	unsigned num[3];		// dump lines
	unsigned lines[3];		// grid lines
	size_t per;				// num0*num1*num2: values of one component
	size_t count;			// 3*per
	size_t comp;			// floats of one field component on the device
	size_t stride[2];		// device strides of x and y (z is 1)
	unsigned tpos[3];		// offsets of the line lists in the pos array
	unsigned tlen[3];		// offsets of the edge lengths in the table
	unsigned twa[3];		// ... of the weights wa
	unsigned twb[3];		// ... of the weights wb
	unsigned tnw[3];		// ... of node widths nw (for rotH, field == 5)
	unsigned mat_start[3];	// material sub-box origin
	unsigned mat_num[3];	// material sub-box extent
	size_t mat_comp;		// mat_num[0]*mat_num[1]*mat_num[2]
};

// Raw value evaluator matching Engine_Interface_FDTD::GetRawField / GetRawDualField:
//   FIELD 0 (E):    V / len
//   FIELD 1 (H):    I / dual_len
//   FIELD 2 (J):    V * kappa / len
//   FIELD 3 (D):    V * epsR / len
//   FIELD 4 (B):    I * mueR / dual_len
//   FIELD 5 (rotH): curl(I) / (nw[nP] * nw[nPP])
template <int FIELD>
__device__ inline double fd_raw_val(const float* __restrict__ field_all, const float* __restrict__ mat,
									const fd_geom& g, const double* __restrict__ tab, unsigned n, const unsigned* q)
{
	const size_t idx = q[0] * g.stride[0] + q[1] * g.stride[1] + q[2];
	if (FIELD == 5)
	{
		const unsigned nP = (n + 1) % 3, nPP = (n + 2) % 3;
		const size_t step[3] = {g.stride[0], g.stride[1], 1};
		const float* __restrict__ fp = field_all + nP * g.comp;
		const float* __restrict__ fpp = field_all + nPP * g.comp;
		const double area = tab[g.tnw[nP] + q[nP]] * tab[g.tnw[nPP] + q[nPP]];
		double value = (double)fpp[idx];
		value -= (double)fp[idx];
		if (q[nPP] > 0)
			value += (double)fp[idx - step[nPP]];
		if (q[nP] > 0)
			value -= (double)fpp[idx - step[nP]];
		return value / area;
	}
	const double delta = tab[g.tlen[n] + q[n]];
	if (delta == 0)
		return 0.0;
	const double value = (double)field_all[n * g.comp + idx];
	if (FIELD == 0 || FIELD == 1)
		return value / delta;
	if (!mat)
		return 0.0;
	const size_t mi = ((size_t)n * g.mat_num[0] + (q[0] - g.mat_start[0])) * g.mat_num[1] + (q[1] - g.mat_start[1]);
	const float mval = mat[mi * g.mat_num[2] + (q[2] - g.mat_start[2])];
	return value * (double)mval / delta;
}

// One thread per dump value (n, a, b, c): td = (float) the interpolated
// field at grid position (pos0[a], pos1[b], pos2[c]).
// Primary fields (E=0, J=2, D=3, rotH=5) use primary interpolation;
// Dual fields (H=1, B=4) use dual interpolation.
template <int FIELD, int INTERP>
__global__ void __launch_bounds__(FD_BLOCK)
k_fd_eval(fd_geom g, const unsigned* __restrict__ pos, const double* __restrict__ tab,
		  const float* __restrict__ field, const float* __restrict__ mat, float* __restrict__ td)
{
	const size_t o = (size_t)blockIdx.x * FD_BLOCK + threadIdx.x;
	if (o >= g.count)
		return;
	unsigned n, a, b, c;
	if (g.count <= 0xffffffffu)
	{
		const unsigned ou = (unsigned)o;
		const unsigned peru = (unsigned)g.per;
		n = ou / peru;
		unsigned r = ou - n * peru;
		if (g.num[2] == 1)
			c = 0;
		else
		{
			const unsigned q = r / g.num[2];
			c = r - q * g.num[2];
			r = q;
		}
		if (g.num[1] == 1)
		{
			b = 0;
			a = r;
		}
		else
		{
			a = r / g.num[1];
			b = r - a * g.num[1];
		}
	}
	else
	{
		n = (unsigned)(o / g.per);
		size_t r = o - (size_t)n * g.per;
		c = (unsigned)(r % g.num[2]);
		r /= g.num[2];
		b = (unsigned)(r % g.num[1]);
		a = (unsigned)(r / g.num[1]);
	}
	const unsigned p[3] = {pos[g.tpos[0] + a], pos[g.tpos[1] + b], pos[g.tpos[2] + c]};
	const unsigned nP = (n + 1) % 3, nPP = (n + 2) % 3;
	const bool is_dual = (FIELD == 1 || FIELD == 4);
	unsigned q[3] = {p[0], p[1], p[2]};
	double out;

	if (INTERP == 1 && !is_dual)	// Primary (E, J, D, rotH), node
	{
		if (p[n] == g.lines[n] - 1)	// only the lower value at the upper bound
		{
			--q[n];
			out = fd_raw_val<FIELD>(field, mat, g, tab, n, q);
		}
		else
		{
			const double delta = tab[g.tlen[n] + p[n]];
			out = fd_raw_val<FIELD>(field, mat, g, tab, n, q);
			if (delta == 0)
				out = 0;
			else if (p[n] != 0)	// only the upper value at the lower bound
			{
				--q[n];
				out = out * tab[g.twa[n] + p[n]] + fd_raw_val<FIELD>(field, mat, g, tab, n, q) * tab[g.twb[n] + p[n]];
			}
		}
	}
	else if (INTERP == 1)			// Dual (H, B), node
	{
		if (p[0] == g.lines[0] - 1 || p[1] == g.lines[1] - 1 || p[2] == g.lines[2] - 1 || p[nP] == 0 || p[nPP] == 0)
			out = 0;
		else
		{
			out = fd_raw_val<FIELD>(field, mat, g, tab, n, q);
			--q[nP];
			out += fd_raw_val<FIELD>(field, mat, g, tab, n, q);
			--q[nPP];
			out += fd_raw_val<FIELD>(field, mat, g, tab, n, q);
			++q[nP];
			out += fd_raw_val<FIELD>(field, mat, g, tab, n, q);
			out /= 4;
		}
	}
	else if (INTERP == 2 && !is_dual)	// Primary (E, J, D, rotH), cell
	{
		if (p[0] == g.lines[0] - 1 || p[1] == g.lines[1] - 1 || p[2] == g.lines[2] - 1)
			out = 0;
		else
		{
			out = fd_raw_val<FIELD>(field, mat, g, tab, n, q);
			++q[nP];
			out += fd_raw_val<FIELD>(field, mat, g, tab, n, q);
			++q[nPP];
			out += fd_raw_val<FIELD>(field, mat, g, tab, n, q);
			--q[nP];
			out += fd_raw_val<FIELD>(field, mat, g, tab, n, q);
			out /= 4;
		}
	}
	else if (INTERP == 2)			// Dual (H, B), cell
	{
		if (p[n] >= g.lines[n] - 1)
			out = 0;
		else
		{
			out = fd_raw_val<FIELD>(field, mat, g, tab, n, q);
			++q[n];
			out = out * tab[g.twa[n] + p[n]] + fd_raw_val<FIELD>(field, mat, g, tab, n, q) * tab[g.twb[n] + p[n]];
		}
	}
	else							// no interpolation
		out = fd_raw_val<FIELD>(field, mat, g, tab, n, q);

	td[o] = (float)out;
}

// One thread per dump value: for each frequency, the pending samples in
// order, acc += td * phasor as complex<float> += float * complex<float>
// (two products, two sums).
__global__ void __launch_bounds__(FD_BLOCK)
k_fd_accumulate(size_t count, unsigned nf, unsigned samples, const float* __restrict__ td,
				const float2* __restrict__ ph, float2* __restrict__ acc)
{
	const size_t o = (size_t)blockIdx.x * FD_BLOCK + threadIdx.x;
	if (o >= count)
		return;
	float t[GPU_FD_BATCH];
#pragma unroll
	for (unsigned s = 0; s < GPU_FD_BATCH; ++s)
		t[s] = s < samples ? td[s * count + o] : 0.0f;
	for (unsigned f = 0; f < nf; ++f)
	{
		float2 a = acc[f * count + o];
#pragma unroll
		for (unsigned s = 0; s < GPU_FD_BATCH; ++s)
			if (s < samples)
			{
				const float2 w = ph[s * nf + f];
				a.x = a.x + t[s] * w.x;
				a.y = a.y + t[s] * w.y;
			}
		acc[f * count + o] = a;
	}
}

typedef void (*fd_eval_fn)(fd_geom, const unsigned*, const double*, const float*, const float*, float*);

fd_eval_fn fd_eval_kernel(int field, int interp)
{
	static const fd_eval_fn k[6][3] = {
		{k_fd_eval<0, 0>, k_fd_eval<0, 1>, k_fd_eval<0, 2>},
		{k_fd_eval<1, 0>, k_fd_eval<1, 1>, k_fd_eval<1, 2>},
		{k_fd_eval<2, 0>, k_fd_eval<2, 1>, k_fd_eval<2, 2>},
		{k_fd_eval<3, 0>, k_fd_eval<3, 1>, k_fd_eval<3, 2>},
		{k_fd_eval<4, 0>, k_fd_eval<4, 1>, k_fd_eval<4, 2>},
		{k_fd_eval<5, 0>, k_fd_eval<5, 1>, k_fd_eval<5, 2>}};
	return k[field][interp];
}

size_t fd_count(const gpu_fd_dump& d)
{
	return (size_t)3 * d.num[0] * d.num[1] * d.num[2];
}

size_t fd_table_doubles(const gpu_core_grid& g, int field)
{
	return (size_t)(field == 5 ? 4 : 3) * ((size_t)g.nx + g.ny + g.nz);
}

size_t fd_mat_bytes(const gpu_fd_dump& d)
{
	if (d.field < 2 || d.field > 4 || !d.mat)
		return 0;
	return (size_t)3 * d.mat_num[0] * d.mat_num[1] * d.mat_num[2] * sizeof(float);
}

} // namespace

struct gpu_fd
{
	fd_geom geom;
	int field, interp;
	unsigned nf;
	unsigned pending;	// samples in the td slots
	unsigned ph_slot;	// double-buffered host phasor staging slot (0 or 1)
	size_t bytes;		// device memory held
	unsigned* d_pos;	// the line lists of x, y, z
	double* d_tab;		// len, wa, wb (and nw for rotH) of x, y, z
	float* d_mat;		// packed material box for J/D/B (NULL otherwise)
	float* d_td;		// [GPU_FD_BATCH][count]
	float* d_ph;		// [GPU_FD_BATCH][nf] (re, im)
	float* d_acc;		// [nf][count] (re, im)
	float* h_ph;		// [2][GPU_FD_BATCH][nf] (re, im), pinned unless h_pinned is false
	bool h_pinned;
	gpuEvent_t ev[2];	// after the last upload from each h_ph slot
	bool ev_pending[2];
};

size_t gpu_fd_bytes_needed(const gpu_core_grid& g, const gpu_fd_dump& d)
{
	const size_t count = fd_count(d);
	return ((size_t)d.num[0] + d.num[1] + d.num[2]) * sizeof(unsigned)
		   + fd_table_doubles(g, d.field) * sizeof(double) + fd_mat_bytes(d)
		   + (size_t)GPU_FD_BATCH * count * sizeof(float) + (size_t)GPU_FD_BATCH * d.freqs * 2 * sizeof(float)
		   + (size_t)d.freqs * count * 2 * sizeof(float);
}

void gpu_fd_destroy(gpu_fd* fd)
{
	if (!fd)
		return;
	for (int s = 0; s < 2; ++s)
		if (fd->ev_pending[s])
			(void)gpuEventSynchronize(fd->ev[s]);	// the copy still reads h_ph
	gpu_free(fd->d_pos);
	gpu_free(fd->d_tab);
	gpu_free(fd->d_mat);
	gpu_free(fd->d_td);
	gpu_free(fd->d_ph);
	gpu_free(fd->d_acc);
	if (fd->h_pinned)
		gpu_free_host(fd->h_ph);
	else
		delete[] fd->h_ph;
	for (int s = 0; s < 2; ++s)
		if (fd->ev[s])
			(void)gpuEventDestroy(fd->ev[s]);
	delete fd;
}

gpu_fd* gpu_fd_create(const gpu_core_grid& g, const gpu_fd_dump& d, gpu_stream_t stream)
{
	const unsigned lines[3] = {g.nx, g.ny, g.nz};
	bool valid = d.field >= 0 && d.field <= 5 && d.interp >= 0 && d.interp <= 2 && d.freqs > 0;
	for (int n = 0; valid && n < 3; ++n)
	{
		valid = d.num[n] > 0 && d.pos[n] && d.len[n] && d.wa[n] && d.wb[n] && lines[n] > 1;
		if (d.field == 5)
			valid = valid && d.nw[n] != NULL;
		for (unsigned k = 0; valid && k < d.num[n]; ++k)
			valid = d.pos[n][k] < lines[n];
	}
	if (valid && d.field >= 2 && d.field <= 4 && d.mat != NULL)
	{
		for (int n = 0; valid && n < 3; ++n)
			valid = d.mat_num[n] > 0 && d.mat_start[n] + d.mat_num[n] <= lines[n];
	}
	const size_t count = valid ? fd_count(d) : 0;
	// 32-bit grid lines and a launch grid that fits
	valid = valid && count / FD_BLOCK < 0x7fffffffu && (size_t)d.num[0] + d.num[1] + d.num[2] < 0xffffffffu
			&& fd_table_doubles(g, d.field) < 0xffffffffu;
	if (!valid)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	gpu_fd* fd = new (std::nothrow) gpu_fd();
	if (!fd)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	fd->field = d.field;
	fd->interp = d.interp;
	fd->nf = d.freqs;
	fd_geom& geo = fd->geom;
	unsigned off = 0;
	for (int n = 0; n < 3; ++n)
	{
		geo.num[n] = d.num[n];
		geo.lines[n] = lines[n];
		geo.tpos[n] = off;
		off += d.num[n];
		geo.mat_start[n] = d.mat_start[n];
		geo.mat_num[n] = d.mat_num[n];
		geo.tnw[n] = 0;
	}
	geo.mat_comp = (size_t)d.mat_num[0] * d.mat_num[1] * d.mat_num[2];
	geo.per = (size_t)d.num[0] * d.num[1] * d.num[2];
	geo.count = count;
	geo.comp = (size_t)g.nx * g.ny * g.nzp;
	geo.stride[0] = (size_t)g.ny * g.nzp;
	geo.stride[1] = g.nzp;

	// host copies of the tables: len x, y, z, then wa x, y, z, then wb (and nw for rotH)
	std::vector<unsigned> pos;
	std::vector<double> tab;
	pos.reserve(off);
	tab.reserve(fd_table_doubles(g, d.field));
	for (int n = 0; n < 3; ++n)
		pos.insert(pos.end(), d.pos[n], d.pos[n] + d.num[n]);
	const double* const* src[3] = {d.len, d.wa, d.wb};
	unsigned* dst[3] = {geo.tlen, geo.twa, geo.twb};
	for (int t = 0; t < 3; ++t)
		for (int n = 0; n < 3; ++n)
		{
			dst[t][n] = (unsigned)tab.size();
			tab.insert(tab.end(), src[t][n], src[t][n] + lines[n]);
		}
	if (d.field == 5)
		for (int n = 0; n < 3; ++n)
		{
			geo.tnw[n] = (unsigned)tab.size();
			tab.insert(tab.end(), d.nw[n], d.nw[n] + lines[n]);
		}

	const size_t ph_floats = (size_t)GPU_FD_BATCH * fd->nf * 2;
	const size_t mat_bytes = fd_mat_bytes(d);
	bool ok = gpu_malloc((void**)&fd->d_pos, pos.size() * sizeof(unsigned))
			  && gpu_malloc((void**)&fd->d_tab, tab.size() * sizeof(double))
			  && (mat_bytes == 0 || gpu_malloc((void**)&fd->d_mat, mat_bytes))
			  && gpu_malloc((void**)&fd->d_td, (size_t)GPU_FD_BATCH * count * sizeof(float))
			  && gpu_malloc((void**)&fd->d_ph, ph_floats * sizeof(float))
			  && gpu_malloc((void**)&fd->d_acc, (size_t)fd->nf * count * 2 * sizeof(float))
			  && GPU_CHECK(gpuEventCreateWithFlags(&fd->ev[0], gpuEventDisableTiming))
			  && GPU_CHECK(gpuEventCreateWithFlags(&fd->ev[1], gpuEventDisableTiming));
	if (ok)
	{
		if (gpu_try_malloc_host((void**)&fd->h_ph, 2 * ph_floats * sizeof(float)))
			fd->h_pinned = true;
		else
		{
			// Pinned memory is an optimisation: fall back to pageable memory.
			fd->h_ph = new (std::nothrow) float[2 * ph_floats];
			ok = fd->h_ph != NULL || GPU_CHECK(gpuErrorInvalidValue);
		}
	}
	// Pageable sources: the copies complete before gpu_stream_sync returns.
	ok = ok && gpu_memcpy_h2d(fd->d_pos, pos.data(), pos.size() * sizeof(unsigned), stream)
		 && gpu_memcpy_h2d(fd->d_tab, tab.data(), tab.size() * sizeof(double), stream)
		 && (mat_bytes == 0 || gpu_memcpy_h2d(fd->d_mat, d.mat, mat_bytes, stream))
		 && gpu_memset(fd->d_acc, 0, (size_t)fd->nf * count * 2 * sizeof(float), stream)
		 && gpu_stream_sync(stream);
	if (!ok)
	{
		gpu_fd_destroy(fd);
		return NULL;
	}
	fd->bytes = gpu_fd_bytes_needed(g, d);
	return fd;
}

size_t gpu_fd_device_bytes(const gpu_fd* fd)
{
	return fd ? fd->bytes : 0;
}

size_t gpu_fd_values(const gpu_fd* fd)
{
	return fd ? fd->geom.count : 0;
}

unsigned gpu_fd_pending(const gpu_fd* fd)
{
	return fd ? fd->pending : 0;
}

bool gpu_fd_sample(gpu_fd* fd, const float* field, const float* phasors, gpu_stream_t stream)
{
	if (!fd || !field || !phasors)
		return GPU_CHECK(gpuErrorInvalidValue);
	const unsigned slot = fd->ph_slot;
	if (fd->ev_pending[slot])
	{
		// Wait only if the previous upload from this staging slot is still in flight.
		fd->ev_pending[slot] = false;
		if (!GPU_CHECK(gpuEventSynchronize(fd->ev[slot])))
			return false;
	}
	const size_t count = fd->geom.count;
	const size_t ph_stride = (size_t)GPU_FD_BATCH * fd->nf * 2;
	memcpy(fd->h_ph + slot * ph_stride + (size_t)fd->pending * fd->nf * 2, phasors,
		   (size_t)fd->nf * 2 * sizeof(float));
	const unsigned blocks = (unsigned)((count + FD_BLOCK - 1) / FD_BLOCK);
	fd_eval_kernel(fd->field, fd->interp)<<<blocks, FD_BLOCK, 0, to_stream(stream)>>>(
		fd->geom, fd->d_pos, fd->d_tab, field, fd->d_mat, fd->d_td + (size_t)fd->pending * count);
	if (!GPU_CHECK_LAUNCH())
		return false;
	if (++fd->pending == GPU_FD_BATCH)
		return gpu_fd_flush(fd, stream);
	return true;
}

bool gpu_fd_flush(gpu_fd* fd, gpu_stream_t stream)
{
	if (!fd)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (fd->pending == 0)
		return true;
	const unsigned samples = fd->pending;
	const unsigned slot = fd->ph_slot;
	fd->pending = 0;
	fd->ph_slot = slot ^ 1u;
	const size_t count = fd->geom.count;
	const size_t ph_stride = (size_t)GPU_FD_BATCH * fd->nf * 2;
	if (!gpu_memcpy_h2d(fd->d_ph, fd->h_ph + slot * ph_stride, (size_t)samples * fd->nf * 2 * sizeof(float), stream)
		|| !GPU_CHECK(gpuEventRecord(fd->ev[slot], to_stream(stream))))
		return false;
	fd->ev_pending[slot] = true;
	const unsigned blocks = (unsigned)((count + FD_BLOCK - 1) / FD_BLOCK);
	k_fd_accumulate<<<blocks, FD_BLOCK, 0, to_stream(stream)>>>(count, fd->nf, samples, fd->d_td,
																 reinterpret_cast<const float2*>(fd->d_ph),
																 reinterpret_cast<float2*>(fd->d_acc));
	return GPU_CHECK_LAUNCH();
}

bool gpu_fd_download(gpu_fd* fd, unsigned f, float* dst, gpu_stream_t stream)
{
	if (!fd || !dst || f >= fd->nf)
		return GPU_CHECK(gpuErrorInvalidValue);
	const size_t count = fd->geom.count;
	return gpu_fd_flush(fd, stream)
		   && gpu_memcpy_d2h(dst, fd->d_acc + (size_t)f * count * 2, count * 2 * sizeof(float), stream)
		   && gpu_stream_sync(stream);
}
