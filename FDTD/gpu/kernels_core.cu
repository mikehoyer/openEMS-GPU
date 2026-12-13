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

// Core E/H update kernels of the GPU engine: the device counterpart of
// Engine_sse::UpdateVoltages/UpdateCurrents (engine_sse.cpp), with the UPML
// (engine_ext_upml.cpp) fused in; see the layout and rules in gpu_backend.h.
// Every expression keeps the CPU's operand order and parenthesization; with
// contraction off each operator rounds once, as in the SSE code, so the
// result is bit for bit the CPU's.

#include "gpu_runtime.h"
#include "gpu_backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdint.h>
#include <vector>
#include <limits>
#include <new>

namespace
{

// Upper bound of threads per block for every core kernel; the launch shape
// itself is chosen at run time (gpu_core_launch).
const unsigned CORE_MAX_THREADS = 256;

// ---- one cell -------------------------------------------------------------------

// Where a UPML cell keeps its data: the flux index of its x component, the
// component stride of its slab and its coefficient row (c[3], cfo[3],
// cfn[3]: vv/vvfo/vvfn or ii/iifo/iifn).
struct upml_cell
{
	size_t x;
	size_t comp;
	const float* t;
};

// UPML pre hook (Engine_Ext_UPML::DoPre*UpdatesImpl) for one value:
// f = c*V - cfo*F; V := F. Returns f, the flux to be stored after the core.
__device__ inline float upml_pre(const float* __restrict__ flux_in, size_t x, float c, float cfo, float& v)
{
	const float F = flux_in[x];
	const float f = c * v - cfo * F;
	v = F;
	return f;
}

// UPML post hook (Engine_Ext_UPML::DoPost*UpdatesImpl): F := V (the new
// flux); V = f + cfn*F. When write_flux is false (halo cell in fused mode),
// flux_out is not written.
__device__ inline void upml_post(float* __restrict__ flux_out, size_t x, float f, float cfn, float& v,
								 bool write_flux = true)
{
	if (write_flux)
		flux_out[x] = v;
	v = f + cfn * v;
}

// The core coefficients of one half step: C_ARRAYS reads the arrays a and b
// (vv and vi, or ii and iv, in the field layout); C_IDX32/C_IDX16 read the
// cell's row index idx[cell] of this half step and then a[0..2] =
// row[0..2], b[0..2] = row[3..5] from its table tab (rows of 6 floats).
enum { C_ARRAYS = 0, C_IDX32 = 1, C_IDX16 = 2 };

struct coeff_args
{
	const float* __restrict__ a;
	const float* __restrict__ b;
	const void* __restrict__ idx;
	const float* __restrict__ tab;
};

template <int C>
__device__ inline void load_coeff(const coeff_args& q, size_t c, size_t comp, float a[3], float b[3])
{
	if (C == C_ARRAYS)
	{
		for (int n = 0; n < 3; ++n)
		{
			a[n] = q.a[c + n * comp];
			b[n] = q.b[c + n * comp];
		}
	}
	else
	{
		const size_t r = (C == C_IDX16) ? (size_t)static_cast<const unsigned short*>(q.idx)[c]
										: (size_t)static_cast<const unsigned*>(q.idx)[c];
		const float* t = q.tab + 6 * r;
		for (int n = 0; n < 3; ++n)
		{
			a[n] = t[n];
			b[n] = t[3 + n];
		}
	}
}

// The voltage update of cell (i,j,k) at index c, wrapped in the UPML hooks
// of cell u if pml.
template <int C>
__device__ inline void volt_cell(unsigned i, unsigned j, unsigned k, size_t c, size_t plane, unsigned nzp, size_t comp,
								 float* __restrict__ volt, const float* __restrict__ curr, const coeff_args& q,
								 bool pml, float* __restrict__ flux, const upml_cell& u)
{
	float vv[3], vi[3];
	load_coeff<C>(q, c, comp, vv, vi);
	// Lower x/y neighbour: the cell itself on the lower face (engine.cpp's
	// shift[] rule, kept by engine_sse.cpp); lower z neighbour: 0 at k=0
	// (engine_sse.cpp, the temp.f[0] = 0 lane of vector 0).
	const size_t c_im = (i > 0) ? c - plane : c;
	const size_t c_jm = (j > 0) ? c - nzp : c;

	const float* __restrict__ Ix = curr;
	const float* __restrict__ Iy = curr + comp;
	const float* __restrict__ Iz = curr + 2 * comp;
	const float Ix_km = (k > 0) ? Ix[c - 1] : 0.0f;
	const float Iy_km = (k > 0) ? Iy[c - 1] : 0.0f;
	float f = 0.0f;

	// x-polarization
	{
		float v = volt[c];
		if (pml)
			f = upml_pre(flux, u.x, u.t[0], u.t[3], v);
		v *= vv[0];
		v += vi[0] * (Iz[c] - Iz[c_jm] - Iy[c] + Iy_km);
		if (pml)
			upml_post(flux, u.x, f, u.t[6], v);
		volt[c] = v;
	}
	// y-polarization
	{
		const size_t cy = c + comp;
		float v = volt[cy];
		if (pml)
			f = upml_pre(flux, u.x + u.comp, u.t[1], u.t[4], v);
		v *= vv[1];
		v += vi[1] * (Ix[c] - Ix_km - Iz[c] + Iz[c_im]);
		if (pml)
			upml_post(flux, u.x + u.comp, f, u.t[7], v);
		volt[cy] = v;
	}
	// z-polarization
	{
		const size_t cz = c + 2 * comp;
		float v = volt[cz];
		if (pml)
			f = upml_pre(flux, u.x + 2 * u.comp, u.t[2], u.t[5], v);
		v *= vv[2];
		v += vi[2] * (Iy[c] - Iy[c_im] - Ix[c] + Ix[c_jm]);
		if (pml)
			upml_post(flux, u.x + 2 * u.comp, f, u.t[8], v);
		volt[cz] = v;
	}
}

// The current update of cell (i,j,k) at index c: the core update if core
// (i < nx-1, j < ny-1; the upper z neighbour of k = nz-1 is 0, engine_sse's
// last vector), wrapped in the UPML hooks of cell u if pml. Slab cells
// outside the core's range get the UPML pre and post hooks with no core
// update between them, as the CPU extension loops over the whole slab while
// the core skips them.
template <int C>
__device__ inline void curr_cell(bool core, unsigned k, unsigned nz, size_t c, size_t plane, unsigned nzp, size_t comp,
								 const float* __restrict__ curr_in, float* __restrict__ curr_out,
								 const float* __restrict__ volt, const coeff_args& q,
								 bool pml, const float* __restrict__ flux_in, float* __restrict__ flux_out,
								 const upml_cell& u)
{
	float ii[3] = {0.0f, 0.0f, 0.0f}, iv[3] = {0.0f, 0.0f, 0.0f};
	if (core)
		load_coeff<C>(q, c, comp, ii, iv);
	const float* __restrict__ Vx = volt;
	const float* __restrict__ Vy = volt + comp;
	const float* __restrict__ Vz = volt + 2 * comp;
	// neighbours, read only for core cells (the upper ones exist there)
	size_t c_ip = c, c_jp = c;
	float Vx_kp = 0.0f, Vy_kp = 0.0f;
	if (core)
	{
		c_ip = c + plane;
		c_jp = c + nzp;
		if (k + 1 < nz)
		{
			Vx_kp = Vx[c + 1];
			Vy_kp = Vy[c + 1];
		}
	}
	float f = 0.0f;

	// x-pol
	{
		float v = curr_in[c];
		if (pml)
			f = upml_pre(flux_in, u.x, u.t[0], u.t[3], v);
		if (core)
		{
			v *= ii[0];
			v += iv[0] * (Vz[c] - Vz[c_jp] - Vy[c] + Vy_kp);
		}
		if (pml)
			upml_post(flux_out, u.x, f, u.t[6], v);
		curr_out[c] = v;
	}
	// y-pol
	{
		const size_t cy = c + comp;
		float v = curr_in[cy];
		if (pml)
			f = upml_pre(flux_in, u.x + u.comp, u.t[1], u.t[4], v);
		if (core)
		{
			v *= ii[1];
			v += iv[1] * (Vx[c] - Vx_kp - Vz[c] + Vz[c_ip]);
		}
		if (pml)
			upml_post(flux_out, u.x + u.comp, f, u.t[7], v);
		curr_out[cy] = v;
	}
	// z-pol
	{
		const size_t cz = c + 2 * comp;
		float v = curr_in[cz];
		if (pml)
			f = upml_pre(flux_in, u.x + 2 * u.comp, u.t[2], u.t[5], v);
		if (core)
		{
			v *= ii[2];
			v += iv[2] * (Vy[c] - Vy[c_ip] - Vx[c] + Vx[c_jp]);
		}
		if (pml)
			upml_post(flux_out, u.x + 2 * u.comp, f, u.t[8], v);
		curr_out[cz] = v;
	}
}

// ---- kernels ------------------------------------------------------------------------

// Shared slab geometry kept in device memory (read uniformly via constant/L1
// cache, avoiding SGPR/kernarg pressure from passing 6 slab boxes by value).
struct upml_geom
{
	unsigned count;
	unsigned start[GPU_UPML_MAX_SLABS][3];
	unsigned num[GPU_UPML_MAX_SLABS][3];
	unsigned long long off[GPU_UPML_MAX_SLABS];		// first flux float of slab s
	unsigned long long cell[GPU_UPML_MAX_SLABS];	// first cell of slab s
	unsigned long long comp[GPU_UPML_MAX_SLABS];	// floats per component
};

// Lightweight per-half-step kernel argument (40 bytes instead of ~300 bytes).
struct upml_half
{
	const upml_geom* __restrict__ geom;
	const void* __restrict__ idx;
	const float* __restrict__ tab;
	const float* __restrict__ flux_in;
	float* __restrict__ flux_out;
	unsigned idx16;
};

// Block-uniform test: does the inclusive box [i0..i1] x [j0..j1] x [k0..k1]
// intersect any UPML slab?
__device__ inline bool upml_box_hits(const upml_geom* __restrict__ g, unsigned i0, unsigned i1, unsigned j0,
									 unsigned j1, unsigned k0, unsigned k1)
{
	const unsigned count = g->count;
#pragma unroll
	for (unsigned s = 0; s < GPU_UPML_MAX_SLABS; ++s)
	{
		if (s >= count)
			break;
		if (i0 < g->start[s][0] + g->num[s][0] && g->start[s][0] <= i1
			&& j0 < g->start[s][1] + g->num[s][1] && g->start[s][1] <= j1
			&& k0 < g->start[s][2] + g->num[s][2] && g->start[s][2] <= k1)
			return true;
	}
	return false;
}

// The slab holding (i,j,k), if any. The slabs are disjoint.
__device__ inline bool upml_find(const upml_half& u, unsigned i, unsigned j, unsigned k, upml_cell* c)
{
	const upml_geom* __restrict__ g = u.geom;
	const unsigned count = g->count;
#pragma unroll
	for (unsigned s = 0; s < GPU_UPML_MAX_SLABS; ++s)
	{
		if (s >= count)
			break;
		const unsigned li = i - g->start[s][0];	// wraps below the slab
		const unsigned lj = j - g->start[s][1];
		const unsigned lk = k - g->start[s][2];
		if (li < g->num[s][0] && lj < g->num[s][1] && lk < g->num[s][2])
		{
			const size_t l = ((size_t)li * g->num[s][1] + lj) * g->num[s][2] + lk;
			const size_t pos = g->cell[s] + l;
			const size_t r = u.idx16 ? (size_t)static_cast<const unsigned short*>(u.idx)[pos]
									 : (size_t)static_cast<const unsigned*>(u.idx)[pos];
			c->x = g->off[s] + l;
			c->comp = g->comp[s];
			c->t = u.tab + 9 * r;
			return true;
		}
	}
	return false;
}

// Split E update without UPML (small kernarg, no UPML register pressure).
template <int C>
__global__ void __launch_bounds__(CORE_MAX_THREADS)
k_update_volt_nopml(unsigned i_begin, unsigned ny, unsigned nz, unsigned nzp, size_t comp, float* __restrict__ volt,
					const float* __restrict__ curr, coeff_args q)
{
	const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned j = blockIdx.y * blockDim.y + threadIdx.y;
	const unsigned i = i_begin + blockIdx.z;
	if (k >= nz || j >= ny)
		return;
	const upml_cell u = {0, 0, NULL};
	const size_t plane = (size_t)ny * nzp;
	volt_cell<C>(i, j, k, ((size_t)i * ny + j) * nzp + k, plane, nzp, comp, volt, curr, q, false, NULL, u);
}

// Split E update with UPML; blocks wholly outside all slabs skip upml_find.
template <int C>
__global__ void __launch_bounds__(CORE_MAX_THREADS)
k_update_volt_upml(unsigned i_begin, unsigned ny, unsigned nz, unsigned nzp, size_t comp, float* __restrict__ volt,
				   const float* __restrict__ curr, coeff_args q, upml_half h)
{
	const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned j = blockIdx.y * blockDim.y + threadIdx.y;
	const unsigned i = i_begin + blockIdx.z;
	if (k >= nz || j >= ny)
		return;
	const size_t plane = (size_t)ny * nzp;
	const size_t c = ((size_t)i * ny + j) * nzp + k;
	const unsigned j0 = blockIdx.y * blockDim.y;
	const unsigned k0 = blockIdx.x * blockDim.x;
	if (!upml_box_hits(h.geom, i, i, j0, j0 + blockDim.y - 1, k0, k0 + blockDim.x - 1))
	{
		const upml_cell u = {0, 0, NULL};
		volt_cell<C>(i, j, k, c, plane, nzp, comp, volt, curr, q, false, NULL, u);
		return;
	}
	upml_cell u = {0, 0, NULL};
	const bool pml = upml_find(h, i, j, k, &u);
	volt_cell<C>(i, j, k, c, plane, nzp, comp, volt, curr, q, pml, h.flux_out, u);
}

// Split H update without UPML.
template <int C>
__global__ void __launch_bounds__(CORE_MAX_THREADS)
k_update_curr_nopml(unsigned i_begin, unsigned ny, unsigned nz, unsigned nzp, size_t comp, float* __restrict__ curr,
					const float* __restrict__ volt, coeff_args q)
{
	const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned j = blockIdx.y * blockDim.y + threadIdx.y;
	const unsigned i = i_begin + blockIdx.z;
	if (k >= nz || j + 1 >= ny)
		return;
	const upml_cell u = {0, 0, NULL};
	const size_t plane = (size_t)ny * nzp;
	curr_cell<C>(true, k, nz, ((size_t)i * ny + j) * nzp + k, plane, nzp, comp, curr, curr, volt, q, false, NULL, NULL,
				 u);
}

// Split H update with UPML; blocks wholly outside all slabs skip upml_find.
template <int C>
__global__ void __launch_bounds__(CORE_MAX_THREADS)
k_update_curr_upml(unsigned i_begin, unsigned nx, unsigned ny, unsigned nz, unsigned nzp, size_t comp,
				   float* __restrict__ curr, const float* __restrict__ volt, coeff_args q, upml_half h)
{
	const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned j = blockIdx.y * blockDim.y + threadIdx.y;
	const unsigned i = i_begin + blockIdx.z;
	if (k >= nz || j >= ny)
		return;
	const bool core = (i + 1 < nx && j + 1 < ny);
	const size_t plane = (size_t)ny * nzp;
	const size_t c = ((size_t)i * ny + j) * nzp + k;
	const unsigned j0 = blockIdx.y * blockDim.y;
	const unsigned k0 = blockIdx.x * blockDim.x;
	if (!upml_box_hits(h.geom, i, i, j0, j0 + blockDim.y - 1, k0, k0 + blockDim.x - 1))
	{
		if (!core)
			return;
		const upml_cell u = {0, 0, NULL};
		curr_cell<C>(true, k, nz, c, plane, nzp, comp, curr, curr, volt, q, false, NULL, NULL, u);
		return;
	}
	upml_cell u = {0, 0, NULL};
	const bool pml = upml_find(h, i, j, k, &u);
	if (!core && !pml)
		return;
	curr_cell<C>(core, k, nz, c, plane, nzp, comp, curr, curr, volt, q, pml, h.flux_in, h.flux_out, u);
}

// ---- Fused 2.5D X-marching E+H kernel (interior, PML-free) + Shell UPML ------------
//
// Each block covers (BX_ACT x BY_ACT) active cells in (k, j) plus a +1 halo
// thread in k (tx == BX-1) and j (ty == BY-1), and marches over PX consecutive
// x planes inside the PML-free interior box [fx0..fx1) x [fy0..fy1) x [fz0..fz1).
//
// At plane i:
//   1. Every valid (j, k) thread computes V^{n+1}[i, j, k] from V^n[i] and
//      I^n[i] (keeping I^n[i-1] in registers from the prior plane), writes
//      V^{n+1}[i] to shared memory s_V[cur], and active threads write volt_out.
//   2. Every active thread computes I^{n+1}[i-1, j, k] from registers
//      (I^n[i-1], V^{n+1}[i-1], V^{n+1}[i]) and shared memory s_V[cur^1]
//      (V^{n+1}[i-1] at j+1 and k+1), and writes curr_out[i-1].
//   3. One __syncthreads() per plane advances the double-buffered s_V slots.
//
// When UPML is present, the complement of [fx0..fx1) x [fy0..fy1) x [fz0..fz1)
// is partitioned into up to 6 disjoint shell boxes handled by k_update_volt_shell
// and k_update_curr_shell in a single launch each, keeping the interior kernel
// at ~34 VGPRs with zero spills and zero UPML branches.
const unsigned FUSED_BX = 64;
const unsigned FUSED_BY = 4;
const unsigned FUSED_PX = 3;

struct fused_box
{
	unsigned x0, x1;
	unsigned y0, y1;
	unsigned z0, z1;
};

struct shell_boxes
{
	unsigned count;
	unsigned x0[6], y0[6], z0[6];
	unsigned ny_b[6], nz_b[6];	// box extents in y and z
	unsigned gk[6], gj[6];		// blocks along z and y
	unsigned off[7];			// cumulative block offset; off[count] = total blocks
};

template <int C_V, int C_I, unsigned BX, unsigned BY>
__global__ void __launch_bounds__(BX * BY)
k_step_fused_box(unsigned nx, unsigned ny, unsigned nz, unsigned nzp, size_t comp, unsigned px,
				 fused_box box,
				 const float* __restrict__ volt_in, float* __restrict__ volt_out,
				 const float* __restrict__ curr_in, float* __restrict__ curr_out,
				 coeff_args qv, coeff_args qi)
{
	__shared__ float s_Vx[2][BY][BX + 1];
	__shared__ float s_Vy[2][BY][BX + 1];
	__shared__ float s_Vz[2][BY][BX + 1];

	const unsigned i_start = box.x0 + blockIdx.z * px;
	if (i_start >= box.x1)
		return;
	const unsigned i_stop = (i_start + px < box.x1) ? (i_start + px) : box.x1;
	const unsigned i_last = (i_stop < nx) ? i_stop : (i_stop - 1);

	const unsigned tx = threadIdx.x;
	const unsigned ty = threadIdx.y;
	const unsigned BX_ACT = BX - 1;
	const unsigned BY_ACT = BY - 1;
	const unsigned k = box.z0 + blockIdx.x * BX_ACT + tx;
	const unsigned j = box.y0 + blockIdx.y * BY_ACT + ty;
	const bool active_jk = (tx < BX_ACT) && (ty < BY_ACT) && (j < box.y1) && (k < box.z1);
	const bool valid_jk = (j < ny) && (k < nz) && (j <= box.y1) && (k <= box.z1);

	const size_t plane = (size_t)ny * nzp;
	const float* __restrict__ Vx_in = volt_in;
	const float* __restrict__ Vy_in = volt_in + comp;
	const float* __restrict__ Vz_in = volt_in + 2 * comp;
	float* __restrict__ Vx_out = volt_out;
	float* __restrict__ Vy_out = volt_out + comp;
	float* __restrict__ Vz_out = volt_out + 2 * comp;
	const float* __restrict__ Ix_in = curr_in;
	const float* __restrict__ Iy_in = curr_in + comp;
	const float* __restrict__ Iz_in = curr_in + 2 * comp;
	float* __restrict__ Ix_out = curr_out;
	float* __restrict__ Iy_out = curr_out + comp;
	float* __restrict__ Iz_out = curr_out + 2 * comp;

	size_t c = valid_jk ? (((size_t)i_start * ny + j) * nzp + k) : 0;
	float Iy_im = 0.0f, Iz_im = 0.0f;
	if (valid_jk && i_start > 0)
	{
		const size_t c_init = c - plane;
		Iy_im = Iy_in[c_init];
		Iz_im = Iz_in[c_init];
	}

	float pvx = 0.0f, pvy = 0.0f, pvz = 0.0f;
	float pix = 0.0f, piy = 0.0f, piz = 0.0f;
	unsigned cur = 0;

	for (unsigned i = i_start; i <= i_last; ++i, c += plane)
	{
		float vx = 0.0f, vy = 0.0f, vz = 0.0f;
		float ix_c = 0.0f, iy_c = 0.0f, iz_c = 0.0f;

		if (valid_jk)
		{
			const bool write_v = active_jk && (i < i_stop);
			float vv[3], vi[3];
			load_coeff<C_V>(qv, c, comp, vv, vi);

			ix_c = Ix_in[c];
			iy_c = Iy_in[c];
			iz_c = Iz_in[c];
			if (i == 0)
			{
				Iy_im = iy_c;
				Iz_im = iz_c;
			}
			const float ix_jm = (j > 0) ? Ix_in[c - nzp] : ix_c;
			const float iz_jm = (j > 0) ? Iz_in[c - nzp] : iz_c;
			const float ix_km = (k > 0) ? Ix_in[c - 1] : 0.0f;
			const float iy_km = (k > 0) ? Iy_in[c - 1] : 0.0f;

			vx = Vx_in[c] * vv[0] + vi[0] * (iz_c - iz_jm - iy_c + iy_km);
			vy = Vy_in[c] * vv[1] + vi[1] * (ix_c - ix_km - iz_c + Iz_im);
			vz = Vz_in[c] * vv[2] + vi[2] * (iy_c - Iy_im - ix_c + ix_jm);

			if (write_v)
			{
				Vx_out[c] = vx;
				Vy_out[c] = vy;
				Vz_out[c] = vz;
			}

			s_Vx[cur][ty][tx] = vx;
			s_Vy[cur][ty][tx] = vy;
			s_Vz[cur][ty][tx] = vz;
		}

		if (i > i_start && active_jk)
		{
			const size_t c_prev = c - plane;
			const unsigned prev = cur ^ 1u;
			if (j + 1 < ny)
			{
				float ii[3], iv[3];
				load_coeff<C_I>(qi, c_prev, comp, ii, iv);
				const float vx_jp = s_Vx[prev][ty + 1][tx];
				const float vz_jp = s_Vz[prev][ty + 1][tx];
				const float vx_kp = (k + 1 < nz) ? s_Vx[prev][ty][tx + 1] : 0.0f;
				const float vy_kp = (k + 1 < nz) ? s_Vy[prev][ty][tx + 1] : 0.0f;
				Ix_out[c_prev] = pix * ii[0] + iv[0] * (pvz - vz_jp - pvy + vy_kp);
				Iy_out[c_prev] = piy * ii[1] + iv[1] * (pvx - vx_kp - pvz + vz);
				Iz_out[c_prev] = piz * ii[2] + iv[2] * (pvy - vy - pvx + vx_jp);
			}
			else
			{
				Ix_out[c_prev] = pix;
				Iy_out[c_prev] = piy;
				Iz_out[c_prev] = piz;
			}
		}

		pvx = vx;
		pvy = vy;
		pvz = vz;
		pix = ix_c;
		piy = iy_c;
		piz = iz_c;
		Iy_im = iy_c;
		Iz_im = iz_c;
		cur ^= 1u;
		if (i < i_last)
			__syncthreads();
	}

	// Final plane i = nx - 1 (only reached when box.x1 == nx, no x-max PML).
	if (i_stop == nx && active_jk)
	{
		const size_t c_fin = c - plane;
		Ix_out[c_fin] = pix;
		Iy_out[c_fin] = piy;
		Iz_out[c_fin] = piz;
	}
}

// ---- 2-Step Temporally Blocked 2.5D X-Marching Fused E+H Kernel (T = 2) ------------
//
// Advances (V^n, I^n) -> (V^{n+2}, I^{n+2}) in a SINGLE global memory sweep,
// halving compulsory field & coefficient-index VRAM traffic from 52 to 26 B/cell-step.
//
// Halo geometry per block of (BX x BY) threads:
//   - Lower halo: 1 thread  (tx == 0, ty == 0)  -> computes V^1, I^1
//   - Active:     BX-3 x BY-3 (tx in [1..BX-3], ty in [1..BY-3]) -> writes V^2, I^2
//   - Upper halo: 2 threads:
//       tx == BX-2 / ty == BY-2 -> computes V^1, I^1, V^2
//       tx == BX-1 / ty == BY-1 -> computes V^1 only
template <int C_V, int C_I, unsigned BX, unsigned BY>
__global__ void __launch_bounds__(BX * BY)
k_step_fused2_box(unsigned nx, unsigned ny, unsigned nz, unsigned nzp, size_t comp, unsigned px,
				  fused_box box,
				  const float* __restrict__ volt_in, float* __restrict__ volt_out,
				  const float* __restrict__ curr_in, float* __restrict__ curr_out,
				  coeff_args qv, coeff_args qi)
{
	// Reuse s_Ax/Ay/Az for V^1[i-1] (read in Stage B) and I^1[i-1] (written after
	// Stage B, read in Stage C), cutting LDS by 33% (12.5 KiB for 64x8 -> 4 WGs/CU).
	__shared__ float s_Ax[BY][BX + 1];
	__shared__ float s_Ay[BY][BX + 1];
	__shared__ float s_Az[BY][BX + 1];
	__shared__ float s_V2x[BY][BX + 1];
	__shared__ float s_V2y[BY][BX + 1];
	__shared__ float s_V2z[BY][BX + 1];

	const unsigned i_act0 = box.x0 + blockIdx.z * px;
	if (i_act0 >= box.x1)
		return;
	const unsigned i_act1 = (i_act0 + px < box.x1) ? (i_act0 + px) : box.x1;
	const unsigned i_lo = (i_act0 > 0) ? (i_act0 - 1) : 0;
	const unsigned i_loop_end = (i_act1 < nx) ? (i_act1 + 1) : nx;

	const unsigned tx = threadIdx.x;
	const unsigned ty = threadIdx.y;
	const unsigned BX_ACT = BX - 3;
	const unsigned BY_ACT = BY - 3;
	const int k_s = (int)(box.z0 + blockIdx.x * BX_ACT) + (int)tx - 1;
	const int j_s = (int)(box.y0 + blockIdx.y * BY_ACT) + (int)ty - 1;
	const bool valid_v1 = (k_s >= 0) && (k_s < (int)nz) && (j_s >= 0) && (j_s < (int)ny);
	const bool valid_i1 = valid_v1 && (tx < BX - 1) && (ty < BY - 1);
	const bool valid_v2 = valid_i1 && (tx >= 1) && (ty >= 1);
	const bool active_jk = valid_v2 && (tx < BX - 2) && (ty < BY - 2)
						   && ((unsigned)j_s < box.y1) && ((unsigned)k_s < box.z1);
	const unsigned k = valid_v1 ? (unsigned)k_s : 0u;
	const unsigned j = valid_v1 ? (unsigned)j_s : 0u;

	const size_t plane = (size_t)ny * nzp;
	const float* __restrict__ Vx_in = volt_in;
	const float* __restrict__ Vy_in = volt_in + comp;
	const float* __restrict__ Vz_in = volt_in + 2 * comp;
	float* __restrict__ Vx_out = volt_out;
	float* __restrict__ Vy_out = volt_out + comp;
	float* __restrict__ Vz_out = volt_out + 2 * comp;
	const float* __restrict__ Ix_in = curr_in;
	const float* __restrict__ Iy_in = curr_in + comp;
	const float* __restrict__ Iz_in = curr_in + 2 * comp;
	float* __restrict__ Ix_out = curr_out;
	float* __restrict__ Iy_out = curr_out + comp;
	float* __restrict__ Iz_out = curr_out + 2 * comp;

	size_t c = valid_v1 ? (((size_t)i_lo * ny + j) * nzp + k) : 0;
	float v1x_p = 0.0f, v1y_p = 0.0f, v1z_p = 0.0f;
	float i0x_p = 0.0f, i0y_p = 0.0f, i0z_p = 0.0f;
	float i1x_pp = 0.0f, i1y_pp = 0.0f, i1z_pp = 0.0f;
	float v2x_pp = 0.0f, v2y_pp = 0.0f, v2z_pp = 0.0f;
	if (valid_v1 && i_lo > 0)
	{
		const size_t c_init = c - plane;
		i0y_p = Iy_in[c_init];
		i0z_p = Iz_in[c_init];
	}

	for (unsigned i = i_lo; i <= i_loop_end; ++i, c += plane)
	{
		float v1x = 0.0f, v1y = 0.0f, v1z = 0.0f;
		float i0x = 0.0f, i0y = 0.0f, i0z = 0.0f;

		// Stage A: compute V^1[i] from V^0[i], I^0[i], I^0[i-1]
		if (i < nx && valid_v1)
		{
			float vv[3], vi[3];
			load_coeff<C_V>(qv, c, comp, vv, vi);
			i0x = Ix_in[c];
			i0y = Iy_in[c];
			i0z = Iz_in[c];
			const float iy_im = (i == 0) ? i0y : i0y_p;
			const float iz_im = (i == 0) ? i0z : i0z_p;
			const float ix_jm = (j > 0) ? Ix_in[c - nzp] : i0x;
			const float iz_jm = (j > 0) ? Iz_in[c - nzp] : i0z;
			const float ix_km = (k > 0) ? Ix_in[c - 1] : 0.0f;
			const float iy_km = (k > 0) ? Iy_in[c - 1] : 0.0f;

			v1x = Vx_in[c] * vv[0] + vi[0] * (i0z - iz_jm - i0y + iy_km);
			v1y = Vy_in[c] * vv[1] + vi[1] * (i0x - ix_km - i0z + iz_im);
			v1z = Vz_in[c] * vv[2] + vi[2] * (i0y - iy_im - i0x + ix_jm);
		}

		// Stage B: compute I^1[i - 1] from I^0[i - 1], s_A (V^1[i - 1]), v1 (V^1[i])
		float i1x_p = 0.0f, i1y_p = 0.0f, i1z_p = 0.0f;
		if (i > i_lo && valid_i1)
		{
			const unsigned ip = i - 1;
			if (ip + 1 < nx && j + 1 < ny)
			{
				const size_t c_prev = c - plane;
				float ii[3], iv[3];
				load_coeff<C_I>(qi, c_prev, comp, ii, iv);
				const float vx_jp = s_Ax[ty + 1][tx];
				const float vz_jp = s_Az[ty + 1][tx];
				const float vx_kp = (k + 1 < nz) ? s_Ax[ty][tx + 1] : 0.0f;
				const float vy_kp = (k + 1 < nz) ? s_Ay[ty][tx + 1] : 0.0f;
				i1x_p = i0x_p * ii[0] + iv[0] * (v1z_p - vz_jp - v1y_p + vy_kp);
				i1y_p = i0y_p * ii[1] + iv[1] * (v1x_p - vx_kp - v1z_p + v1z);
				i1z_p = i0z_p * ii[2] + iv[2] * (v1y_p - v1y - v1x_p + vx_jp);
			}
			else
			{
				i1x_p = i0x_p;
				i1y_p = i0y_p;
				i1z_p = i0z_p;
			}
		}

		__syncthreads();

		if (i > i_lo && valid_i1)
		{
			s_Ax[ty][tx] = i1x_p;
			s_Ay[ty][tx] = i1y_p;
			s_Az[ty][tx] = i1z_p;
		}

		__syncthreads();

		// Stage C: compute V^2[i - 1] from v1_p (V^1[i - 1]), s_A (I^1[i - 1]), i1_pp (I^1[i - 2])
		float v2x_p = 0.0f, v2y_p = 0.0f, v2z_p = 0.0f;
		if (i > i_lo && valid_v2)
		{
			const unsigned ip = i - 1;
			if (ip >= i_act0)
			{
				const size_t c_prev = c - plane;
				float vv[3], vi[3];
				load_coeff<C_V>(qv, c_prev, comp, vv, vi);
				const float iy_im = (ip == 0) ? i1y_p : i1y_pp;
				const float iz_im = (ip == 0) ? i1z_p : i1z_pp;
				const float ix_jm = (j > 0) ? s_Ax[ty - 1][tx] : i1x_p;
				const float iz_jm = (j > 0) ? s_Az[ty - 1][tx] : i1z_p;
				const float ix_km = (k > 0) ? s_Ax[ty][tx - 1] : 0.0f;
				const float iy_km = (k > 0) ? s_Ay[ty][tx - 1] : 0.0f;

				v2x_p = v1x_p * vv[0] + vi[0] * (i1z_p - iz_jm - i1y_p + iy_km);
				v2y_p = v1y_p * vv[1] + vi[1] * (i1x_p - ix_km - i1z_p + iz_im);
				v2z_p = v1z_p * vv[2] + vi[2] * (i1y_p - iy_im - i1x_p + ix_jm);

				if (active_jk && ip < i_act1)
				{
					Vx_out[c_prev] = v2x_p;
					Vy_out[c_prev] = v2y_p;
					Vz_out[c_prev] = v2z_p;
				}
			}
		}

		// Stage D: compute I^2[i - 2] from i1_pp (I^1[i - 2]), s_V2 (V^2[i - 2]), v2_p (V^2[i - 1])
		if (i >= i_act0 + 2 && active_jk)
		{
			const unsigned ipp = i - 2;
			if (ipp < i_act1)
			{
				const size_t c_pp = c - 2 * plane;
				if (ipp + 1 < nx && j + 1 < ny)
				{
					float ii[3], iv[3];
					load_coeff<C_I>(qi, c_pp, comp, ii, iv);
					const float vx_jp = s_V2x[ty + 1][tx];
					const float vz_jp = s_V2z[ty + 1][tx];
					const float vx_kp = (k + 1 < nz) ? s_V2x[ty][tx + 1] : 0.0f;
					const float vy_kp = (k + 1 < nz) ? s_V2y[ty][tx + 1] : 0.0f;
					Ix_out[c_pp] = i1x_pp * ii[0] + iv[0] * (v2z_pp - vz_jp - v2y_pp + vy_kp);
					Iy_out[c_pp] = i1y_pp * ii[1] + iv[1] * (v2x_pp - vx_kp - v2z_pp + v2z_p);
					Iz_out[c_pp] = i1z_pp * ii[2] + iv[2] * (v2y_pp - v2y_p - v2x_pp + vx_jp);
				}
				else
				{
					Ix_out[c_pp] = i1x_pp;
					Iy_out[c_pp] = i1y_pp;
					Iz_out[c_pp] = i1z_pp;
				}
			}
		}

		__syncthreads();

		if (i < nx && valid_v1)
		{
			s_Ax[ty][tx] = v1x;
			s_Ay[ty][tx] = v1y;
			s_Az[ty][tx] = v1z;
		}
		if (i > i_lo && valid_v2 && (i - 1) >= i_act0)
		{
			s_V2x[ty][tx] = v2x_p;
			s_V2y[ty][tx] = v2y_p;
			s_V2z[ty][tx] = v2z_p;
		}

		v1x_p = v1x;
		v1y_p = v1y;
		v1z_p = v1z;
		i0x_p = i0x;
		i0y_p = i0y;
		i0z_p = i0z;
		i1x_pp = i1x_p;
		i1y_pp = i1y_p;
		i1z_pp = i1z_p;
		v2x_pp = v2x_p;
		v2y_pp = v2y_p;
		v2z_pp = v2z_p;

		if (i < i_loop_end)
			__syncthreads();
	}

	// Final plane I^2[nx - 1] = I^1[nx - 1] = I^0[nx - 1] when i_act1 == nx.
	if (i_act1 == nx && active_jk)
	{
		const size_t c_fin = c - 2 * plane;
		Ix_out[c_fin] = i1x_pp;
		Iy_out[c_fin] = i1y_pp;
		Iz_out[c_fin] = i1z_pp;
	}
}

// Direct z-slab descriptor for k_step_fused_box_z and k_step_fused2_box_z.
struct zslab_args
{
	unsigned zmin_end;			// 0 if no z-min slab; else k < zmin_end is in z-min
	unsigned zmax_start;		// nz if no z-max slab; else k >= zmax_start is in z-max
	unsigned s_x0[2], s_y0[2];	// slab start in x and y (0: zmin, 1: zmax)
	unsigned s_ny[2], s_nz[2];	// slab num in y and z
	unsigned long long off[2];	// flux offset of slab
	unsigned long long cell[2];	// cell offset of slab
	unsigned long long comp[2];	// floats per component of slab
	const void* __restrict__ idx_v;
	const float* __restrict__ tab_v;
	const float* __restrict__ flux_v_in;
	float* __restrict__ flux_v_out;
	unsigned idx16_v;
	const void* __restrict__ idx_i;
	const float* __restrict__ tab_i;
	const float* __restrict__ flux_i_in;
	float* __restrict__ flux_i_out;
	unsigned idx16_i;
};

// Direct z-slab 2-step fused kernel: keeps z = [0..nz) contiguous, holds
// intermediate Fv^1 and Fi^1 in registers (zero intermediate flux traffic),
// and writes V^2, I^2, Fv^2, Fi^2 once per 2 timesteps.
template <int C_V, int C_I, unsigned BX, unsigned BY>
__global__ void __launch_bounds__(BX * BY)
k_step_fused2_box_z(unsigned nx, unsigned ny, unsigned nz, unsigned nzp, size_t comp, unsigned px,
					fused_box box, const zslab_args* __restrict__ zs_ptr,
					const float* __restrict__ flux_v_in, float* __restrict__ flux_v_out,
					const float* __restrict__ flux_i_in, float* __restrict__ flux_i_out,
					const float* __restrict__ volt_in, float* __restrict__ volt_out,
					const float* __restrict__ curr_in, float* __restrict__ curr_out,
					coeff_args qv, coeff_args qi)
{
	__shared__ float s_Ax[BY][BX + 1];
	__shared__ float s_Ay[BY][BX + 1];
	__shared__ float s_Az[BY][BX + 1];
	__shared__ float s_V2x[BY][BX + 1];
	__shared__ float s_V2y[BY][BX + 1];
	__shared__ float s_V2z[BY][BX + 1];

	const unsigned i_act0 = box.x0 + blockIdx.z * px;
	if (i_act0 >= box.x1)
		return;
	const unsigned i_act1 = (i_act0 + px < box.x1) ? (i_act0 + px) : box.x1;
	const unsigned i_lo = (i_act0 > 0) ? (i_act0 - 1) : 0;
	const unsigned i_loop_end = (i_act1 < nx) ? (i_act1 + 1) : nx;

	const unsigned tx = threadIdx.x;
	const unsigned ty = threadIdx.y;
	const unsigned BX_ACT = BX - 3;
	const unsigned BY_ACT = BY - 3;
	const int k_s = (int)(box.z0 + blockIdx.x * BX_ACT) + (int)tx - 1;
	const int j_s = (int)(box.y0 + blockIdx.y * BY_ACT) + (int)ty - 1;
	const bool valid_v1 = (k_s >= 0) && (k_s < (int)nz) && (j_s >= 0) && (j_s < (int)ny);
	const bool valid_i1 = valid_v1 && (tx < BX - 1) && (ty < BY - 1);
	const bool valid_v2 = valid_i1 && (tx >= 1) && (ty >= 1);
	const bool active_jk = valid_v2 && (tx < BX - 2) && (ty < BY - 2)
						   && ((unsigned)j_s < box.y1) && ((unsigned)k_s < box.z1);
	const unsigned k = valid_v1 ? (unsigned)k_s : 0u;
	const unsigned j = valid_v1 ? (unsigned)j_s : 0u;

	const bool is_zmin = valid_v1 && (k < zs_ptr->zmin_end);
	const bool is_zmax = valid_v1 && (k >= zs_ptr->zmax_start);
	const bool has_zpml = is_zmin || is_zmax;
	const unsigned z_stride0 = zs_ptr->s_ny[0] * zs_ptr->s_nz[0];
	const unsigned z_stride1 = zs_ptr->s_ny[1] * zs_ptr->s_nz[1];
	const unsigned z_comp0 = (unsigned)zs_ptr->comp[0];
	const unsigned z_comp1 = (unsigned)zs_ptr->comp[1];
	const unsigned z_cdelta0 = (unsigned)(zs_ptr->cell[0] - zs_ptr->off[0]);
	const unsigned z_cdelta1 = (unsigned)(zs_ptr->cell[1] - zs_ptr->off[1]);
	unsigned z_flux = 0;
	if (has_zpml)
	{
		const int s = is_zmax ? 1 : 0;
		const unsigned lk = is_zmax ? (k - zs_ptr->zmax_start) : k;
		const unsigned lj = j - zs_ptr->s_y0[s];
		const unsigned li = i_lo - zs_ptr->s_x0[s];
		const unsigned zs_i = is_zmax ? z_stride1 : z_stride0;
		const unsigned l0 = li * zs_i + lj * zs_ptr->s_nz[s] + lk;
		z_flux = (unsigned)zs_ptr->off[s] + l0;
	}
	const void* __restrict__ idx_v = zs_ptr->idx_v;
	const float* __restrict__ tab_v = zs_ptr->tab_v;
	const unsigned idx16_v = zs_ptr->idx16_v;
	const void* __restrict__ idx_i = zs_ptr->idx_i;
	const float* __restrict__ tab_i = zs_ptr->tab_i;
	const unsigned idx16_i = zs_ptr->idx16_i;

	const size_t plane = (size_t)ny * nzp;
	const float* __restrict__ Vx_in = volt_in;
	const float* __restrict__ Vy_in = volt_in + comp;
	const float* __restrict__ Vz_in = volt_in + 2 * comp;
	float* __restrict__ Vx_out = volt_out;
	float* __restrict__ Vy_out = volt_out + comp;
	float* __restrict__ Vz_out = volt_out + 2 * comp;
	const float* __restrict__ Ix_in = curr_in;
	const float* __restrict__ Iy_in = curr_in + comp;
	const float* __restrict__ Iz_in = curr_in + 2 * comp;
	float* __restrict__ Ix_out = curr_out;
	float* __restrict__ Iy_out = curr_out + comp;
	float* __restrict__ Iz_out = curr_out + 2 * comp;

	size_t c = valid_v1 ? (((size_t)i_lo * ny + j) * nzp + k) : 0;
	float v1x_p = 0.0f, v1y_p = 0.0f, v1z_p = 0.0f;
	float i0x_p = 0.0f, i0y_p = 0.0f, i0z_p = 0.0f;
	float i1x_pp = 0.0f, i1y_pp = 0.0f, i1z_pp = 0.0f;
	float fv1x_p = 0.0f, fv1y_p = 0.0f, fv1z_p = 0.0f;
	float fi1x_pp = 0.0f, fi1y_pp = 0.0f, fi1z_pp = 0.0f;
	if (valid_v1 && i_lo > 0)
	{
		const size_t c_init = c - plane;
		i0y_p = Iy_in[c_init];
		i0z_p = Iz_in[c_init];
	}

	for (unsigned i = i_lo; i <= i_loop_end; ++i, c += plane, z_flux += (is_zmax ? z_stride1 : z_stride0))
	{
		const unsigned z_stride_i = is_zmax ? z_stride1 : z_stride0;
		const unsigned z_comp = is_zmax ? z_comp1 : z_comp0;
		const unsigned z_cdelta = is_zmax ? z_cdelta1 : z_cdelta0;
		float v1x = 0.0f, v1y = 0.0f, v1z = 0.0f;
		float i0x = 0.0f, i0y = 0.0f, i0z = 0.0f;
		float fv1x = 0.0f, fv1y = 0.0f, fv1z = 0.0f;

		// Stage A: V^1[i] (+ Fv^1[i] in registers)
		if (i < nx && valid_v1)
		{
			float vv[3], vi[3];
			load_coeff<C_V>(qv, c, comp, vv, vi);
			i0x = Ix_in[c];
			i0y = Iy_in[c];
			i0z = Iz_in[c];
			const float iy_im = (i == 0) ? i0y : i0y_p;
			const float iz_im = (i == 0) ? i0z : i0z_p;
			const float ix_jm = (j > 0) ? Ix_in[c - nzp] : i0x;
			const float iz_jm = (j > 0) ? Iz_in[c - nzp] : i0z;
			const float ix_km = (k > 0) ? Ix_in[c - 1] : 0.0f;
			const float iy_km = (k > 0) ? Iy_in[c - 1] : 0.0f;
			const float dx_i = i0z - iz_jm - i0y + iy_km;
			const float dy_i = i0x - ix_km - i0z + iz_im;
			const float dz_i = i0y - iy_im - i0x + ix_jm;
			v1x = Vx_in[c];
			v1y = Vy_in[c];
			v1z = Vz_in[c];
			if (!has_zpml)
			{
				v1x = v1x * vv[0] + vi[0] * dx_i;
				v1y = v1y * vv[1] + vi[1] * dy_i;
				v1z = v1z * vv[2] + vi[2] * dz_i;
			}
			else
			{
				const unsigned z_cell = z_flux + z_cdelta;
				const size_t rv = idx16_v ? (size_t)static_cast<const unsigned short*>(idx_v)[z_cell]
										  : (size_t)static_cast<const unsigned*>(idx_v)[z_cell];
				const float* __restrict__ tv = tab_v + 9 * rv;
				{
					const float f = upml_pre(flux_v_in, z_flux, tv[0], tv[3], v1x);
					v1x = v1x * vv[0] + vi[0] * dx_i;
					fv1x = v1x;
					v1x = f + tv[6] * v1x;
				}
				{
					const float f = upml_pre(flux_v_in, z_flux + z_comp, tv[1], tv[4], v1y);
					v1y = v1y * vv[1] + vi[1] * dy_i;
					fv1y = v1y;
					v1y = f + tv[7] * v1y;
				}
				{
					const float f = upml_pre(flux_v_in, z_flux + 2 * z_comp, tv[2], tv[5], v1z);
					v1z = v1z * vv[2] + vi[2] * dz_i;
					fv1z = v1z;
					v1z = f + tv[8] * v1z;
				}
			}
		}

		// Stage B: I^1[i - 1] (+ Fi^1[i - 1] in registers)
		float i1x_p = 0.0f, i1y_p = 0.0f, i1z_p = 0.0f;
		float fi1x_p = 0.0f, fi1y_p = 0.0f, fi1z_p = 0.0f;
		if (i > i_lo && valid_i1)
		{
			const unsigned ip = i - 1;
			const bool core_h = (ip + 1 < nx && j + 1 < ny);
			i1x_p = i0x_p;
			i1y_p = i0y_p;
			i1z_p = i0z_p;
			if (core_h || has_zpml)
			{
				float ii[3] = {0.0f, 0.0f, 0.0f}, iv[3] = {0.0f, 0.0f, 0.0f};
				float dx_v = 0.0f, dy_v = 0.0f, dz_v = 0.0f;
				if (core_h)
				{
					const size_t c_prev = c - plane;
					load_coeff<C_I>(qi, c_prev, comp, ii, iv);
					const float vx_jp = s_Ax[ty + 1][tx];
					const float vz_jp = s_Az[ty + 1][tx];
					const float vx_kp = (k + 1 < nz) ? s_Ax[ty][tx + 1] : 0.0f;
					const float vy_kp = (k + 1 < nz) ? s_Ay[ty][tx + 1] : 0.0f;
					dx_v = v1z_p - vz_jp - v1y_p + vy_kp;
					dy_v = v1x_p - vx_kp - v1z_p + v1z;
					dz_v = v1y_p - v1y - v1x_p + vx_jp;
				}
				if (!has_zpml)
				{
					i1x_p = i1x_p * ii[0] + iv[0] * dx_v;
					i1y_p = i1y_p * ii[1] + iv[1] * dy_v;
					i1z_p = i1z_p * ii[2] + iv[2] * dz_v;
				}
				else
				{
					const unsigned z_flux_p = z_flux - z_stride_i;
					const unsigned z_cell_p = z_flux_p + z_cdelta;
					const size_t ri = idx16_i ? (size_t)static_cast<const unsigned short*>(idx_i)[z_cell_p]
											  : (size_t)static_cast<const unsigned*>(idx_i)[z_cell_p];
					const float* __restrict__ ti = tab_i + 9 * ri;
					{
						const float f = upml_pre(flux_i_in, z_flux_p, ti[0], ti[3], i1x_p);
						if (core_h)
							i1x_p = i1x_p * ii[0] + iv[0] * dx_v;
						fi1x_p = i1x_p;
						i1x_p = f + ti[6] * i1x_p;
					}
					{
						const float f = upml_pre(flux_i_in, z_flux_p + z_comp, ti[1], ti[4], i1y_p);
						if (core_h)
							i1y_p = i1y_p * ii[1] + iv[1] * dy_v;
						fi1y_p = i1y_p;
						i1y_p = f + ti[7] * i1y_p;
					}
					{
						const float f = upml_pre(flux_i_in, z_flux_p + 2 * z_comp, ti[2], ti[5], i1z_p);
						if (core_h)
							i1z_p = i1z_p * ii[2] + iv[2] * dz_v;
						fi1z_p = i1z_p;
						i1z_p = f + ti[8] * i1z_p;
					}
				}
			}
		}
		i0x_p = i0x;
		i0y_p = i0y;
		i0z_p = i0z;

		__syncthreads();

		if (i > i_lo && valid_i1)
		{
			s_Ax[ty][tx] = i1x_p;
			s_Ay[ty][tx] = i1y_p;
			s_Az[ty][tx] = i1z_p;
		}

		__syncthreads();

		// Stage C: V^2[i - 1] (+ Fv^2[i - 1] written if active)
		float v2x_p = 0.0f, v2y_p = 0.0f, v2z_p = 0.0f;
		if (i > i_lo && valid_v2)
		{
			const unsigned ip = i - 1;
			if (ip >= i_act0)
			{
				const size_t c_prev = c - plane;
				const bool write_v2 = active_jk && (ip < i_act1);
				float vv[3], vi[3];
				load_coeff<C_V>(qv, c_prev, comp, vv, vi);
				const float i1x_c = s_Ax[ty][tx];
				const float i1y_c = s_Ay[ty][tx];
				const float i1z_c = s_Az[ty][tx];
				const float iy_im = (ip == 0) ? i1y_c : i1y_pp;
				const float iz_im = (ip == 0) ? i1z_c : i1z_pp;
				const float ix_jm = (j > 0) ? s_Ax[ty - 1][tx] : i1x_c;
				const float iz_jm = (j > 0) ? s_Az[ty - 1][tx] : i1z_c;
				const float ix_km = (k > 0) ? s_Ax[ty][tx - 1] : 0.0f;
				const float iy_km = (k > 0) ? s_Ay[ty][tx - 1] : 0.0f;
				const float dx_i = i1z_c - iz_jm - i1y_c + iy_km;
				const float dy_i = i1x_c - ix_km - i1z_c + iz_im;
				const float dz_i = i1y_c - iy_im - i1x_c + ix_jm;
				if (!has_zpml)
				{
					v2x_p = v1x_p * vv[0] + vi[0] * dx_i;
					v2y_p = v1y_p * vv[1] + vi[1] * dy_i;
					v2z_p = v1z_p * vv[2] + vi[2] * dz_i;
				}
				else
				{
					const unsigned z_flux_p = z_flux - z_stride_i;
					const unsigned z_cell_p = z_flux_p + z_cdelta;
					const size_t rv = idx16_v ? (size_t)static_cast<const unsigned short*>(idx_v)[z_cell_p]
											  : (size_t)static_cast<const unsigned*>(idx_v)[z_cell_p];
					const float* __restrict__ tv = tab_v + 9 * rv;
					{
						const float f = tv[0] * v1x_p - tv[3] * fv1x_p;
						v2x_p = fv1x_p * vv[0] + vi[0] * dx_i;
						upml_post(flux_v_out, z_flux_p, f, tv[6], v2x_p, write_v2);
					}
					{
						const float f = tv[1] * v1y_p - tv[4] * fv1y_p;
						v2y_p = fv1y_p * vv[1] + vi[1] * dy_i;
						upml_post(flux_v_out, z_flux_p + z_comp, f, tv[7], v2y_p, write_v2);
					}
					{
						const float f = tv[2] * v1z_p - tv[5] * fv1z_p;
						v2z_p = fv1z_p * vv[2] + vi[2] * dz_i;
						upml_post(flux_v_out, z_flux_p + 2 * z_comp, f, tv[8], v2z_p, write_v2);
					}
				}
				if (write_v2)
				{
					Vx_out[c_prev] = v2x_p;
					Vy_out[c_prev] = v2y_p;
					Vz_out[c_prev] = v2z_p;
				}
			}
		}
		v1x_p = v1x;
		v1y_p = v1y;
		v1z_p = v1z;
		fv1x_p = fv1x;
		fv1y_p = fv1y;
		fv1z_p = fv1z;

		// Stage D: I^2[i - 2] (+ Fi^2[i - 2] written)
		if (i >= i_act0 + 2 && active_jk)
		{
			const unsigned ipp = i - 2;
			if (ipp < i_act1)
			{
				const size_t c_pp = c - 2 * plane;
				const bool core_h = (ipp + 1 < nx && j + 1 < ny);
				float ox = i1x_pp, oy = i1y_pp, oz = i1z_pp;
				if (core_h || has_zpml)
				{
					float ii[3] = {0.0f, 0.0f, 0.0f}, iv[3] = {0.0f, 0.0f, 0.0f};
					float dx_v = 0.0f, dy_v = 0.0f, dz_v = 0.0f;
					if (core_h)
					{
						load_coeff<C_I>(qi, c_pp, comp, ii, iv);
						const float v2x_pp = s_V2x[ty][tx];
						const float v2y_pp = s_V2y[ty][tx];
						const float v2z_pp = s_V2z[ty][tx];
						const float vx_jp = s_V2x[ty + 1][tx];
						const float vz_jp = s_V2z[ty + 1][tx];
						const float vx_kp = (k + 1 < nz) ? s_V2x[ty][tx + 1] : 0.0f;
						const float vy_kp = (k + 1 < nz) ? s_V2y[ty][tx + 1] : 0.0f;
						dx_v = v2z_pp - vz_jp - v2y_pp + vy_kp;
						dy_v = v2x_pp - vx_kp - v2z_pp + v2z_p;
						dz_v = v2y_pp - v2y_p - v2x_pp + vx_jp;
					}
					if (!has_zpml)
					{
						ox = ox * ii[0] + iv[0] * dx_v;
						oy = oy * ii[1] + iv[1] * dy_v;
						oz = oz * ii[2] + iv[2] * dz_v;
					}
					else
					{
						const unsigned z_flux_pp = z_flux - 2 * z_stride_i;
						const unsigned z_cell_pp = z_flux_pp + z_cdelta;
						const size_t ri = idx16_i ? (size_t)static_cast<const unsigned short*>(idx_i)[z_cell_pp]
												  : (size_t)static_cast<const unsigned*>(idx_i)[z_cell_pp];
						const float* __restrict__ ti = tab_i + 9 * ri;
						{
							const float f = ti[0] * ox - ti[3] * fi1x_pp;
							ox = core_h ? (fi1x_pp * ii[0] + iv[0] * dx_v) : fi1x_pp;
							upml_post(flux_i_out, z_flux_pp, f, ti[6], ox, true);
						}
						{
							const float f = ti[1] * oy - ti[4] * fi1y_pp;
							oy = core_h ? (fi1y_pp * ii[1] + iv[1] * dy_v) : fi1y_pp;
							upml_post(flux_i_out, z_flux_pp + z_comp, f, ti[7], oy, true);
						}
						{
							const float f = ti[2] * oz - ti[5] * fi1z_pp;
							oz = core_h ? (fi1z_pp * ii[2] + iv[2] * dz_v) : fi1z_pp;
							upml_post(flux_i_out, z_flux_pp + 2 * z_comp, f, ti[8], oz, true);
						}
					}
				}
				Ix_out[c_pp] = ox;
				Iy_out[c_pp] = oy;
				Iz_out[c_pp] = oz;
			}
		}

		__syncthreads();

		i1x_pp = (i > i_lo && valid_i1) ? s_Ax[ty][tx] : 0.0f;
		i1y_pp = (i > i_lo && valid_i1) ? s_Ay[ty][tx] : 0.0f;
		i1z_pp = (i > i_lo && valid_i1) ? s_Az[ty][tx] : 0.0f;
		if (i < nx && valid_v1)
		{
			s_Ax[ty][tx] = v1x_p;
			s_Ay[ty][tx] = v1y_p;
			s_Az[ty][tx] = v1z_p;
		}
		if (i > i_lo && valid_v2 && (i - 1) >= i_act0)
		{
			s_V2x[ty][tx] = v2x_p;
			s_V2y[ty][tx] = v2y_p;
			s_V2z[ty][tx] = v2z_p;
		}

		fi1x_pp = fi1x_p;
		fi1y_pp = fi1y_p;
		fi1z_pp = fi1z_p;

		if (i < i_loop_end)
			__syncthreads();
	}

	// Final plane I^2[nx - 1] when i_act1 == nx.
	if (i_act1 == nx && active_jk)
	{
		const size_t c_fin = c - 2 * plane;
		float ox = i1x_pp, oy = i1y_pp, oz = i1z_pp;
		if (has_zpml)
		{
			const unsigned z_stride_i = is_zmax ? z_stride1 : z_stride0;
			const unsigned z_comp = is_zmax ? z_comp1 : z_comp0;
			const unsigned z_cdelta = is_zmax ? z_cdelta1 : z_cdelta0;
			const unsigned z_flux_pp = z_flux - 2 * z_stride_i;
			const unsigned z_cell_pp = z_flux_pp + z_cdelta;
			const size_t ri = idx16_i ? (size_t)static_cast<const unsigned short*>(idx_i)[z_cell_pp]
									  : (size_t)static_cast<const unsigned*>(idx_i)[z_cell_pp];
			const float* __restrict__ ti = tab_i + 9 * ri;
			{
				const float f = ti[0] * ox - ti[3] * fi1x_pp;
				ox = fi1x_pp;
				upml_post(flux_i_out, z_flux_pp, f, ti[6], ox, true);
			}
			{
				const float f = ti[1] * oy - ti[4] * fi1y_pp;
				oy = fi1y_pp;
				upml_post(flux_i_out, z_flux_pp + z_comp, f, ti[7], oy, true);
			}
			{
				const float f = ti[2] * oz - ti[5] * fi1z_pp;
				oz = fi1z_pp;
				upml_post(flux_i_out, z_flux_pp + 2 * z_comp, f, ti[8], oz, true);
			}
		}
		Ix_out[c_fin] = ox;
		Iy_out[c_fin] = oy;
		Iz_out[c_fin] = oz;
	}
}

__device__ inline bool upml_locate_2(const upml_geom* __restrict__ g, unsigned i, unsigned j, unsigned k,
									 size_t* flux_x, size_t* cell_pos, size_t* slab_comp)
{
	const unsigned count = g->count;
#pragma unroll
	for (unsigned s = 0; s < GPU_UPML_MAX_SLABS; ++s)
	{
		if (s >= count)
			break;
		const unsigned li = i - g->start[s][0];
		const unsigned lj = j - g->start[s][1];
		const unsigned lk = k - g->start[s][2];
		if (li < g->num[s][0] && lj < g->num[s][1] && lk < g->num[s][2])
		{
			const size_t l = ((size_t)li * g->num[s][1] + lj) * g->num[s][2] + lk;
			*flux_x = g->off[s] + l;
			*cell_pos = g->cell[s] + l;
			*slab_comp = g->comp[s];
			return true;
		}
	}
	return false;
}

struct shell2_boxes
{
	unsigned count;
	fused_box box[6];
	unsigned gk[6], gj[6], gi[6];
	unsigned off[7];
};

// General 2-step fused UPML shell kernel: dispatches all x/y (or fallback)
// shell boxes in a single launch, advancing (V^n, I^n, Fv^n, Fi^n) ->
// (V^{n+2}, I^{n+2}, Fv^{n+2}, Fi^{n+2}) in one pass.
template <int C_V, int C_I, unsigned BX, unsigned BY>
__global__ void __launch_bounds__(BX * BY)
k_step_fused2_shell(unsigned nx, unsigned ny, unsigned nz, unsigned nzp, size_t comp, unsigned px,
					shell2_boxes sb, upml_half hv, upml_half hi,
					const float* __restrict__ volt_in, float* __restrict__ volt_out,
					const float* __restrict__ curr_in, float* __restrict__ curr_out,
					coeff_args qv, coeff_args qi)
{
	__shared__ float s_Ax[BY][BX + 1];
	__shared__ float s_Ay[BY][BX + 1];
	__shared__ float s_Az[BY][BX + 1];
	__shared__ float s_V2x[BY][BX + 1];
	__shared__ float s_V2y[BY][BX + 1];
	__shared__ float s_V2z[BY][BX + 1];

	const unsigned bid = blockIdx.x;
	unsigned b = 0;
#pragma unroll
	for (unsigned s = 0; s < 6; ++s)
		if (s < sb.count && bid >= sb.off[s])
			b = s;
	const unsigned rem = bid - sb.off[b];
	const unsigned plane_b = sb.gk[b] * sb.gj[b];
	const unsigned bi = rem / plane_b;
	const unsigned r2 = rem - bi * plane_b;
	const unsigned bj = r2 / sb.gk[b];
	const unsigned bk = r2 - bj * sb.gk[b];

	const fused_box box = sb.box[b];
	const unsigned i_act0 = box.x0 + bi * px;
	if (i_act0 >= box.x1)
		return;
	const unsigned i_act1 = (i_act0 + px < box.x1) ? (i_act0 + px) : box.x1;
	const unsigned i_lo = (i_act0 > 0) ? (i_act0 - 1) : 0;
	const unsigned i_loop_end = (i_act1 < nx) ? (i_act1 + 1) : nx;

	const unsigned tx = threadIdx.x;
	const unsigned ty = threadIdx.y;
	const unsigned BX_ACT = BX - 3;
	const unsigned BY_ACT = BY - 3;
	const int k_s = (int)(box.z0 + bk * BX_ACT) + (int)tx - 1;
	const int j_s = (int)(box.y0 + bj * BY_ACT) + (int)ty - 1;
	const bool valid_v1 = (k_s >= 0) && (k_s < (int)nz) && (j_s >= 0) && (j_s < (int)ny);
	const bool valid_i1 = valid_v1 && (tx < BX - 1) && (ty < BY - 1);
	const bool valid_v2 = valid_i1 && (tx >= 1) && (ty >= 1);
	const bool active_jk = valid_v2 && (tx < BX - 2) && (ty < BY - 2)
						   && ((unsigned)j_s < box.y1) && ((unsigned)k_s < box.z1);
	const unsigned k = valid_v1 ? (unsigned)k_s : 0u;
	const unsigned j = valid_v1 ? (unsigned)j_s : 0u;

	const size_t plane = (size_t)ny * nzp;
	const float* __restrict__ Vx_in = volt_in;
	const float* __restrict__ Vy_in = volt_in + comp;
	const float* __restrict__ Vz_in = volt_in + 2 * comp;
	float* __restrict__ Vx_out = volt_out;
	float* __restrict__ Vy_out = volt_out + comp;
	float* __restrict__ Vz_out = volt_out + 2 * comp;
	const float* __restrict__ Ix_in = curr_in;
	const float* __restrict__ Iy_in = curr_in + comp;
	const float* __restrict__ Iz_in = curr_in + 2 * comp;
	float* __restrict__ Ix_out = curr_out;
	float* __restrict__ Iy_out = curr_out + comp;
	float* __restrict__ Iz_out = curr_out + 2 * comp;

	size_t c = valid_v1 ? (((size_t)i_lo * ny + j) * nzp + k) : 0;
	float v1x_p = 0.0f, v1y_p = 0.0f, v1z_p = 0.0f;
	float i0x_p = 0.0f, i0y_p = 0.0f, i0z_p = 0.0f;
	float i1x_pp = 0.0f, i1y_pp = 0.0f, i1z_pp = 0.0f;
	float fv1x_p = 0.0f, fv1y_p = 0.0f, fv1z_p = 0.0f;
	float fi1x_pp = 0.0f, fi1y_pp = 0.0f, fi1z_pp = 0.0f;
	bool pml_p = false, pml_pp = false;
	size_t fx_p = 0, pos_p = 0, comp_p = 0;
	size_t fx_pp = 0, pos_pp = 0, comp_pp = 0;

	if (valid_v1 && i_lo > 0)
	{
		const size_t c_init = c - plane;
		i0y_p = Iy_in[c_init];
		i0z_p = Iz_in[c_init];
	}

	for (unsigned i = i_lo; i <= i_loop_end; ++i, c += plane)
	{
		float v1x = 0.0f, v1y = 0.0f, v1z = 0.0f;
		float i0x = 0.0f, i0y = 0.0f, i0z = 0.0f;
		float fv1x = 0.0f, fv1y = 0.0f, fv1z = 0.0f;
		bool pml_c = false;
		size_t fx_c = 0, pos_c = 0, comp_c = 0;

		if (i < nx && valid_v1)
		{
			float vv[3], vi[3];
			load_coeff<C_V>(qv, c, comp, vv, vi);
			i0x = Ix_in[c];
			i0y = Iy_in[c];
			i0z = Iz_in[c];
			const float iy_im = (i == 0) ? i0y : i0y_p;
			const float iz_im = (i == 0) ? i0z : i0z_p;
			const float ix_jm = (j > 0) ? Ix_in[c - nzp] : i0x;
			const float iz_jm = (j > 0) ? Iz_in[c - nzp] : i0z;
			const float ix_km = (k > 0) ? Ix_in[c - 1] : 0.0f;
			const float iy_km = (k > 0) ? Iy_in[c - 1] : 0.0f;
			const float dx_i = i0z - iz_jm - i0y + iy_km;
			const float dy_i = i0x - ix_km - i0z + iz_im;
			const float dz_i = i0y - iy_im - i0x + ix_jm;
			v1x = Vx_in[c];
			v1y = Vy_in[c];
			v1z = Vz_in[c];
			pml_c = upml_locate_2(hv.geom, i, j, k, &fx_c, &pos_c, &comp_c);
			if (!pml_c)
			{
				v1x = v1x * vv[0] + vi[0] * dx_i;
				v1y = v1y * vv[1] + vi[1] * dy_i;
				v1z = v1z * vv[2] + vi[2] * dz_i;
			}
			else
			{
				const size_t rv = hv.idx16 ? (size_t)static_cast<const unsigned short*>(hv.idx)[pos_c]
										   : (size_t)static_cast<const unsigned*>(hv.idx)[pos_c];
				const float* __restrict__ tv = hv.tab + 9 * rv;
				const float fx = upml_pre(hv.flux_in, fx_c, tv[0], tv[3], v1x);
				const float fy = upml_pre(hv.flux_in, fx_c + comp_c, tv[1], tv[4], v1y);
				const float fz = upml_pre(hv.flux_in, fx_c + 2 * comp_c, tv[2], tv[5], v1z);
				v1x = v1x * vv[0] + vi[0] * dx_i;
				v1y = v1y * vv[1] + vi[1] * dy_i;
				v1z = v1z * vv[2] + vi[2] * dz_i;
				fv1x = v1x;
				fv1y = v1y;
				fv1z = v1z;
				v1x = fx + tv[6] * v1x;
				v1y = fy + tv[7] * v1y;
				v1z = fz + tv[8] * v1z;
			}
		}

		float i1x_p = 0.0f, i1y_p = 0.0f, i1z_p = 0.0f;
		float fi1x_p = 0.0f, fi1y_p = 0.0f, fi1z_p = 0.0f;
		if (i > i_lo && valid_i1)
		{
			const unsigned ip = i - 1;
			const bool core_h = (ip + 1 < nx && j + 1 < ny);
			i1x_p = i0x_p;
			i1y_p = i0y_p;
			i1z_p = i0z_p;
			if (core_h || pml_p)
			{
				float ii[3] = {0.0f, 0.0f, 0.0f}, iv[3] = {0.0f, 0.0f, 0.0f};
				float dx_v = 0.0f, dy_v = 0.0f, dz_v = 0.0f;
				if (core_h)
				{
					const size_t c_prev = c - plane;
					load_coeff<C_I>(qi, c_prev, comp, ii, iv);
					const float vx_jp = s_Ax[ty + 1][tx];
					const float vz_jp = s_Az[ty + 1][tx];
					const float vx_kp = (k + 1 < nz) ? s_Ax[ty][tx + 1] : 0.0f;
					const float vy_kp = (k + 1 < nz) ? s_Ay[ty][tx + 1] : 0.0f;
					dx_v = v1z_p - vz_jp - v1y_p + vy_kp;
					dy_v = v1x_p - vx_kp - v1z_p + v1z;
					dz_v = v1y_p - v1y - v1x_p + vx_jp;
				}
				if (!pml_p)
				{
					i1x_p = i1x_p * ii[0] + iv[0] * dx_v;
					i1y_p = i1y_p * ii[1] + iv[1] * dy_v;
					i1z_p = i1z_p * ii[2] + iv[2] * dz_v;
				}
				else
				{
					const size_t ri = hi.idx16 ? (size_t)static_cast<const unsigned short*>(hi.idx)[pos_p]
											   : (size_t)static_cast<const unsigned*>(hi.idx)[pos_p];
					const float* __restrict__ ti = hi.tab + 9 * ri;
					const float fx = upml_pre(hi.flux_in, fx_p, ti[0], ti[3], i1x_p);
					const float fy = upml_pre(hi.flux_in, fx_p + comp_p, ti[1], ti[4], i1y_p);
					const float fz = upml_pre(hi.flux_in, fx_p + 2 * comp_p, ti[2], ti[5], i1z_p);
					if (core_h)
					{
						i1x_p = i1x_p * ii[0] + iv[0] * dx_v;
						i1y_p = i1y_p * ii[1] + iv[1] * dy_v;
						i1z_p = i1z_p * ii[2] + iv[2] * dz_v;
					}
					fi1x_p = i1x_p;
					fi1y_p = i1y_p;
					fi1z_p = i1z_p;
					i1x_p = fx + ti[6] * i1x_p;
					i1y_p = fy + ti[7] * i1y_p;
					i1z_p = fz + ti[8] * i1z_p;
				}
			}
		}

		__syncthreads();

		if (i > i_lo && valid_i1)
		{
			s_Ax[ty][tx] = i1x_p;
			s_Ay[ty][tx] = i1y_p;
			s_Az[ty][tx] = i1z_p;
		}

		__syncthreads();

		float v2x_p = 0.0f, v2y_p = 0.0f, v2z_p = 0.0f;
		if (i > i_lo && valid_v2)
		{
			const unsigned ip = i - 1;
			if (ip >= i_act0)
			{
				const size_t c_prev = c - plane;
				const bool write_v2 = active_jk && (ip < i_act1);
				float vv[3], vi[3];
				load_coeff<C_V>(qv, c_prev, comp, vv, vi);
				const float iy_im = (ip == 0) ? i1y_p : i1y_pp;
				const float iz_im = (ip == 0) ? i1z_p : i1z_pp;
				const float ix_jm = (j > 0) ? s_Ax[ty - 1][tx] : i1x_p;
				const float iz_jm = (j > 0) ? s_Az[ty - 1][tx] : i1z_p;
				const float ix_km = (k > 0) ? s_Ax[ty][tx - 1] : 0.0f;
				const float iy_km = (k > 0) ? s_Ay[ty][tx - 1] : 0.0f;
				const float dx_i = i1z_p - iz_jm - i1y_p + iy_km;
				const float dy_i = i1x_p - ix_km - i1z_p + iz_im;
				const float dz_i = i1y_p - iy_im - i1x_p + ix_jm;
				v2x_p = v1x_p;
				v2y_p = v1y_p;
				v2z_p = v1z_p;
				if (!pml_p)
				{
					v2x_p = v2x_p * vv[0] + vi[0] * dx_i;
					v2y_p = v2y_p * vv[1] + vi[1] * dy_i;
					v2z_p = v2z_p * vv[2] + vi[2] * dz_i;
				}
				else
				{
					const size_t rv = hv.idx16 ? (size_t)static_cast<const unsigned short*>(hv.idx)[pos_p]
											   : (size_t)static_cast<const unsigned*>(hv.idx)[pos_p];
					const float* __restrict__ tv = hv.tab + 9 * rv;
					const float fx = tv[0] * v2x_p - tv[3] * fv1x_p;
					const float fy = tv[1] * v2y_p - tv[4] * fv1y_p;
					const float fz = tv[2] * v2z_p - tv[5] * fv1z_p;
					v2x_p = fv1x_p * vv[0] + vi[0] * dx_i;
					v2y_p = fv1y_p * vv[1] + vi[1] * dy_i;
					v2z_p = fv1z_p * vv[2] + vi[2] * dz_i;
					upml_post(hv.flux_out, fx_p, fx, tv[6], v2x_p, write_v2);
					upml_post(hv.flux_out, fx_p + comp_p, fy, tv[7], v2y_p, write_v2);
					upml_post(hv.flux_out, fx_p + 2 * comp_p, fz, tv[8], v2z_p, write_v2);
				}
				if (write_v2)
				{
					Vx_out[c_prev] = v2x_p;
					Vy_out[c_prev] = v2y_p;
					Vz_out[c_prev] = v2z_p;
				}
			}
		}

		if (i >= i_act0 + 2 && active_jk)
		{
			const unsigned ipp = i - 2;
			if (ipp < i_act1)
			{
				const size_t c_pp = c - 2 * plane;
				const bool core_h = (ipp + 1 < nx && j + 1 < ny);
				float ox = i1x_pp, oy = i1y_pp, oz = i1z_pp;
				if (core_h || pml_pp)
				{
					float ii[3] = {0.0f, 0.0f, 0.0f}, iv[3] = {0.0f, 0.0f, 0.0f};
					float dx_v = 0.0f, dy_v = 0.0f, dz_v = 0.0f;
					if (core_h)
					{
						load_coeff<C_I>(qi, c_pp, comp, ii, iv);
						const float v2x_pp = s_V2x[ty][tx];
						const float v2y_pp = s_V2y[ty][tx];
						const float v2z_pp = s_V2z[ty][tx];
						const float vx_jp = s_V2x[ty + 1][tx];
						const float vz_jp = s_V2z[ty + 1][tx];
						const float vx_kp = (k + 1 < nz) ? s_V2x[ty][tx + 1] : 0.0f;
						const float vy_kp = (k + 1 < nz) ? s_V2y[ty][tx + 1] : 0.0f;
						dx_v = v2z_pp - vz_jp - v2y_pp + vy_kp;
						dy_v = v2x_pp - vx_kp - v2z_pp + v2z_p;
						dz_v = v2y_pp - v2y_p - v2x_pp + vx_jp;
					}
					if (!pml_pp)
					{
						ox = ox * ii[0] + iv[0] * dx_v;
						oy = oy * ii[1] + iv[1] * dy_v;
						oz = oz * ii[2] + iv[2] * dz_v;
					}
					else
					{
						const size_t ri = hi.idx16 ? (size_t)static_cast<const unsigned short*>(hi.idx)[pos_pp]
												   : (size_t)static_cast<const unsigned*>(hi.idx)[pos_pp];
						const float* __restrict__ ti = hi.tab + 9 * ri;
						const float fx = ti[0] * ox - ti[3] * fi1x_pp;
						const float fy = ti[1] * oy - ti[4] * fi1y_pp;
						const float fz = ti[2] * oz - ti[5] * fi1z_pp;
						ox = fi1x_pp;
						oy = fi1y_pp;
						oz = fi1z_pp;
						if (core_h)
						{
							ox = ox * ii[0] + iv[0] * dx_v;
							oy = oy * ii[1] + iv[1] * dy_v;
							oz = oz * ii[2] + iv[2] * dz_v;
						}
						upml_post(hi.flux_out, fx_pp, fx, ti[6], ox, true);
						upml_post(hi.flux_out, fx_pp + comp_pp, fy, ti[7], oy, true);
						upml_post(hi.flux_out, fx_pp + 2 * comp_pp, fz, ti[8], oz, true);
					}
				}
				Ix_out[c_pp] = ox;
				Iy_out[c_pp] = oy;
				Iz_out[c_pp] = oz;
			}
		}

		__syncthreads();

		if (i < nx && valid_v1)
		{
			s_Ax[ty][tx] = v1x;
			s_Ay[ty][tx] = v1y;
			s_Az[ty][tx] = v1z;
		}
		if (i > i_lo && valid_v2 && (i - 1) >= i_act0)
		{
			s_V2x[ty][tx] = v2x_p;
			s_V2y[ty][tx] = v2y_p;
			s_V2z[ty][tx] = v2z_p;
		}

		v1x_p = v1x;
		v1y_p = v1y;
		v1z_p = v1z;
		i0x_p = i0x;
		i0y_p = i0y;
		i0z_p = i0z;
		i1x_pp = i1x_p;
		i1y_pp = i1y_p;
		i1z_pp = i1z_p;
		fv1x_p = fv1x;
		fv1y_p = fv1y;
		fv1z_p = fv1z;
		fi1x_pp = fi1x_p;
		fi1y_pp = fi1y_p;
		fi1z_pp = fi1z_p;
		pml_pp = pml_p;
		fx_pp = fx_p;
		pos_pp = pos_p;
		comp_pp = comp_p;
		pml_p = pml_c;
		fx_p = fx_c;
		pos_p = pos_c;
		comp_p = comp_c;

		if (i < i_loop_end)
			__syncthreads();
	}

	if (i_act1 == nx && active_jk)
	{
		const size_t c_fin = c - 2 * plane;
		float ox = i1x_pp, oy = i1y_pp, oz = i1z_pp;
		if (pml_pp)
		{
			const size_t ri = hi.idx16 ? (size_t)static_cast<const unsigned short*>(hi.idx)[pos_pp]
									   : (size_t)static_cast<const unsigned*>(hi.idx)[pos_pp];
			const float* __restrict__ ti = hi.tab + 9 * ri;
			const float fx = ti[0] * ox - ti[3] * fi1x_pp;
			const float fy = ti[1] * oy - ti[4] * fi1y_pp;
			const float fz = ti[2] * oz - ti[5] * fi1z_pp;
			ox = fi1x_pp;
			oy = fi1y_pp;
			oz = fi1z_pp;
			upml_post(hi.flux_out, fx_pp, fx, ti[6], ox, true);
			upml_post(hi.flux_out, fx_pp + comp_pp, fy, ti[7], oy, true);
			upml_post(hi.flux_out, fx_pp + 2 * comp_pp, fz, ti[8], oz, true);
		}
		Ix_out[c_fin] = ox;
		Iy_out[c_fin] = oy;
		Iz_out[c_fin] = oz;
	}
}

// Direct z-slab fused 1-step kernel (zslab_args defined above).

template <int C_V, int C_I, unsigned BX, unsigned BY>
__global__ void __launch_bounds__(BX * BY)
k_step_fused_box_z(unsigned nx, unsigned ny, unsigned nz, unsigned nzp, size_t comp, unsigned px,
				   fused_box box, zslab_args zs,
				   const float* __restrict__ flux_v_in, float* __restrict__ flux_v_out,
				   const float* __restrict__ flux_i_in, float* __restrict__ flux_i_out,
				   const float* __restrict__ tab_v, const float* __restrict__ tab_i,
				   const float* __restrict__ volt_in, float* __restrict__ volt_out,
				   const float* __restrict__ curr_in, float* __restrict__ curr_out,
				   coeff_args qv, coeff_args qi)
{
	__shared__ float s_Vx[2][BY][BX + 1];
	__shared__ float s_Vy[2][BY][BX + 1];
	__shared__ float s_Vz[2][BY][BX + 1];

	const unsigned i_start = box.x0 + blockIdx.z * px;
	if (i_start >= box.x1)
		return;
	const unsigned i_stop = (i_start + px < box.x1) ? (i_start + px) : box.x1;
	const unsigned i_last = (i_stop < nx) ? i_stop : (i_stop - 1);

	const unsigned tx = threadIdx.x;
	const unsigned ty = threadIdx.y;
	const unsigned BX_ACT = BX - 1;
	const unsigned BY_ACT = BY - 1;
	const unsigned k = box.z0 + blockIdx.x * BX_ACT + tx;
	const unsigned j = box.y0 + blockIdx.y * BY_ACT + ty;
	const bool active_jk = (tx < BX_ACT) && (ty < BY_ACT) && (j < box.y1) && (k < box.z1);
	const bool valid_jk = (j < ny) && (k < nz) && (j <= box.y1) && (k <= box.z1);

	// Precompute direct z-slab linear indexing ONCE per thread (32-bit offsets).
	const bool is_zmin = valid_jk && (k < zs.zmin_end);
	const bool is_zmax = valid_jk && (k >= zs.zmax_start);
	const bool has_zpml = is_zmin || is_zmax;
	unsigned z_flux = 0, z_cell = 0, z_comp = 0, z_stride_i = 0;
	if (has_zpml)
	{
		const int s = is_zmax ? 1 : 0;
		const unsigned lk = is_zmax ? (k - zs.zmax_start) : k;
		const unsigned lj = j - zs.s_y0[s];
		const unsigned li = i_start - zs.s_x0[s];
		z_stride_i = zs.s_ny[s] * zs.s_nz[s];
		const unsigned l0 = li * z_stride_i + lj * zs.s_nz[s] + lk;
		z_flux = (unsigned)zs.off[s] + l0;
		z_cell = (unsigned)zs.cell[s] + l0;
		z_comp = (unsigned)zs.comp[s];
	}

	const size_t plane = (size_t)ny * nzp;
	const float* __restrict__ Vx_in = volt_in;
	const float* __restrict__ Vy_in = volt_in + comp;
	const float* __restrict__ Vz_in = volt_in + 2 * comp;
	float* __restrict__ Vx_out = volt_out;
	float* __restrict__ Vy_out = volt_out + comp;
	float* __restrict__ Vz_out = volt_out + 2 * comp;
	const float* __restrict__ Ix_in = curr_in;
	const float* __restrict__ Iy_in = curr_in + comp;
	const float* __restrict__ Iz_in = curr_in + 2 * comp;
	float* __restrict__ Ix_out = curr_out;
	float* __restrict__ Iy_out = curr_out + comp;
	float* __restrict__ Iz_out = curr_out + 2 * comp;

	size_t c = valid_jk ? (((size_t)i_start * ny + j) * nzp + k) : 0;
	float Iy_im = 0.0f, Iz_im = 0.0f;
	if (valid_jk && i_start > 0)
	{
		const size_t c_init = c - plane;
		Iy_im = Iy_in[c_init];
		Iz_im = Iz_in[c_init];
	}

	float pvx = 0.0f, pvy = 0.0f, pvz = 0.0f;
	float pix = 0.0f, piy = 0.0f, piz = 0.0f;
	unsigned cur = 0;

	for (unsigned i = i_start; i <= i_last; ++i, c += plane, z_flux += z_stride_i, z_cell += z_stride_i)
	{
		float vx = 0.0f, vy = 0.0f, vz = 0.0f;
		float ix_c = 0.0f, iy_c = 0.0f, iz_c = 0.0f;

		if (valid_jk)
		{
			const bool write_v = active_jk && (i < i_stop);
			// Issue ALL core loads together before any branch for full memory-level parallelism.
			float vv[3], vi[3];
			load_coeff<C_V>(qv, c, comp, vv, vi);
			ix_c = Ix_in[c];
			iy_c = Iy_in[c];
			iz_c = Iz_in[c];
			if (i == 0)
			{
				Iy_im = iy_c;
				Iz_im = iz_c;
			}
			const float ix_jm = (j > 0) ? Ix_in[c - nzp] : ix_c;
			const float iz_jm = (j > 0) ? Iz_in[c - nzp] : iz_c;
			const float ix_km = (k > 0) ? Ix_in[c - 1] : 0.0f;
			const float iy_km = (k > 0) ? Iy_in[c - 1] : 0.0f;
			vx = Vx_in[c];
			vy = Vy_in[c];
			vz = Vz_in[c];

			const float dx_i = iz_c - iz_jm - iy_c + iy_km;
			const float dy_i = ix_c - ix_km - iz_c + Iz_im;
			const float dz_i = iy_c - Iy_im - ix_c + ix_jm;

			if (!has_zpml)
			{
				vx = vx * vv[0] + vi[0] * dx_i;
				vy = vy * vv[1] + vi[1] * dy_i;
				vz = vz * vv[2] + vi[2] * dz_i;
			}
			else
			{
				const size_t rv = zs.idx16_v ? (size_t)static_cast<const unsigned short*>(zs.idx_v)[z_cell]
											 : (size_t)static_cast<const unsigned*>(zs.idx_v)[z_cell];
				const float* __restrict__ tv = tab_v + 9 * rv;
				const float fx = upml_pre(flux_v_in, z_flux, tv[0], tv[3], vx);
				const float fy = upml_pre(flux_v_in, z_flux + z_comp, tv[1], tv[4], vy);
				const float fz = upml_pre(flux_v_in, z_flux + 2 * z_comp, tv[2], tv[5], vz);
				vx = vx * vv[0] + vi[0] * dx_i;
				vy = vy * vv[1] + vi[1] * dy_i;
				vz = vz * vv[2] + vi[2] * dz_i;
				upml_post(flux_v_out, z_flux, fx, tv[6], vx, write_v);
				upml_post(flux_v_out, z_flux + z_comp, fy, tv[7], vy, write_v);
				upml_post(flux_v_out, z_flux + 2 * z_comp, fz, tv[8], vz, write_v);
			}

			if (write_v)
			{
				Vx_out[c] = vx;
				Vy_out[c] = vy;
				Vz_out[c] = vz;
			}

			s_Vx[cur][ty][tx] = vx;
			s_Vy[cur][ty][tx] = vy;
			s_Vz[cur][ty][tx] = vz;
		}

		if (i > i_start && active_jk)
		{
			const size_t c_prev = c - plane;
			const unsigned prev = cur ^ 1u;
			const bool core_h = (j + 1 < ny);
			float ox = pix, oy = piy, oz = piz;
			if (core_h || has_zpml)
			{
				float ii[3] = {0.0f, 0.0f, 0.0f}, iv[3] = {0.0f, 0.0f, 0.0f};
				float dx_v = 0.0f, dy_v = 0.0f, dz_v = 0.0f;
				if (core_h)
				{
					load_coeff<C_I>(qi, c_prev, comp, ii, iv);
					const float vx_jp = s_Vx[prev][ty + 1][tx];
					const float vz_jp = s_Vz[prev][ty + 1][tx];
					const float vx_kp = (k + 1 < nz) ? s_Vx[prev][ty][tx + 1] : 0.0f;
					const float vy_kp = (k + 1 < nz) ? s_Vy[prev][ty][tx + 1] : 0.0f;
					dx_v = pvz - vz_jp - pvy + vy_kp;
					dy_v = pvx - vx_kp - pvz + vz;
					dz_v = pvy - vy - pvx + vx_jp;
				}
				if (!has_zpml)
				{
					ox = ox * ii[0] + iv[0] * dx_v;
					oy = oy * ii[1] + iv[1] * dy_v;
					oz = oz * ii[2] + iv[2] * dz_v;
				}
				else
				{
					const unsigned z_flux_p = z_flux - z_stride_i;
					const unsigned z_cell_p = z_cell - z_stride_i;
					const size_t ri = zs.idx16_i ? (size_t)static_cast<const unsigned short*>(zs.idx_i)[z_cell_p]
												 : (size_t)static_cast<const unsigned*>(zs.idx_i)[z_cell_p];
					const float* __restrict__ ti = tab_i + 9 * ri;
					const float fx = upml_pre(flux_i_in, z_flux_p, ti[0], ti[3], ox);
					const float fy = upml_pre(flux_i_in, z_flux_p + z_comp, ti[1], ti[4], oy);
					const float fz = upml_pre(flux_i_in, z_flux_p + 2 * z_comp, ti[2], ti[5], oz);
					if (core_h)
					{
						ox = ox * ii[0] + iv[0] * dx_v;
						oy = oy * ii[1] + iv[1] * dy_v;
						oz = oz * ii[2] + iv[2] * dz_v;
					}
					upml_post(flux_i_out, z_flux_p, fx, ti[6], ox);
					upml_post(flux_i_out, z_flux_p + z_comp, fy, ti[7], oy);
					upml_post(flux_i_out, z_flux_p + 2 * z_comp, fz, ti[8], oz);
				}
			}
			Ix_out[c_prev] = ox;
			Iy_out[c_prev] = oy;
			Iz_out[c_prev] = oz;
		}

		pvx = vx;
		pvy = vy;
		pvz = vz;
		pix = ix_c;
		piy = iy_c;
		piz = iz_c;
		Iy_im = iy_c;
		Iz_im = iz_c;
		cur ^= 1u;
		if (i < i_last)
			__syncthreads();
	}

	// Final plane i = nx - 1 (only reached when box.x1 == nx, no x-max PML).
	if (i_stop == nx && active_jk)
	{
		const size_t c_fin = c - plane;
		float ox = pix, oy = piy, oz = piz;
		if (has_zpml)
		{
			const unsigned z_flux_p = z_flux - z_stride_i;
			const unsigned z_cell_p = z_cell - z_stride_i;
			const size_t ri = zs.idx16_i ? (size_t)static_cast<const unsigned short*>(zs.idx_i)[z_cell_p]
										 : (size_t)static_cast<const unsigned*>(zs.idx_i)[z_cell_p];
			const float* __restrict__ ti = tab_i + 9 * ri;
			const float fx = upml_pre(flux_i_in, z_flux_p, ti[0], ti[3], ox);
			const float fy = upml_pre(flux_i_in, z_flux_p + z_comp, ti[1], ti[4], oy);
			const float fz = upml_pre(flux_i_in, z_flux_p + 2 * z_comp, ti[2], ti[5], oz);
			upml_post(flux_i_out, z_flux_p, fx, ti[6], ox);
			upml_post(flux_i_out, z_flux_p + z_comp, fy, ti[7], oy);
			upml_post(flux_i_out, z_flux_p + 2 * z_comp, fz, ti[8], oz);
		}
		Ix_out[c_fin] = ox;
		Iy_out[c_fin] = oy;
		Iz_out[c_fin] = oz;
	}
}

__device__ inline bool shell_decode(const shell_boxes& sb, unsigned& i, unsigned& j, unsigned& k)
{
	const unsigned bid = blockIdx.x;
	unsigned b = 0;
#pragma unroll
	for (unsigned s = 0; s < 6; ++s)
		if (s < sb.count && bid >= sb.off[s])
			b = s;
	const unsigned rem = bid - sb.off[b];
	const unsigned plane_b = sb.gk[b] * sb.gj[b];
	const unsigned bi = rem / plane_b;
	const unsigned r2 = rem - bi * plane_b;
	const unsigned bj = r2 / sb.gk[b];
	const unsigned bk = r2 - bj * sb.gk[b];
	const unsigned lj = bj * blockDim.y + threadIdx.y;
	const unsigned lk = bk * blockDim.x + threadIdx.x;
	if (lj >= sb.ny_b[b] || lk >= sb.nz_b[b])
		return false;
	i = sb.x0[b] + bi;
	j = sb.y0[b] + lj;
	k = sb.z0[b] + lk;
	return true;
}

template <int C>
__global__ void __launch_bounds__(CORE_MAX_THREADS)
k_update_volt_shell(shell_boxes sb, unsigned ny, unsigned nzp, size_t comp,
					const float* __restrict__ volt_in, float* __restrict__ volt_out,
					const float* __restrict__ curr_in, coeff_args q, upml_half h)
{
	unsigned i, j, k;
	if (!shell_decode(sb, i, j, k))
		return;
	const size_t plane = (size_t)ny * nzp;
	const size_t c = ((size_t)i * ny + j) * nzp + k;
	upml_cell u = {0, 0, NULL};
	const bool pml = upml_find(h, i, j, k, &u);
	float vv[3], vi[3];
	load_coeff<C>(q, c, comp, vv, vi);
	const size_t c_im = (i > 0) ? c - plane : c;
	const size_t c_jm = (j > 0) ? c - nzp : c;
	const float* __restrict__ Ix = curr_in;
	const float* __restrict__ Iy = curr_in + comp;
	const float* __restrict__ Iz = curr_in + 2 * comp;
	const float Ix_km = (k > 0) ? Ix[c - 1] : 0.0f;
	const float Iy_km = (k > 0) ? Iy[c - 1] : 0.0f;
	{
		float v = volt_in[c];
		float f = 0.0f;
		if (pml)
			f = upml_pre(h.flux_in, u.x, u.t[0], u.t[3], v);
		v *= vv[0];
		v += vi[0] * (Iz[c] - Iz[c_jm] - Iy[c] + Iy_km);
		if (pml)
			upml_post(h.flux_out, u.x, f, u.t[6], v);
		volt_out[c] = v;
	}
	{
		const size_t cy = c + comp;
		float v = volt_in[cy];
		float f = 0.0f;
		if (pml)
			f = upml_pre(h.flux_in, u.x + u.comp, u.t[1], u.t[4], v);
		v *= vv[1];
		v += vi[1] * (Ix[c] - Ix_km - Iz[c] + Iz[c_im]);
		if (pml)
			upml_post(h.flux_out, u.x + u.comp, f, u.t[7], v);
		volt_out[cy] = v;
	}
	{
		const size_t cz = c + 2 * comp;
		float v = volt_in[cz];
		float f = 0.0f;
		if (pml)
			f = upml_pre(h.flux_in, u.x + 2 * u.comp, u.t[2], u.t[5], v);
		v *= vv[2];
		v += vi[2] * (Iy[c] - Iy[c_im] - Ix[c] + Ix[c_jm]);
		if (pml)
			upml_post(h.flux_out, u.x + 2 * u.comp, f, u.t[8], v);
		volt_out[cz] = v;
	}
}

template <int C>
__global__ void __launch_bounds__(CORE_MAX_THREADS)
k_update_curr_shell(shell_boxes sb, unsigned nx, unsigned ny, unsigned nz, unsigned nzp, size_t comp,
					const float* __restrict__ curr_in, float* __restrict__ curr_out,
					const float* __restrict__ volt_out, coeff_args q, upml_half h)
{
	unsigned i, j, k;
	if (!shell_decode(sb, i, j, k))
		return;
	const bool core = (i + 1 < nx && j + 1 < ny);
	const size_t plane = (size_t)ny * nzp;
	const size_t c = ((size_t)i * ny + j) * nzp + k;
	upml_cell u = {0, 0, NULL};
	const bool pml = upml_find(h, i, j, k, &u);
	if (!core && !pml)
	{
		curr_out[c] = curr_in[c];
		curr_out[c + comp] = curr_in[c + comp];
		curr_out[c + 2 * comp] = curr_in[c + 2 * comp];
		return;
	}
	curr_cell<C>(core, k, nz, c, plane, nzp, comp, curr_in, curr_out, volt_out, q, pml, h.flux_in, h.flux_out, u);
}

// Sparse current patch-up kernel: recomputes curr_out for dirty H-cells
// adjacent to Apply2Voltages edges using untouched curr_in and updated volt.
const unsigned PATCH_BLOCK = 128;

template <bool UPML, int C>
__global__ void __launch_bounds__(PATCH_BLOCK)
k_patch_curr(unsigned count, const unsigned* __restrict__ ci, const unsigned* __restrict__ cj,
			 const unsigned* __restrict__ ck, unsigned nx, unsigned ny, unsigned nz, unsigned nzp, size_t comp,
			 const float* __restrict__ curr_in, float* __restrict__ curr_out, const float* __restrict__ volt,
			 coeff_args q, upml_half h)
{
	const unsigned t = blockIdx.x * PATCH_BLOCK + threadIdx.x;
	if (t >= count)
		return;
	const unsigned i = ci[t], j = cj[t], k = ck[t];
	const bool core = (i + 1 < nx && j + 1 < ny);
	upml_cell u = {0, 0, NULL};
	const bool pml = UPML && upml_find(h, i, j, k, &u);
	const size_t plane = (size_t)ny * nzp;
	const size_t c = ((size_t)i * ny + j) * nzp + k;
	if (!core && !pml)
	{
		curr_out[c] = curr_in[c];
		curr_out[c + comp] = curr_in[c + comp];
		curr_out[c + 2 * comp] = curr_in[c + 2 * comp];
		return;
	}
	curr_cell<C>(core, k, nz, c, plane, nzp, comp, curr_in, curr_out, volt, q, pml, h.flux_in, h.flux_out, u);
}

// Sparse PML-free voltage patch-up kernel: recomputes volt_out[c] from
// volt_in[c] and curr (safe for volt_in == volt_out since CoreV reads volt
// only at its own cell).
template <int C>
__global__ void __launch_bounds__(PATCH_BLOCK)
k_patch_volt(unsigned count, const unsigned* __restrict__ ci, const unsigned* __restrict__ cj,
			 const unsigned* __restrict__ ck, unsigned ny, unsigned nzp, size_t comp,
			 const float* __restrict__ volt_in, float* __restrict__ volt_out,
			 const float* __restrict__ curr, coeff_args q)
{
	const unsigned t = blockIdx.x * PATCH_BLOCK + threadIdx.x;
	if (t >= count)
		return;
	const unsigned i = ci[t], j = cj[t], k = ck[t];
	const size_t plane = (size_t)ny * nzp;
	const size_t c = ((size_t)i * ny + j) * nzp + k;
	float vv[3], vi[3];
	load_coeff<C>(q, c, comp, vv, vi);
	const size_t c_im = (i > 0) ? c - plane : c;
	const size_t c_jm = (j > 0) ? c - nzp : c;
	const float* __restrict__ Ix = curr;
	const float* __restrict__ Iy = curr + comp;
	const float* __restrict__ Iz = curr + 2 * comp;
	const float Ix_km = (k > 0) ? Ix[c - 1] : 0.0f;
	const float Iy_km = (k > 0) ? Iy[c - 1] : 0.0f;
	const float ix = Ix[c], iy = Iy[c], iz = Iz[c];
	volt_out[c] = volt_in[c] * vv[0] + vi[0] * (iz - Iz[c_jm] - iy + Iy_km);
	volt_out[c + comp] = volt_in[c + comp] * vv[1] + vi[1] * (ix - Ix_km - iz + Iz[c_im]);
	volt_out[c + 2 * comp] = volt_in[c + 2 * comp] * vv[2] + vi[2] * (iy - Iy[c_im] - ix + Ix[c_jm]);
}

inline gpuStream_t to_stream(gpu_stream_t s)
{
	return reinterpret_cast<gpuStream_t>(s);
}

bool grid_ok(const gpu_core_grid& g)
{
	return g.nzp >= g.nz && g.nzp % GPU_CORE_ZPAD == 0 && g.nx < 65536;
}

size_t slab_values(const gpu_upml_slab& s)
{
	return (size_t)3 * s.num[0] * s.num[1] * s.num[2];
}

} // namespace

// ---- UPML slabs --------------------------------------------------------------

namespace
{
// The coefficients of one half step of all slabs, compressed: one row of
// nine floats (c[3], cfo[3], cfn[3]) per distinct set, compared bit for bit,
// and one row index per cell (16-bit when rows <= 65536, else 32-bit),
// cells in slab order.
struct upml_table
{
	std::vector<float> rows;
	std::vector<unsigned> idx;
	bool idx16;
};

struct row_key
{
	uint32_t b[9];
	bool operator==(const row_key& o) const
	{
		return memcmp(b, o.b, sizeof(b)) == 0;
	}
};

inline uint64_t row_key_hash(const row_key& k)
{
	uint64_t h = 1469598103934665603ULL;	// FNV-1a
	for (int n = 0; n < 9; ++n)
	{
		h ^= k.b[n];
		h *= 1099511628211ULL;
	}
	return h ^ (h >> 32);
}

class RowKeyTable
{
public:
	enum : unsigned { EMPTY = ~0u };

	explicit RowKeyTable(size_t initial_cap = 1024)
	{
		size_t cap = 1024;
		while (cap < initial_cap)
			cap <<= 1;
		m_mask = cap - 1;
		m_size = 0;
		m_vals.assign(cap, EMPTY);
		m_keys.resize(cap);
	}

	unsigned find_or_insert(const row_key& k, unsigned new_id, bool& inserted)
	{
		if ((m_size + 1) * 10 >= (m_mask + 1) * 7)
			rehash((m_mask + 1) * 2);
		size_t slot = (size_t)row_key_hash(k) & m_mask;
		while (true)
		{
			unsigned v = m_vals[slot];
			if (v == EMPTY)
			{
				m_keys[slot] = k;
				m_vals[slot] = new_id;
				++m_size;
				inserted = true;
				return new_id;
			}
			if (m_keys[slot] == k)
			{
				inserted = false;
				return v;
			}
			slot = (slot + 1) & m_mask;
		}
	}

private:
	void rehash(size_t new_cap)
	{
		std::vector<row_key> old_keys;
		std::vector<unsigned> old_vals;
		old_keys.swap(m_keys);
		old_vals.swap(m_vals);
		m_keys.resize(new_cap);
		m_vals.assign(new_cap, EMPTY);
		m_mask = new_cap - 1;
		for (size_t i = 0; i < old_vals.size(); ++i)
		{
			unsigned v = old_vals[i];
			if (v == EMPTY)
				continue;
			size_t slot = (size_t)row_key_hash(old_keys[i]) & m_mask;
			while (m_vals[slot] != EMPTY)
				slot = (slot + 1) & m_mask;
			m_keys[slot] = old_keys[i];
			m_vals[slot] = v;
		}
	}

	size_t m_mask;
	size_t m_size;
	std::vector<row_key> m_keys;
	std::vector<unsigned> m_vals;
};

// half 0: vv/vvfo/vvfn, 1: ii/iifo/iifn. False if there are more than 2^32
// cells (the index is at most 32 bits).
bool upml_compress(unsigned count, const gpu_upml_slab* slabs, int half, upml_table& t)
{
	size_t cells = 0;
	for (unsigned s = 0; s < count; ++s)
		cells += slab_values(slabs[s]) / 3;
	if (cells > std::numeric_limits<unsigned>::max())
		return false;
	t.idx.resize(cells);
	t.rows.clear();
	RowKeyTable seen(cells > 16384 ? 16384 : 1024);
	unsigned found = 0;
	size_t q = 0;
	for (unsigned s = 0; s < count; ++s)
	{
		const size_t n = slab_values(slabs[s]) / 3;
		const float* a[3] = {half ? slabs[s].ii : slabs[s].vv, half ? slabs[s].iifo : slabs[s].vvfo,
							 half ? slabs[s].iifn : slabs[s].vvfn};
		for (size_t l = 0; l < n; ++l, ++q)
		{
			row_key k;
			for (int c = 0; c < 3; ++c)
				for (int comp = 0; comp < 3; ++comp)
					memcpy(&k.b[3 * c + comp], &a[c][comp * n + l], sizeof(float));
			bool inserted = false;
			unsigned id = seen.find_or_insert(k, found, inserted);
			if (inserted)
			{
				++found;
				const size_t base = t.rows.size();
				t.rows.resize(base + 9);
				memcpy(&t.rows[base], k.b, sizeof(k.b));
			}
			t.idx[q] = id;
		}
	}
	t.idx16 = (found <= 65536u);
	return true;
}

size_t upml_bytes(size_t total, const upml_table t[2], bool db_volt, bool db_curr)
{
	const size_t flux_copies = (db_volt ? 2 : 1) + (db_curr ? 2 : 1);
	const size_t ib0 = t[0].idx.size() * (t[0].idx16 ? sizeof(unsigned short) : sizeof(unsigned));
	const size_t ib1 = t[1].idx.size() * (t[1].idx16 ? sizeof(unsigned short) : sizeof(unsigned));
	return flux_copies * total * sizeof(float) + ib0 + ib1
		   + (t[0].rows.size() + t[1].rows.size()) * sizeof(float)
		   + (total > 0 ? sizeof(upml_geom) + sizeof(zslab_args) : 0);
}
}

struct gpu_upml
{
	gpu_core_grid grid;
	unsigned count;
	unsigned start[GPU_UPML_MAX_SLABS][3];
	unsigned num[GPU_UPML_MAX_SLABS][3];
	size_t off[GPU_UPML_MAX_SLABS];		// first flux float of slab s
	size_t cell[GPU_UPML_MAX_SLABS];	// first cell of slab s
	size_t total;		// flux floats, all slabs
	size_t bytes;		// device memory held
	unsigned rows[2];	// coefficient rows per half step
	bool idx16[2];		// 16-bit row indices per half step
	bool db_flux[2];	// double-buffered flux per half step
	float* d_flux[2][2];// [half][phase]: phase 1 allocated only if db_flux[half]
	void* d_idx[2];		// per half step, unsigned short or unsigned per cell
	float* d_rows[2];	// per half step, the rows
	upml_geom* d_geom;	// shared slab geometry on device
	zslab_args* d_zslab;// direct z-slab descriptor on device
	upml_half half_tmpl[2];	// precomputed kernel args (flux_in/out filled at launch)
	fused_box interior;	// interior box for fused step
	bool use_zslab;		// interior keeps z=[0..nz) contiguous with direct z-slab UPML
	zslab_args zs_tmpl;	// precomputed z-slab descriptor (when use_zslab)
	unsigned shell_n;	// 0..6 disjoint shell boxes covering the complement of interior
	fused_box shell[6];
	fused_box interior2;// interior box for 2-step fused kernel (T=2)
	bool use_zslab2;	// interior2 uses direct z-slab UPML
	unsigned shell2_n;	// 0..6 disjoint shell boxes for 2-step fused kernel
	fused_box shell2[6];
	gpuStream_t aux_stream;	// auxiliary stream to overlap shell2 with interior2
	gpuEvent_t ev_pre;
	gpuEvent_t ev_post;
	bool aux_valid;
};

size_t gpu_upml_bytes_needed_ex(unsigned count, const gpu_upml_slab* slabs,
								bool double_buffer_volt, bool double_buffer_curr)
{
	if (count == 0)
		return 0;
	if (count > GPU_UPML_MAX_SLABS || !slabs)
		return std::numeric_limits<size_t>::max();
	size_t total = 0;
	for (unsigned s = 0; s < count; ++s)
	{
		if (!slabs[s].vv || !slabs[s].vvfo || !slabs[s].vvfn || !slabs[s].ii || !slabs[s].iifo || !slabs[s].iifn)
			return std::numeric_limits<size_t>::max();
		total += slab_values(slabs[s]);
	}
	upml_table t[2];
	for (int h = 0; h < 2; ++h)
		if (!upml_compress(count, slabs, h, t[h]))
			return std::numeric_limits<size_t>::max();
	return upml_bytes(total, t, double_buffer_volt, double_buffer_curr);
}

size_t gpu_upml_bytes_needed(unsigned count, const gpu_upml_slab* slabs)
{
	return gpu_upml_bytes_needed_ex(count, slabs, false, false);
}

void gpu_upml_destroy(gpu_upml* u)
{
	if (!u)
		return;
	for (int h = 0; h < 2; ++h)
	{
		gpu_free(u->d_flux[h][0]);
		gpu_free(u->d_flux[h][1]);
		gpu_free(u->d_idx[h]);
		gpu_free(u->d_rows[h]);
	}
	gpu_free(u->d_geom);
	gpu_free(u->d_zslab);
	if (u->aux_valid)
	{
		(void)gpuEventDestroy(u->ev_pre);
		(void)gpuEventDestroy(u->ev_post);
		(void)gpuStreamDestroy(u->aux_stream);
	}
	delete u;
}

unsigned gpu_upml_count(const gpu_upml* u)
{
	return u ? u->count : 0;
}

size_t gpu_upml_device_bytes(const gpu_upml* u)
{
	return u ? u->bytes : 0;
}

unsigned gpu_upml_rows(const gpu_upml* u, int half)
{
	return u && (half == 0 || half == 1) ? u->rows[half] : 0;
}

gpu_upml* gpu_upml_create_ex(const gpu_core_grid& g, unsigned count, const gpu_upml_slab* slabs,
							 bool double_buffer_volt, bool double_buffer_curr, gpu_stream_t stream)
{
	bool valid = grid_ok(g) && count <= GPU_UPML_MAX_SLABS && (count == 0 || slabs);
	for (unsigned s = 0; valid && s < count; ++s)
	{
		const unsigned n[3] = {g.nx, g.ny, g.nz};
		for (int a = 0; a < 3; ++a)
			valid = valid && slabs[s].num[a] > 0 && slabs[s].start[a] < n[a]
					&& slabs[s].num[a] <= n[a] - slabs[s].start[a];
		valid = valid && slabs[s].vv && slabs[s].vvfo && slabs[s].vvfn && slabs[s].ii && slabs[s].iifo
				&& slabs[s].iifn;
		// disjoint: two boxes overlap only if they overlap on every axis
		for (unsigned t = 0; valid && t < s; ++t)
		{
			bool overlap = true;
			for (int a = 0; a < 3; ++a)
				overlap = overlap && slabs[s].start[a] < slabs[t].start[a] + slabs[t].num[a]
						  && slabs[t].start[a] < slabs[s].start[a] + slabs[s].num[a];
			valid = !overlap;
		}
	}
	upml_table t[2];
	for (int h = 0; valid && h < 2; ++h)
		valid = upml_compress(count, slabs, h, t[h]);
	if (!valid)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}

	gpu_upml* u = new (std::nothrow) gpu_upml();
	if (!u)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	u->grid = g;
	u->count = count;
	u->total = 0;
	u->db_flux[0] = double_buffer_volt;
	u->db_flux[1] = double_buffer_curr;
	size_t cells = 0;
	for (unsigned s = 0; s < count; ++s)
	{
		for (int a = 0; a < 3; ++a)
		{
			u->start[s][a] = slabs[s].start[a];
			u->num[s][a] = slabs[s].num[a];
		}
		u->off[s] = u->total;
		u->cell[s] = cells;
		u->total += slab_values(slabs[s]);
		cells += slab_values(slabs[s]) / 3;
	}
	const size_t bytes = u->total * sizeof(float);
	bool ok = true;
	for (int h = 0; ok && h < 2; ++h)
	{
		u->rows[h] = (unsigned)(t[h].rows.size() / 9);
		u->idx16[h] = t[h].idx16;
		const size_t bi = t[h].idx.size() * (u->idx16[h] ? sizeof(unsigned short) : sizeof(unsigned));
		const size_t br = t[h].rows.size() * sizeof(float);
		ok = (bytes == 0 || gpu_malloc((void**)&u->d_flux[h][0], bytes))
			 && (!u->db_flux[h] || bytes == 0 || gpu_malloc((void**)&u->d_flux[h][1], bytes))
			 && (bi == 0 || gpu_malloc(&u->d_idx[h], bi))
			 && (br == 0 || gpu_malloc((void**)&u->d_rows[h], br));
		if (ok && bi > 0)
		{
			if (u->idx16[h])
			{
				std::vector<unsigned short> i16(t[h].idx.begin(), t[h].idx.end());
				ok = gpu_memcpy_h2d(u->d_idx[h], i16.data(), bi, stream) && gpu_stream_sync(stream);
			}
			else
				ok = gpu_memcpy_h2d(u->d_idx[h], t[h].idx.data(), bi, stream);
		}
		ok = ok && (br == 0 || gpu_memcpy_h2d(u->d_rows[h], t[h].rows.data(), br, stream))
			 && (bytes == 0 || gpu_memset(u->d_flux[h][0], 0, bytes, stream))
			 && (!u->db_flux[h] || bytes == 0 || gpu_memset(u->d_flux[h][1], 0, bytes, stream));
	}
	upml_geom h_geom;
	memset(&h_geom, 0, sizeof(h_geom));
	h_geom.count = u->count;
	for (unsigned s = 0; s < u->count; ++s)
	{
		for (int a = 0; a < 3; ++a)
		{
			h_geom.start[s][a] = u->start[s][a];
			h_geom.num[s][a] = u->num[s][a];
		}
		h_geom.off[s] = u->off[s];
		h_geom.cell[s] = u->cell[s];
		h_geom.comp[s] = (size_t)u->num[s][0] * u->num[s][1] * u->num[s][2];
	}
	if (ok && u->total > 0)
		ok = gpu_malloc((void**)&u->d_geom, sizeof(upml_geom))
			 && gpu_memcpy_h2d(u->d_geom, &h_geom, sizeof(upml_geom), stream);
	ok = ok && gpu_stream_sync(stream);
	if (!ok)
	{
		gpu_upml_destroy(u);
		return NULL;
	}
	for (int h = 0; h < 2; ++h)
	{
		upml_half& tmpl = u->half_tmpl[h];
		memset(&tmpl, 0, sizeof(tmpl));
		tmpl.geom = u->d_geom;
		tmpl.idx = u->d_idx[h];
		tmpl.tab = u->d_rows[h];
		tmpl.flux_in = u->d_flux[h][0];
		tmpl.flux_out = u->d_flux[h][0];
		tmpl.idx16 = u->idx16[h] ? 1u : 0u;
	}
	// Compute the interior box and disjoint shell boxes for the fused E+H step.
	// Prefer keeping z=[0..nz) contiguous by handling z-min/z-max UPML slabs
	// directly in k_step_fused_box_z (requires double-buffered volt flux for
	// halo safety); fall back to 6-box shell otherwise.
	{
		u->use_zslab = false;
		memset(&u->zs_tmpl, 0, sizeof(u->zs_tmpl));
		u->shell_n = 0;
		auto add_shell = [&](unsigned x0, unsigned x1, unsigned y0, unsigned y1, unsigned z0, unsigned z1) {
			if (x0 < x1 && y0 < y1 && z0 < z1)
				u->shell[u->shell_n++] = {x0, x1, y0, y1, z0, z1};
		};

		// Step 1: peel x and y full-z face slabs to find [lo_x..hi_x) x [lo_y..hi_y)
		unsigned lox = 0, hix = g.nx, loy = 0, hiy = g.ny;
		bool changed = true;
		while (changed)
		{
			changed = false;
			for (unsigned s = 0; s < u->count; ++s)
			{
				if (u->start[s][2] != 0 || u->num[s][2] != g.nz)
					continue;
				if (u->start[s][1] <= loy && u->start[s][1] + u->num[s][1] >= hiy)
				{
					if (u->start[s][0] <= lox && u->start[s][0] + u->num[s][0] > lox)
					{
						lox = u->start[s][0] + u->num[s][0];
						changed = true;
					}
					if (u->start[s][0] < hix && u->start[s][0] + u->num[s][0] >= hix)
					{
						hix = u->start[s][0];
						changed = true;
					}
				}
				if (u->start[s][0] <= lox && u->start[s][0] + u->num[s][0] >= hix)
				{
					if (u->start[s][1] <= loy && u->start[s][1] + u->num[s][1] > loy)
					{
						loy = u->start[s][1] + u->num[s][1];
						changed = true;
					}
					if (u->start[s][1] < hiy && u->start[s][1] + u->num[s][1] >= hiy)
					{
						hiy = u->start[s][1];
						changed = true;
					}
				}
			}
		}

		// Step 2: check if every slab overlapping [lox..hix) x [loy..hiy) x [0..nz)
		// is a clean z-min or z-max slab covering [lox..hix) x [loy..hiy).
		int zmin_s = -1, zmax_s = -1;
		bool z_ok = (lox < hix && loy < hiy);
		for (unsigned s = 0; z_ok && s < u->count; ++s)
		{
			const bool ov_xy = (lox < u->start[s][0] + u->num[s][0] && u->start[s][0] < hix
								&& loy < u->start[s][1] + u->num[s][1] && u->start[s][1] < hiy);
			if (!ov_xy)
				continue;
			const bool covers_xy = (u->start[s][0] <= lox && u->start[s][0] + u->num[s][0] >= hix
									&& u->start[s][1] <= loy && u->start[s][1] + u->num[s][1] >= hiy);
			if (covers_xy && u->start[s][2] == 0 && zmin_s < 0)
				zmin_s = (int)s;
			else if (covers_xy && u->start[s][2] + u->num[s][2] == g.nz && zmax_s < 0)
				zmax_s = (int)s;
			else
				z_ok = false;
		}

		const unsigned fx0 = lox, fx1 = (hix < g.nx && hix > lox) ? hix - 1 : hix;
		const unsigned fy0 = loy, fy1 = (hiy < g.ny && hiy > loy) ? hiy - 1 : hiy;
		const bool has_z = (zmin_s >= 0 || zmax_s >= 0);

		if (z_ok && fx0 < fx1 && fy0 < fy1 && (!has_z || (u->db_flux[0] && u->total <= 0xffffffffu)))
		{
			u->interior = {fx0, fx1, fy0, fy1, 0, g.nz};
			add_shell(0, fx0, 0, g.ny, 0, g.nz);
			add_shell(fx1, g.nx, 0, g.ny, 0, g.nz);
			add_shell(fx0, fx1, 0, fy0, 0, g.nz);
			add_shell(fx0, fx1, fy1, g.ny, 0, g.nz);
			if (has_z)
			{
				u->use_zslab = true;
				zslab_args& zs = u->zs_tmpl;
				zs.zmin_end = (zmin_s >= 0) ? u->num[zmin_s][2] : 0;
				zs.zmax_start = (zmax_s >= 0) ? u->start[zmax_s][2] : g.nz;
				const int zidx[2] = {zmin_s, zmax_s};
				for (int q = 0; q < 2; ++q)
				{
					if (zidx[q] < 0)
						continue;
					const unsigned s = (unsigned)zidx[q];
					zs.s_x0[q] = u->start[s][0];
					zs.s_y0[q] = u->start[s][1];
					zs.s_ny[q] = u->num[s][1];
					zs.s_nz[q] = u->num[s][2];
					zs.off[q] = u->off[s];
					zs.cell[q] = u->cell[s];
					zs.comp[q] = (size_t)u->num[s][0] * u->num[s][1] * u->num[s][2];
				}
				zs.idx_v = u->d_idx[0];
				zs.tab_v = u->d_rows[0];
				zs.idx16_v = u->idx16[0] ? 1u : 0u;
				zs.idx_i = u->d_idx[1];
				zs.tab_i = u->d_rows[1];
				zs.idx16_i = u->idx16[1] ? 1u : 0u;
			}
		}
		else
		{
			// Fallback: general 3D PML-free interior + up to 6 shell boxes.
			unsigned lo[3] = {lox, loy, 0};
			unsigned hi[3] = {hix, hiy, g.nz};
			if (zmin_s >= 0)
				lo[2] = u->num[zmin_s][2];
			if (zmax_s >= 0)
				hi[2] = u->start[zmax_s][2];
			bool clean = (lo[0] < hi[0] && lo[1] < hi[1] && lo[2] < hi[2]);
			for (unsigned s = 0; clean && s < u->count; ++s)
			{
				bool ov = true;
				for (int a = 0; a < 3; ++a)
					ov = ov && lo[a] < u->start[s][a] + u->num[s][a] && u->start[s][a] < hi[a];
				if (ov)
					clean = false;
			}
			const unsigned fz0 = lo[2], fz1 = (hi[2] < g.nz && hi[2] > lo[2]) ? hi[2] - 1 : hi[2];
			if (clean && fx0 < fx1 && fy0 < fy1 && fz0 < fz1)
			{
				u->interior = {fx0, fx1, fy0, fy1, fz0, fz1};
				add_shell(0, fx0, 0, g.ny, 0, g.nz);
				add_shell(fx1, g.nx, 0, g.ny, 0, g.nz);
				add_shell(fx0, fx1, 0, fy0, 0, g.nz);
				add_shell(fx0, fx1, fy1, g.ny, 0, g.nz);
				add_shell(fx0, fx1, fy0, fy1, 0, fz0);
				add_shell(fx0, fx1, fy0, fy1, fz1, g.nz);
			}
			else
			{
				u->interior = {0, 0, 0, 0, 0, 0};
				add_shell(0, g.nx, 0, g.ny, 0, g.nz);
			}
		}

		// Compute 2-step fused (T=2) interior and shell boxes: halo is -1 on
		// lower faces and +2 on upper faces, so x/y interior shrinks by 1 on
		// lower PML faces and 2 on upper PML faces.
		u->use_zslab2 = false;
		u->shell2_n = 0;
		auto add_shell2 = [&](unsigned x0, unsigned x1, unsigned y0, unsigned y1, unsigned z0, unsigned z1) {
			if (x0 < x1 && y0 < y1 && z0 < z1)
				u->shell2[u->shell2_n++] = {x0, x1, y0, y1, z0, z1};
		};
		const unsigned fx0_2 = (lox > 0) ? (lox + 1) : 0;
		const unsigned fx1_2 = (hix < g.nx) ? (hix >= 2 ? hix - 2 : 0) : g.nx;
		const unsigned fy0_2 = (loy > 0) ? (loy + 1) : 0;
		const unsigned fy1_2 = (hiy < g.ny) ? (hiy >= 2 ? hiy - 2 : 0) : g.ny;
		if (z_ok && fx0_2 < fx1_2 && fy0_2 < fy1_2
			&& (!has_z || (u->db_flux[0] && u->db_flux[1] && u->total <= 0xffffffffu)))
		{
			u->interior2 = {fx0_2, fx1_2, fy0_2, fy1_2, 0, g.nz};
			u->use_zslab2 = has_z;
			add_shell2(0, fx0_2, 0, g.ny, 0, g.nz);
			add_shell2(fx1_2, g.nx, 0, g.ny, 0, g.nz);
			add_shell2(fx0_2, fx1_2, 0, fy0_2, 0, g.nz);
			add_shell2(fx0_2, fx1_2, fy1_2, g.ny, 0, g.nz);
		}
		else
		{
			u->interior2 = {0, 0, 0, 0, 0, 0};
			add_shell2(0, g.nx, 0, g.ny, 0, g.nz);
		}
	}
	if (u->total > 0)
	{
		bool zok = gpu_malloc((void**)&u->d_zslab, sizeof(zslab_args))
				   && gpu_memcpy_h2d(u->d_zslab, &u->zs_tmpl, sizeof(zslab_args), stream)
				   && gpu_stream_sync(stream);
		if (!zok)
		{
			gpu_upml_destroy(u);
			return NULL;
		}
	}
	if (u->shell2_n > 0)
	{
		if (gpuStreamCreateWithFlags(&u->aux_stream, gpuStreamNonBlocking) == gpuSuccess)
		{
			if (gpuEventCreateWithFlags(&u->ev_pre, gpuEventDisableTiming) == gpuSuccess
				&& gpuEventCreateWithFlags(&u->ev_post, gpuEventDisableTiming) == gpuSuccess)
			{
				u->aux_valid = true;
			}
			else
			{
				if (u->ev_pre) (void)gpuEventDestroy(u->ev_pre);
				if (u->ev_post) (void)gpuEventDestroy(u->ev_post);
				(void)gpuStreamDestroy(u->aux_stream);
				u->ev_pre = 0;
				u->ev_post = 0;
				u->aux_stream = 0;
				(void)gpuGetLastError();
			}
		}
		else
		{
			(void)gpuGetLastError();
		}
	}
	u->bytes = upml_bytes(u->total, t, double_buffer_volt, double_buffer_curr);
	return u;
}

gpu_upml* gpu_upml_create(const gpu_core_grid& g, unsigned count, const gpu_upml_slab* slabs, gpu_stream_t stream)
{
	return gpu_upml_create_ex(g, count, slabs, false, false, stream);
}

bool gpu_upml_download_flux_phase(const gpu_upml* u, unsigned s, int volt_phase, int curr_phase,
								  float* volt_flux, float* curr_flux, gpu_stream_t stream)
{
	if (!u || s >= u->count || (volt_phase != 0 && volt_phase != 1) || (curr_phase != 0 && curr_phase != 1))
		return GPU_CHECK(gpuErrorInvalidValue);
	const int vp = u->db_flux[0] ? volt_phase : 0;
	const int cp = u->db_flux[1] ? curr_phase : 0;
	const size_t sb = (size_t)3 * u->num[s][0] * u->num[s][1] * u->num[s][2] * sizeof(float);
	return gpu_memcpy_d2h(volt_flux, u->d_flux[0][vp] + u->off[s], sb, stream)
		   && gpu_memcpy_d2h(curr_flux, u->d_flux[1][cp] + u->off[s], sb, stream) && gpu_stream_sync(stream);
}

bool gpu_upml_download_flux(const gpu_upml* u, unsigned s, float* volt_flux, float* curr_flux, gpu_stream_t stream)
{
	return gpu_upml_download_flux_phase(u, s, 0, 0, volt_flux, curr_flux, stream);
}

float* gpu_upml_flux_ptr(const gpu_upml* u, int half, int phase, unsigned s, unsigned comp, unsigned x_rel)
{
	if (!u || (half != 0 && half != 1) || s >= u->count || comp >= 3 || x_rel >= u->num[s][0])
		return NULL;
	const int p = u->db_flux[half] ? (phase & 1) : 0;
	const size_t plane = (size_t)u->num[s][1] * u->num[s][2];
	const size_t sc = (size_t)u->num[s][0] * plane;
	return u->d_flux[half][p] + u->off[s] + comp * sc + (size_t)x_rel * plane;
}

bool gpu_upml_slab_box(const gpu_upml* u, unsigned s, unsigned start[3], unsigned num[3])
{
	if (!u || s >= u->count)
		return false;
	for (int a = 0; a < 3; ++a)
	{
		start[a] = u->start[s][a];
		num[a] = u->num[s][a];
	}
	return true;
}

// ---- launch shape -----------------------------------------------------------------

namespace
{
// The choices per architecture, from bench_core --sweep and --table (see
// gpu_backend.h and tests/gpu/baseline/gpu_results.txt for the
// measurements behind them).
struct launch_entry
{
	const char* arch;		// prefix of the architecture name
	gpu_core_launch l;
	unsigned table_rows;	// gpu_core_table_rows_max
};
const launch_entry LAUNCH_TABLE[] = {
	{"gfx1100", {16, 4}, 1u << 21},
	{"sm_120", {32, 4}, 1u << 19},
};
const gpu_core_launch LAUNCH_DEFAULT = {32, 8};
const unsigned TABLE_ROWS_DEFAULT = 1u << 16;

const launch_entry* arch_entry(const char* arch)
{
	for (size_t n = 0; arch && n < sizeof(LAUNCH_TABLE) / sizeof(LAUNCH_TABLE[0]); ++n)
		if (!strncmp(arch, LAUNCH_TABLE[n].arch, strlen(LAUNCH_TABLE[n].arch)))
			return &LAUNCH_TABLE[n];
	return NULL;
}

// The architecture of the current device, "" if it cannot be queried.
void current_arch(char* arch, size_t len)
{
	arch[0] = 0;
	int dev = 0;
	gpuDeviceProp_t prop;
	if (gpuGetDevice(&dev) == gpuSuccess && gpuGetDeviceProperties(&prop, dev) == gpuSuccess)
		GPU_ARCH_NAME(prop, arch, len);
}

gpu_core_launch g_launch;
bool g_launch_set = false;
const char* g_launch_source = "";
char g_launch_source_buf[192];

bool parse_launch(const char* text, gpu_core_launch* l)
{
	unsigned bx = 0, by = 0;
	char extra = 0;
	if (sscanf(text, "%ux%u%c", &bx, &by, &extra) != 2)
		return false;
	l->bx = bx;
	l->by = by;
	return gpu_core_launch_valid(*l);
}

const gpu_core_launch& launch_shape()
{
	if (!g_launch_set)
		gpu_core_get_launch(NULL);
	return g_launch;
}
}

bool gpu_core_launch_valid(const gpu_core_launch& l)
{
	return l.bx >= 1 && l.by >= 1 && l.bx <= CORE_MAX_THREADS && l.by <= CORE_MAX_THREADS
		   && l.bx * l.by <= CORE_MAX_THREADS;
}

gpu_core_launch gpu_core_launch_for_arch(const char* arch, bool* measured)
{
	const launch_entry* e = arch_entry(arch);
	if (measured)
		*measured = e != NULL;
	return e ? e->l : LAUNCH_DEFAULT;
}

unsigned gpu_core_table_rows_for_arch(const char* arch)
{
	const launch_entry* e = arch_entry(arch);
	return e ? e->table_rows : TABLE_ROWS_DEFAULT;
}

unsigned gpu_core_table_rows_max()
{
	char arch[64];
	current_arch(arch, sizeof(arch));
	return gpu_core_table_rows_for_arch(arch);
}

gpu_core_launch gpu_core_get_launch(const char** source)
{
	if (!g_launch_set)
	{
		const char* env = getenv("OPENEMS_GPU_CORE_LAUNCH");
		gpu_core_launch l;
		if (env && *env && parse_launch(env, &l))
		{
			g_launch = l;
			g_launch_source = "OPENEMS_GPU_CORE_LAUNCH";
		}
		else
		{
			char arch[64];
			current_arch(arch, sizeof(arch));
			bool measured = false;
			g_launch = gpu_core_launch_for_arch(arch, &measured);
			snprintf(g_launch_source_buf, sizeof(g_launch_source_buf), "%s %s%s",
					 measured ? "table entry for" : "default, no table entry for", arch[0] ? arch : "?",
					 env && *env ? " (OPENEMS_GPU_CORE_LAUNCH ignored: not BXxBY within 256 threads)" : "");
			g_launch_source = g_launch_source_buf;
		}
		g_launch_set = true;
	}
	if (source)
		*source = g_launch_source;
	return g_launch;
}

bool gpu_core_set_launch(const gpu_core_launch& l)
{
	if (!gpu_core_launch_valid(l))
		return GPU_CHECK(gpuErrorInvalidValue);
	g_launch = l;
	g_launch_set = true;
	g_launch_source = "set by the caller";
	return true;
}

void gpu_core_reset_launch()
{
	g_launch_set = false;
}

// ---- core updates ----------------------------------------------------------------

namespace
{
// The kernel argument for one half step: 0 = voltages, 1 = currents.
upml_half upml_args(const gpu_upml* u, int half, int phase = 0, bool flip_out = false)
{
	if (!u)
	{
		upml_half h;
		memset(&h, 0, sizeof(h));
		return h;
	}
	upml_half h = u->half_tmpl[half];
	const int p_in = u->db_flux[half] ? (phase & 1) : 0;
	const int p_out = (u->db_flux[half] && flip_out) ? (p_in ^ 1) : p_in;
	h.flux_in = u->d_flux[half][p_in];
	h.flux_out = u->d_flux[half][p_out];
	return h;
}

bool upml_matches(const gpu_upml* u, const gpu_core_grid& g)
{
	return !u || (u->grid.nx == g.nx && u->grid.ny == g.ny && u->grid.nz == g.nz && u->grid.nzp == g.nzp);
}

template <int C>
bool launch_volt(const gpu_core_grid& g, unsigned i_begin, unsigned i_end, float* volt, const float* curr,
				 const coeff_args& q, gpuStream_t st, const gpu_upml* upml)
{
	if (i_begin >= i_end)
		return true;
	const gpu_core_launch& L = launch_shape();
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	const dim3 block(L.bx, L.by, 1);
	const dim3 grid((g.nz + L.bx - 1) / L.bx, (g.ny + L.by - 1) / L.by, i_end - i_begin);
	if (upml && upml->count)
		k_update_volt_upml<C><<<grid, block, 0, st>>>(i_begin, g.ny, g.nz, g.nzp, comp, volt, curr, q,
													  upml_args(upml, 0));
	else
		k_update_volt_nopml<C><<<grid, block, 0, st>>>(i_begin, g.ny, g.nz, g.nzp, comp, volt, curr, q);
	return GPU_CHECK_LAUNCH();
}

template <int C>
bool launch_curr(const gpu_core_grid& g, unsigned i_begin, unsigned i_end, float* curr, const float* volt,
				 const coeff_args& q, gpuStream_t st, const gpu_upml* upml)
{
	if (i_begin >= i_end)
		return true;
	const gpu_core_launch& L = launch_shape();
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	const dim3 block(L.bx, L.by, 1);
	if (upml && upml->count)
	{
		const dim3 grid((g.nz + L.bx - 1) / L.bx, (g.ny + L.by - 1) / L.by, i_end - i_begin);
		k_update_curr_upml<C><<<grid, block, 0, st>>>(i_begin, g.nx, g.ny, g.nz, g.nzp, comp, curr, volt, q,
													  upml_args(upml, 1));
	}
	else
	{
		if (g.nx < 2 || g.ny < 2)
			return true;	// no H cell the core updates
		const unsigned cur_end = (i_end < g.nx - 1) ? i_end : (g.nx - 1);
		if (i_begin >= cur_end)
			return true;
		const dim3 grid((g.nz + L.bx - 1) / L.bx, (g.ny - 1 + L.by - 1) / L.by, cur_end - i_begin);
		k_update_curr_nopml<C><<<grid, block, 0, st>>>(i_begin, g.ny, g.nz, g.nzp, comp, curr, volt, q);
	}
	return GPU_CHECK_LAUNCH();
}

template <int C_V, int C_I>
bool launch_fused(const gpu_core_grid& g, const float* volt_in, float* volt_out,
				  const float* curr_in, float* curr_out, const coeff_args& qv, const coeff_args& qi,
				  gpuStream_t st, const gpu_upml* upml, int vp, int cp)
{
	const unsigned BX_ACT = FUSED_BX - 1;
	const unsigned BY_ACT = FUSED_BY - 1;
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	const fused_box box = (upml && upml->count) ? upml->interior : fused_box{0, g.nx, 0, g.ny, 0, g.nz};
	if (box.x0 < box.x1 && box.y0 < box.y1 && box.z0 < box.z1)
	{
		const dim3 block(FUSED_BX, FUSED_BY, 1);
		const dim3 grid(((box.z1 - box.z0) + BX_ACT - 1) / BX_ACT,
						((box.y1 - box.y0) + BY_ACT - 1) / BY_ACT,
						((box.x1 - box.x0) + FUSED_PX - 1) / FUSED_PX);
		if (upml && upml->use_zslab)
		{
			const int vp_in = upml->db_flux[0] ? (vp & 1) : 0;
			const int vp_out = upml->db_flux[0] ? (vp_in ^ 1) : vp_in;
			const int cp_in = upml->db_flux[1] ? (cp & 1) : 0;
			const int cp_out = upml->db_flux[1] ? (cp_in ^ 1) : cp_in;
			k_step_fused_box_z<C_V, C_I, FUSED_BX, FUSED_BY><<<grid, block, 0, st>>>(
				g.nx, g.ny, g.nz, g.nzp, comp, FUSED_PX, box, upml->zs_tmpl,
				upml->d_flux[0][vp_in], upml->d_flux[0][vp_out],
				upml->d_flux[1][cp_in], upml->d_flux[1][cp_out],
				upml->d_rows[0], upml->d_rows[1],
				volt_in, volt_out, curr_in, curr_out, qv, qi);
		}
		else
		{
			k_step_fused_box<C_V, C_I, FUSED_BX, FUSED_BY><<<grid, block, 0, st>>>(
				g.nx, g.ny, g.nz, g.nzp, comp, FUSED_PX, box, volt_in, volt_out, curr_in, curr_out, qv, qi);
		}
		if (!GPU_CHECK_LAUNCH())
			return false;
	}
	if (upml && upml->count && upml->shell_n > 0)
	{
		const gpu_core_launch& L = launch_shape();
		shell_boxes sb;
		memset(&sb, 0, sizeof(sb));
		sb.count = upml->shell_n;
		unsigned acc = 0;
		for (unsigned b = 0; b < upml->shell_n; ++b)
		{
			const fused_box& bx = upml->shell[b];
			const unsigned nx_b = bx.x1 - bx.x0;
			const unsigned ny_b = bx.y1 - bx.y0;
			const unsigned nz_b = bx.z1 - bx.z0;
			const unsigned gk = (nz_b + L.bx - 1) / L.bx;
			const unsigned gj = (ny_b + L.by - 1) / L.by;
			sb.x0[b] = bx.x0;
			sb.y0[b] = bx.y0;
			sb.z0[b] = bx.z0;
			sb.ny_b[b] = ny_b;
			sb.nz_b[b] = nz_b;
			sb.gk[b] = gk;
			sb.gj[b] = gj;
			sb.off[b] = acc;
			acc += nx_b * gj * gk;
		}
		sb.off[sb.count] = acc;
		if (acc > 0)
		{
			const dim3 sblock(L.bx, L.by, 1);
			const upml_half hv = upml_args(upml, 0, vp, true);
			const upml_half hi = upml_args(upml, 1, cp, true);
			k_update_volt_shell<C_V><<<acc, sblock, 0, st>>>(sb, g.ny, g.nzp, comp, volt_in, volt_out, curr_in, qv, hv);
			if (!GPU_CHECK_LAUNCH())
				return false;
			k_update_curr_shell<C_I><<<acc, sblock, 0, st>>>(sb, g.nx, g.ny, g.nz, g.nzp, comp, curr_in, curr_out,
															 volt_out, qi, hi);
			if (!GPU_CHECK_LAUNCH())
				return false;
		}
	}
	return true;
}

bool coeff_ok(const gpu_core_coeff& c)
{
	if (c.idx[0] || c.idx[1])
	{
		for (int h = 0; h < 2; ++h)
			if (!c.idx[h] || !c.tab[h] || c.rows[h] == 0 || (c.idx16[h] && c.rows[h] > 65536u))
				return false;
		return true;
	}
	return c.vv && c.vi && c.ii && c.iv;
}

// The arguments of half step 0 (voltages) or 1 (currents), and the mode.
int coeff_mode(const gpu_core_coeff& c, int half, coeff_args* q)
{
	q->a = half ? c.ii : c.vv;
	q->b = half ? c.iv : c.vi;
	q->idx = c.idx[half];
	q->tab = c.tab[half];
	return !c.idx[half] ? C_ARRAYS : (c.idx16[half] ? C_IDX16 : C_IDX32);
}
}

bool gpu_core_update_volt_range(const gpu_core_grid& g, unsigned i_begin, unsigned i_end,
								float* volt, const float* curr, const gpu_core_coeff& c,
								gpu_stream_t stream, const gpu_upml* upml)
{
	if (!grid_ok(g) || !upml_matches(upml, g) || !coeff_ok(c) || i_begin > i_end || i_end > g.nx)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (i_begin == i_end || g.ny == 0 || g.nz == 0)
		return true;
	coeff_args q;
	switch (coeff_mode(c, 0, &q))
	{
	case C_IDX32:
		return launch_volt<C_IDX32>(g, i_begin, i_end, volt, curr, q, to_stream(stream), upml);
	case C_IDX16:
		return launch_volt<C_IDX16>(g, i_begin, i_end, volt, curr, q, to_stream(stream), upml);
	default:
		return launch_volt<C_ARRAYS>(g, i_begin, i_end, volt, curr, q, to_stream(stream), upml);
	}
}

bool gpu_core_update_curr_range(const gpu_core_grid& g, unsigned i_begin, unsigned i_end,
								float* curr, const float* volt, const gpu_core_coeff& c,
								gpu_stream_t stream, const gpu_upml* upml)
{
	if (!grid_ok(g) || !upml_matches(upml, g) || !coeff_ok(c) || i_begin > i_end || i_end > g.nx)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (i_begin == i_end || g.ny == 0 || g.nz == 0)
		return true;
	coeff_args q;
	switch (coeff_mode(c, 1, &q))
	{
	case C_IDX32:
		return launch_curr<C_IDX32>(g, i_begin, i_end, curr, volt, q, to_stream(stream), upml);
	case C_IDX16:
		return launch_curr<C_IDX16>(g, i_begin, i_end, curr, volt, q, to_stream(stream), upml);
	default:
		return launch_curr<C_ARRAYS>(g, i_begin, i_end, curr, volt, q, to_stream(stream), upml);
	}
}

bool gpu_core_update_volt(const gpu_core_grid& g, float* volt, const float* curr, const gpu_core_coeff& c,
						  gpu_stream_t stream, const gpu_upml* upml)
{
	return gpu_core_update_volt_range(g, 0, g.nx, volt, curr, c, stream, upml);
}

bool gpu_core_update_curr(const gpu_core_grid& g, float* curr, const float* volt, const gpu_core_coeff& c,
						  gpu_stream_t stream, const gpu_upml* upml)
{
	return gpu_core_update_curr_range(g, 0, g.nx, curr, volt, c, stream, upml);
}

bool gpu_core_update_volt(const gpu_core_grid& g, float* volt, const float* curr,
						  const float* vv, const float* vi, gpu_stream_t stream, const gpu_upml* upml)
{
	gpu_core_coeff c = gpu_core_coeff();
	c.vv = vv;
	c.vi = vi;
	c.ii = vv;	// unused by the voltage update
	c.iv = vi;
	return gpu_core_update_volt(g, volt, curr, c, stream, upml);
}

bool gpu_core_update_curr(const gpu_core_grid& g, float* curr, const float* volt,
						  const float* ii, const float* iv, gpu_stream_t stream, const gpu_upml* upml)
{
	gpu_core_coeff c = gpu_core_coeff();
	c.vv = ii;	// unused by the current update
	c.vi = iv;
	c.ii = ii;
	c.iv = iv;
	return gpu_core_update_curr(g, curr, volt, c, stream, upml);
}

bool gpu_core_step_fused(const gpu_core_grid& g,
						 const float* volt_in, float* volt_out,
						 const float* curr_in, float* curr_out,
						 const gpu_core_coeff& c, gpu_stream_t stream,
						 const gpu_upml* upml, int volt_flux_phase, int curr_flux_phase)
{
	if (!grid_ok(g) || !upml_matches(upml, g) || !coeff_ok(c)
		|| !volt_in || !volt_out || !curr_in || !curr_out
		|| volt_in == volt_out || curr_in == curr_out
		|| (volt_flux_phase != 0 && volt_flux_phase != 1)
		|| (curr_flux_phase != 0 && curr_flux_phase != 1))
		return GPU_CHECK(gpuErrorInvalidValue);
	if (g.nx == 0 || g.ny == 0 || g.nz == 0)
		return true;
	coeff_args qv, qi;
	const int mv = coeff_mode(c, 0, &qv);
	const int mi = coeff_mode(c, 1, &qi);
	gpuStream_t st = to_stream(stream);
	if (mv == C_IDX16 && mi == C_IDX16)
		return launch_fused<C_IDX16, C_IDX16>(g, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml,
											  volt_flux_phase, curr_flux_phase);
	if (mv == C_IDX32 && mi == C_IDX32)
		return launch_fused<C_IDX32, C_IDX32>(g, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml,
											  volt_flux_phase, curr_flux_phase);
	if (mv == C_ARRAYS && mi == C_ARRAYS)
		return launch_fused<C_ARRAYS, C_ARRAYS>(g, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml,
												volt_flux_phase, curr_flux_phase);
	if (mv == C_IDX16 && mi == C_IDX32)
		return launch_fused<C_IDX16, C_IDX32>(g, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml,
											  volt_flux_phase, curr_flux_phase);
	return launch_fused<C_IDX32, C_IDX16>(g, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml,
										  volt_flux_phase, curr_flux_phase);
}

namespace
{
template <int C_V, int C_I, unsigned BX, unsigned BY>
bool launch_fused2_shape(const gpu_core_grid& g, unsigned px, const float* volt_in, float* volt_out,
						 const float* curr_in, float* curr_out, const coeff_args& qv, const coeff_args& qi,
						 gpuStream_t st, const gpu_upml* upml, int vp, int cp)
{
	const unsigned BX_ACT = BX - 3;
	const unsigned BY_ACT = BY - 3;
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	const fused_box box = (upml && upml->count) ? upml->interior2 : fused_box{0, g.nx, 0, g.ny, 0, g.nz};
	const bool have_int = (box.x0 < box.x1 && box.y0 < box.y1 && box.z0 < box.z1);
	const bool have_shell = (upml && upml->count && upml->shell2_n > 0);
	static int overlap_env = -1;
	if (overlap_env < 0)
	{
		const char* e = getenv("OPENEMS_GPU_SHELL_OVERLAP");
		if (e && !strcmp(e, "0"))
			overlap_env = 0;
		else if (e && !strcmp(e, "1"))
			overlap_env = 1;
		else
			overlap_env = 2; // auto: overlap on planar/short-z grids (nz <= 128)
	}
	const bool do_overlap = have_int && have_shell && upml->aux_valid
							&& (overlap_env == 1 || (overlap_env == 2 && g.nz <= 128u));
	if (do_overlap)
	{
		if (!GPU_CHECK(gpuEventRecord(upml->ev_pre, st))
			|| !GPU_CHECK(gpuStreamWaitEvent(upml->aux_stream, upml->ev_pre, 0)))
			return false;
	}
	if (have_int)
	{
		const dim3 block(BX, BY, 1);
		const dim3 grid(((box.z1 - box.z0) + BX_ACT - 1) / BX_ACT,
						((box.y1 - box.y0) + BY_ACT - 1) / BY_ACT,
						((box.x1 - box.x0) + px - 1) / px);
		if (upml && upml->use_zslab2)
		{
			const int vp_in = vp & 1;
			const int vp_out = vp_in ^ 1;
			const int cp_in = cp & 1;
			const int cp_out = cp_in ^ 1;
			k_step_fused2_box_z<C_V, C_I, BX, BY><<<grid, block, 0, st>>>(
				g.nx, g.ny, g.nz, g.nzp, comp, px, box, upml->d_zslab,
				upml->d_flux[0][vp_in], upml->d_flux[0][vp_out],
				upml->d_flux[1][cp_in], upml->d_flux[1][cp_out],
				volt_in, volt_out, curr_in, curr_out, qv, qi);
		}
		else
		{
			k_step_fused2_box<C_V, C_I, BX, BY><<<grid, block, 0, st>>>(
				g.nx, g.ny, g.nz, g.nzp, comp, px, box, volt_in, volt_out, curr_in, curr_out, qv, qi);
		}
		if (!GPU_CHECK_LAUNCH())
			return false;
	}
	if (have_shell)
	{
		// On HIP (gfx1100), 64x16 fits both y-min/y-max PML_8 slabs (10-11 lines)
		// in a single y-block (BY_ACT=13) with 0 spills; on CUDA, 64x8 avoids
		// exceeding the 64-reg/thread cap at 1024 threads/block.
#if defined(__HIPCC__)
		const unsigned SBX = 64, SBY = 16, SPX = 12;
#else
		const unsigned SBX = 64, SBY = 8, SPX = 12;
#endif
		const unsigned SBX_ACT = SBX - 3, SBY_ACT = SBY - 3;
		shell2_boxes sb;
		memset(&sb, 0, sizeof(sb));
		sb.count = upml->shell2_n;
		unsigned acc = 0;
		for (unsigned b = 0; b < upml->shell2_n; ++b)
		{
			const fused_box& bx = upml->shell2[b];
			sb.box[b] = bx;
			sb.gk[b] = ((bx.z1 - bx.z0) + SBX_ACT - 1) / SBX_ACT;
			sb.gj[b] = ((bx.y1 - bx.y0) + SBY_ACT - 1) / SBY_ACT;
			sb.gi[b] = ((bx.x1 - bx.x0) + SPX - 1) / SPX;
			sb.off[b] = acc;
			acc += sb.gi[b] * sb.gj[b] * sb.gk[b];
		}
		sb.off[sb.count] = acc;
		if (acc > 0)
		{
			const dim3 sblock(SBX, SBY, 1);
			const upml_half hv = upml_args(upml, 0, vp, true);
			const upml_half hi = upml_args(upml, 1, cp, true);
			gpuStream_t shell_st = do_overlap ? upml->aux_stream : st;
			k_step_fused2_shell<C_V, C_I, SBX, SBY><<<acc, sblock, 0, shell_st>>>(
				g.nx, g.ny, g.nz, g.nzp, comp, SPX, sb, hv, hi,
				volt_in, volt_out, curr_in, curr_out, qv, qi);
			if (!GPU_CHECK_LAUNCH())
				return false;
		}
		if (do_overlap)
		{
			if (!GPU_CHECK(gpuEventRecord(upml->ev_post, upml->aux_stream))
				|| !GPU_CHECK(gpuStreamWaitEvent(st, upml->ev_post, 0)))
				return false;
		}
	}
	return true;
}

template <int C_V, int C_I>
bool launch_fused2(const gpu_core_grid& g, const float* volt_in, float* volt_out,
				   const float* curr_in, float* curr_out, const coeff_args& qv, const coeff_args& qi,
				   gpuStream_t st, const gpu_upml* upml, int vp, int cp)
{
	const unsigned px = 12u;
#if defined(__HIPCC__)
	// On gfx1100, 64x16 maximizes no-PML and short-z (<=128) PML_8 throughput;
	// 64x12 gives higher occupancy and lower L1 pressure on taller z-PML grids (>128).
	if (upml && upml->use_zslab2 && g.nz > 128u)
		return launch_fused2_shape<C_V, C_I, 64, 12>(g, px, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml, vp, cp);
	return launch_fused2_shape<C_V, C_I, 64, 16>(g, px, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml, vp, cp);
#else
	// On CUDA, keep threads/block <= 512 for UPML kernels (~74 regs/thread) and
	// <= 768 for PML-free kernels (~46 regs/thread) to stay spill-free.
	if (upml && upml->use_zslab2)
		return launch_fused2_shape<C_V, C_I, 64, 8>(g, px, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml, vp, cp);
	return launch_fused2_shape<C_V, C_I, 64, 12>(g, px, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml, vp, cp);
#endif
}
}

bool gpu_core_step_fused2(const gpu_core_grid& g,
						  const float* volt_in, float* volt_out,
						  const float* curr_in, float* curr_out,
						  const gpu_core_coeff& c, gpu_stream_t stream,
						  const gpu_upml* upml, int volt_flux_phase, int curr_flux_phase)
{
	if (!grid_ok(g) || !upml_matches(upml, g) || !coeff_ok(c)
		|| !volt_in || !volt_out || !curr_in || !curr_out
		|| volt_in == volt_out || curr_in == curr_out
		|| (volt_flux_phase != 0 && volt_flux_phase != 1)
		|| (curr_flux_phase != 0 && curr_flux_phase != 1)
		|| (upml && upml->count && (!upml->db_flux[0] || !upml->db_flux[1])))
		return GPU_CHECK(gpuErrorInvalidValue);
	if (g.nx == 0 || g.ny == 0 || g.nz == 0)
		return true;
	coeff_args qv, qi;
	const int mv = coeff_mode(c, 0, &qv);
	const int mi = coeff_mode(c, 1, &qi);
	gpuStream_t st = to_stream(stream);
	if (mv == C_IDX16 && mi == C_IDX16)
		return launch_fused2<C_IDX16, C_IDX16>(g, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml,
											   volt_flux_phase, curr_flux_phase);
	if (mv == C_IDX32 && mi == C_IDX32)
		return launch_fused2<C_IDX32, C_IDX32>(g, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml,
											   volt_flux_phase, curr_flux_phase);
	if (mv == C_ARRAYS && mi == C_ARRAYS)
		return launch_fused2<C_ARRAYS, C_ARRAYS>(g, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml,
												 volt_flux_phase, curr_flux_phase);
	if (mv == C_IDX16 && mi == C_IDX32)
		return launch_fused2<C_IDX16, C_IDX32>(g, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml,
											   volt_flux_phase, curr_flux_phase);
	return launch_fused2<C_IDX32, C_IDX16>(g, volt_in, volt_out, curr_in, curr_out, qv, qi, st, upml,
										   volt_flux_phase, curr_flux_phase);
}

struct gpu_dirty_curr
{
	unsigned count;
	size_t bytes;
	unsigned* d_ci;
	unsigned* d_cj;
	unsigned* d_ck;
};

gpu_dirty_curr* gpu_dirty_curr_create(unsigned count, const unsigned* ci, const unsigned* cj,
									  const unsigned* ck, gpu_stream_t stream)
{
	if (count > 0 && (!ci || !cj || !ck))
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	gpu_dirty_curr* d = new (std::nothrow) gpu_dirty_curr();
	if (!d)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	d->count = count;
	if (count == 0)
		return d;
	const size_t b = (size_t)count * sizeof(unsigned);
	bool ok = gpu_malloc((void**)&d->d_ci, b) && gpu_malloc((void**)&d->d_cj, b) && gpu_malloc((void**)&d->d_ck, b);
	ok = ok && gpu_memcpy_h2d(d->d_ci, ci, b, stream) && gpu_memcpy_h2d(d->d_cj, cj, b, stream)
		 && gpu_memcpy_h2d(d->d_ck, ck, b, stream) && gpu_stream_sync(stream);
	if (!ok)
	{
		gpu_dirty_curr_destroy(d);
		return NULL;
	}
	d->bytes = 3 * b;
	return d;
}

void gpu_dirty_curr_destroy(gpu_dirty_curr* d)
{
	if (!d)
		return;
	gpu_free(d->d_ci);
	gpu_free(d->d_cj);
	gpu_free(d->d_ck);
	delete d;
}

unsigned gpu_dirty_curr_count(const gpu_dirty_curr* d)
{
	return d ? d->count : 0;
}

size_t gpu_dirty_curr_device_bytes(const gpu_dirty_curr* d)
{
	return d ? d->bytes : 0;
}

namespace
{
template <int C>
bool launch_patch_curr(const gpu_core_grid& g, const gpu_dirty_curr* d,
					   const float* curr_in, float* curr_out, const float* volt,
					   const coeff_args& q, gpuStream_t st, const gpu_upml* upml, int cp)
{
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	const unsigned blocks = (d->count + PATCH_BLOCK - 1) / PATCH_BLOCK;
	const upml_half h = upml_args(upml, 1, cp, true);
	if (upml && upml->count)
		k_patch_curr<true, C><<<blocks, PATCH_BLOCK, 0, st>>>(
			d->count, d->d_ci, d->d_cj, d->d_ck, g.nx, g.ny, g.nz, g.nzp, comp, curr_in, curr_out, volt, q, h);
	else
		k_patch_curr<false, C><<<blocks, PATCH_BLOCK, 0, st>>>(
			d->count, d->d_ci, d->d_cj, d->d_ck, g.nx, g.ny, g.nz, g.nzp, comp, curr_in, curr_out, volt, q, h);
	return GPU_CHECK_LAUNCH();
}
}

bool gpu_core_patch_curr(const gpu_core_grid& g, const gpu_dirty_curr* dirty,
						 const float* curr_in, float* curr_out, const float* volt,
						 const gpu_core_coeff& c, gpu_stream_t stream,
						 const gpu_upml* upml, int curr_flux_phase)
{
	if (!dirty)
		return true;
	if (!grid_ok(g) || !upml_matches(upml, g) || !coeff_ok(c)
		|| !curr_in || !curr_out || !volt
		|| (curr_flux_phase != 0 && curr_flux_phase != 1))
		return GPU_CHECK(gpuErrorInvalidValue);
	if (dirty->count == 0)
		return true;
	coeff_args q;
	switch (coeff_mode(c, 1, &q))
	{
	case C_IDX32:
		return launch_patch_curr<C_IDX32>(g, dirty, curr_in, curr_out, volt, q, to_stream(stream), upml,
										  curr_flux_phase);
	case C_IDX16:
		return launch_patch_curr<C_IDX16>(g, dirty, curr_in, curr_out, volt, q, to_stream(stream), upml,
										  curr_flux_phase);
	default:
		return launch_patch_curr<C_ARRAYS>(g, dirty, curr_in, curr_out, volt, q, to_stream(stream), upml,
										   curr_flux_phase);
	}
}

bool gpu_core_patch_volt(const gpu_core_grid& g, const gpu_dirty_curr* dirty,
						 const float* volt_in, float* volt_out, const float* curr,
						 const gpu_core_coeff& c, gpu_stream_t stream)
{
	if (!dirty)
		return true;
	if (!grid_ok(g) || !coeff_ok(c) || !volt_in || !volt_out || !curr)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (dirty->count == 0)
		return true;
	coeff_args q;
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	const unsigned blocks = (dirty->count + PATCH_BLOCK - 1) / PATCH_BLOCK;
	gpuStream_t st = to_stream(stream);
	switch (coeff_mode(c, 0, &q))
	{
	case C_IDX32:
		k_patch_volt<C_IDX32><<<blocks, PATCH_BLOCK, 0, st>>>(
			dirty->count, dirty->d_ci, dirty->d_cj, dirty->d_ck, g.ny, g.nzp, comp, volt_in, volt_out, curr, q);
		break;
	case C_IDX16:
		k_patch_volt<C_IDX16><<<blocks, PATCH_BLOCK, 0, st>>>(
			dirty->count, dirty->d_ci, dirty->d_cj, dirty->d_ck, g.ny, g.nzp, comp, volt_in, volt_out, curr, q);
		break;
	default:
		k_patch_volt<C_ARRAYS><<<blocks, PATCH_BLOCK, 0, st>>>(
			dirty->count, dirty->d_ci, dirty->d_cj, dirty->d_ck, g.ny, g.nzp, comp, volt_in, volt_out, curr, q);
		break;
	}
	return GPU_CHECK_LAUNCH();
}

// ---- benchmark helper -------------------------------------------------------------

namespace
{
__global__ void __launch_bounds__(256)
k_bench_stream(size_t n, float* __restrict__ v, const float* __restrict__ a, const float* __restrict__ b,
			   const float* __restrict__ c)
{
	const size_t x = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (x < n)
		v[x] = v[x] * a[x] + b[x] * c[x];
}
}

bool gpu_bench_stream(size_t n, float* v, const float* a, const float* b, const float* c, gpu_stream_t stream)
{
	if (n == 0)
		return true;
	k_bench_stream<<<(unsigned)((n + 255) / 256), 256, 0, to_stream(stream)>>>(n, v, a, b, c);
	return GPU_CHECK_LAUNCH();
}
