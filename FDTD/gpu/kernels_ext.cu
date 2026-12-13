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

// Sparse extension kernels of the GPU engine. Each one transliterates its
// CPU engine extension (FDTD/extensions/engine_ext_*.cpp) with the same
// operand order; the library is compiled without FMA contraction.

#include "gpu_runtime.h"
#include "gpu_backend.h"

#include <algorithm>
#include <limits>
#include <new>
#include <vector>

namespace
{

inline gpuStream_t to_stream(gpu_stream_t s)
{
	return reinterpret_cast<gpuStream_t>(s);
}

const unsigned EXC_BLOCK = 128;

// One thread per target field value. Its entries are applied in their
// original order, as Engine_Ext_Excitation::Apply2VoltagesImpl /
// Apply2CurrentImpl does (engine_ext_excitation.cpp):
//   exc_pos = numTS - delay; exc_pos *= (exc_pos>0); exc_pos %= p;
//   exc_pos *= (exc_pos<length); F = F + amp*signal[exc_pos]
// Entries past the end of the signal still add amp*signal[0], as the CPU
// does (signal[0] is 1 for a step excitation, and adding +0 turns -0 into
// +0), so a finished excitation is not skipped.
template <bool NEED_MOD>
__device__ __forceinline__ void exc_apply_body(
	unsigned targets, const unsigned long long* __restrict__ target,
	const unsigned* __restrict__ first, const unsigned* __restrict__ delay,
	const float* __restrict__ amp, const float* __restrict__ signal,
	int length, int numTS, int p, float* __restrict__ field)
{
	const unsigned t = blockIdx.x * EXC_BLOCK + threadIdx.x;
	if (t >= targets)
		return;
	const unsigned long long idx = target[t];
	float f = field[idx];
	const unsigned end = first[t + 1];
	for (unsigned e = first[t]; e < end; ++e)
	{
		int exc_pos = numTS - (int)delay[e];
		exc_pos *= (exc_pos > 0);
		if (NEED_MOD)
			exc_pos %= p;
		exc_pos *= (exc_pos < length);
		f = f + amp[e] * signal[exc_pos];
	}
	field[idx] = f;
}

template <bool NEED_MOD>
__global__ void __launch_bounds__(EXC_BLOCK)
k_exc_apply(unsigned targets, const unsigned long long* __restrict__ target,
			const unsigned* __restrict__ first, const unsigned* __restrict__ delay,
			const float* __restrict__ amp, const float* __restrict__ signal,
			int length, int numTS, int p, float* __restrict__ field)
{
	exc_apply_body<NEED_MOD>(targets, target, first, delay, amp, signal, length, numTS, p, field);
}

template <bool NEED_MOD>
__global__ void __launch_bounds__(EXC_BLOCK)
k_exc_apply_devts(unsigned targets, const unsigned long long* __restrict__ target,
				  const unsigned* __restrict__ first, const unsigned* __restrict__ delay,
				  const float* __restrict__ amp, const float* __restrict__ signal,
				  int length, const unsigned int* __restrict__ d_ts, unsigned int ts_offset, int p,
				  float* __restrict__ field)
{
	const int numTS = (int)(*d_ts + ts_offset);
	exc_apply_body<NEED_MOD>(targets, target, first, delay, amp, signal, length, numTS, p, field);
}

// Engine_Ext_TFSF::DoPostVoltageUpdates / DoPostCurrentUpdates:
// one thread per target field value; entries on shared box corners run in
// CPU traversal order. Matches engine_ext_tfsf.cpp's double promotion of
// (1.0 - dd) * amp * sig0 and float evaluation of dd * amp * sig1.
template <bool PERIODIC>
__device__ __forceinline__ void tfsf_apply_body(
	unsigned targets, const unsigned long long* __restrict__ target,
	const unsigned* __restrict__ first, const unsigned* __restrict__ delay,
	const float* __restrict__ delay_delta, const float* __restrict__ amp,
	const float* __restrict__ signal, unsigned length, unsigned numTS, unsigned p,
	float* __restrict__ field)
{
	const unsigned t = blockIdx.x * EXC_BLOCK + threadIdx.x;
	if (t >= targets)
		return;
	const unsigned long long idx = target[t];
	float f = field[idx];
	const unsigned end = first[t + 1];
	for (unsigned e = first[t]; e < end; ++e)
	{
		const unsigned d0 = delay[e];
		const unsigned d1 = d0 + 1u;
		unsigned i0 = (numTS < d0) ? 0u : (numTS - d0);
		unsigned i1 = (numTS < d1) ? 0u : (numTS - d1);
		if (PERIODIC)
		{
			i0 %= p;
			i1 %= p;
		}
		else
		{
			if (i0 >= length)
				i0 = 0u;
			if (i1 >= length)
				i1 = 0u;
		}
		const float dd = delay_delta[e];
		const float a = amp[e];
		const double term0 = (1.0 - (double)dd) * (double)a * (double)signal[i0];
		const float term1 = (dd * a) * signal[i1];
		f = (float)(((double)f + term0) + (double)term1);
	}
	field[idx] = f;
}

template <bool PERIODIC>
__global__ void __launch_bounds__(EXC_BLOCK)
k_tfsf_apply(unsigned targets, const unsigned long long* __restrict__ target,
			 const unsigned* __restrict__ first, const unsigned* __restrict__ delay,
			 const float* __restrict__ delay_delta, const float* __restrict__ amp,
			 const float* __restrict__ signal, unsigned length, unsigned numTS, unsigned p,
			 float* __restrict__ field)
{
	tfsf_apply_body<PERIODIC>(targets, target, first, delay, delay_delta, amp, signal, length, numTS, p, field);
}

template <bool PERIODIC>
__global__ void __launch_bounds__(EXC_BLOCK)
k_tfsf_apply_devts(unsigned targets, const unsigned long long* __restrict__ target,
				   const unsigned* __restrict__ first, const unsigned* __restrict__ delay,
				   const float* __restrict__ delay_delta, const float* __restrict__ amp,
				   const float* __restrict__ signal, unsigned length, const unsigned int* __restrict__ d_ts,
				   unsigned int ts_offset, unsigned p, float* __restrict__ field)
{
	const unsigned numTS = *d_ts + ts_offset;
	tfsf_apply_body<PERIODIC>(targets, target, first, delay, delay_delta, amp, signal, length, numTS, p, field);
}

const unsigned RLC_BLOCK = 128;

// Engine_Ext_LumpedRLC::DoPreVoltageUpdates for every entry (in any order:
// an entry touches only its own state). Slot of logical Vd[1]: (1-vrot)%3.
__global__ void __launch_bounds__(RLC_BLOCK)
k_rlc_pre(unsigned count, const float* __restrict__ ilv, const float* __restrict__ i2v,
		  const float* __restrict__ vd1, float* __restrict__ il)
{
	const unsigned e = blockIdx.x * RLC_BLOCK + threadIdx.x;
	if (e >= count)
		return;
	// v_Il[pIdx] += (v_RLC_i2v[pIdx])*(v_RLC_ilv[pIdx])*v_Vdn[1][pIdx];
	il[e] += (i2v[e]) * (ilv[e]) * vd1[e];
}

// Engine_Ext_LumpedRLC::Apply2VoltagesImpl, one thread per field value. The
// CPU reads every V first, then updates every entry, then writes every V,
// so all entries on one value start from the same V and the last one in
// list order (the last of the group) writes it.
__global__ void __launch_bounds__(RLC_BLOCK)
k_rlc_apply(unsigned targets, const unsigned long long* __restrict__ target, const unsigned* __restrict__ first,
			const float* __restrict__ vv2, const float* __restrict__ vj1, const float* __restrict__ vj2,
			const float* __restrict__ vvd, const float* __restrict__ ib0, const float* __restrict__ b1,
			const float* __restrict__ b2, const float* __restrict__ il, float* __restrict__ vd0,
			const float* __restrict__ vd2, float* __restrict__ j0, const float* __restrict__ j1,
			const float* __restrict__ j2, float* __restrict__ volt)
{
	const unsigned t = blockIdx.x * RLC_BLOCK + threadIdx.x;
	if (t >= targets)
		return;

	const unsigned long long idx = target[t];
	const float v = volt[idx];
	float out = v;
	const unsigned end = first[t + 1];
	for (unsigned e = first[t]; e < end; ++e)
	{
		float d = v;
		d = (vvd[e]) * (d - il[e]
						+
						(vv2[e]) * vd2[e]
						+
						(vj1[e]) * j1[e]
						+
						(vj2[e]) * j2[e]);
		j0[e] = (ib0[e]) * (d - vd2[e])
				-
				((b1[e]) * (ib0[e])) * j1[e]
				-
				((b2[e]) * (ib0[e])) * j2[e];
		vd0[e] = d;
		out = d;
	}
	volt[idx] = out;
}

const unsigned MUR_BX = 32;
const unsigned MUR_BY = 4;

// Where one Mur face lives in the field arrays: value (a,b) of component c
// on the face line is c*comp + line0 + a*sP + b*sPP, on the neighbour line
// that plus dshift.
struct mur_geom
{
	unsigned n0, n1;		// num0 along nyP, num1 along nyPP
	unsigned count;			// n0*n1 values
	size_t comp;			// floats per component
	size_t line0;			// (a,b) = (0,0) on the face line, within a component
	long long dshift;		// neighbour line minus face line
	size_t sP, sPP;			// strides along nyP and nyPP
	size_t cP, cPP;			// component offsets of nyP and nyPP
};

// Engine_Ext_Mur_ABC::DoPreVoltageUpdatesImpl, one thread per face value (a,b):
//   m_volt_nyP(i,j) = GetVolt(nyP, pos_shift) - m_Mur_Coeff_nyP(i,j) * GetVolt(nyP, pos);
// and the same for nyPP.
__global__ void __launch_bounds__(MUR_BX * MUR_BY)
k_mur_pre(mur_geom m, const float* __restrict__ cP, const float* __restrict__ cPP,
		  float* __restrict__ sP, float* __restrict__ sPP, const float* __restrict__ volt)
{
	const unsigned b = blockIdx.x * MUR_BX + threadIdx.x;
	const unsigned a = blockIdx.y * MUR_BY + threadIdx.y;
	if (b >= m.n1 || a >= m.n0)
		return;
	const unsigned t = a * m.n1 + b;
	const size_t p = m.line0 + a * m.sP + b * m.sPP;
	const size_t q = (size_t)((long long)p + m.dshift);
	sP[t] = volt[m.cP + q] - cP[t] * volt[m.cP + p];
	sPP[t] = volt[m.cPP + q] - cPP[t] * volt[m.cPP + p];
}

// DoPostVoltageUpdatesImpl: m_volt_nyP(i,j) += m_Mur_Coeff_nyP(i,j) * GetVolt(nyP, pos_shift);
__global__ void __launch_bounds__(MUR_BX * MUR_BY)
k_mur_post(mur_geom m, const float* __restrict__ cP, const float* __restrict__ cPP,
		   float* __restrict__ sP, float* __restrict__ sPP, const float* __restrict__ volt)
{
	const unsigned b = blockIdx.x * MUR_BX + threadIdx.x;
	const unsigned a = blockIdx.y * MUR_BY + threadIdx.y;
	if (b >= m.n1 || a >= m.n0)
		return;
	const unsigned t = a * m.n1 + b;
	const size_t q = (size_t)((long long)(m.line0 + a * m.sP + b * m.sPP) + m.dshift);
	sP[t] += cP[t] * volt[m.cP + q];
	sPP[t] += cPP[t] * volt[m.cPP + q];
}

// Apply2VoltagesImpl: SetVolt(nyP, pos, m_volt_nyP(i,j)), then nyPP.
__global__ void __launch_bounds__(MUR_BX * MUR_BY)
k_mur_apply(mur_geom m, const float* __restrict__ sP, const float* __restrict__ sPP, float* __restrict__ volt)
{
	const unsigned b = blockIdx.x * MUR_BX + threadIdx.x;
	const unsigned a = blockIdx.y * MUR_BY + threadIdx.y;
	if (b >= m.n1 || a >= m.n0)
		return;
	const unsigned t = a * m.n1 + b;
	const size_t p = m.line0 + a * m.sP + b * m.sPP;
	volt[m.cP + p] = sP[t];
	volt[m.cPP + p] = sPP[t];
}

// Local Absorbing BC sheet (Engine_Ext_Absorbing_BC): same Mur stencil on a
// sub-plane [start] with row_stride = num[1] (so the (num0-1)x(num1-1) dual
// magnetic sheet indexes K1/K2/SI identically to the CPU's ArrayIJ(i,j)).
__global__ void __launch_bounds__(MUR_BX * MUR_BY)
k_abc_pre(mur_geom m, unsigned row_stride, const float* __restrict__ k1P, const float* __restrict__ k1PP,
		  float* __restrict__ sP, float* __restrict__ sPP, const float* __restrict__ field)
{
	const unsigned b = blockIdx.x * MUR_BX + threadIdx.x;
	const unsigned a = blockIdx.y * MUR_BY + threadIdx.y;
	if (b >= m.n1 || a >= m.n0)
		return;
	const unsigned t = a * row_stride + b;
	const size_t p = m.line0 + a * m.sP + b * m.sPP;
	const size_t q = (size_t)((long long)p + m.dshift);
	sP[t] = field[m.cP + q] - k1P[t] * field[m.cP + p];
	sPP[t] = field[m.cPP + q] - k1PP[t] * field[m.cPP + p];
}

__global__ void __launch_bounds__(MUR_BX * MUR_BY)
k_abc_post(mur_geom m, unsigned row_stride, const float* __restrict__ k1P, const float* __restrict__ k1PP,
		   float* __restrict__ sP, float* __restrict__ sPP, const float* __restrict__ field)
{
	const unsigned b = blockIdx.x * MUR_BX + threadIdx.x;
	const unsigned a = blockIdx.y * MUR_BY + threadIdx.y;
	if (b >= m.n1 || a >= m.n0)
		return;
	const unsigned t = a * row_stride + b;
	const size_t q = (size_t)((long long)(m.line0 + a * m.sP + b * m.sPP) + m.dshift);
	sP[t] += k1P[t] * field[m.cP + q];
	sPP[t] += k1PP[t] * field[m.cPP + q];
}

// Super-absorption current apply (engine_ext_absorbing_bc.cpp:354-355):
//   SetCurr(c, pos, (m_I(i,j)*m_K2(i,j) + GetCurr(c, pos)) / (m_K2(i,j) + 1.0));
// 1.0 is double, so the division is performed in IEEE double then cast to float.
__global__ void __launch_bounds__(MUR_BX * MUR_BY)
k_abc_sa_apply(mur_geom m, unsigned row_stride, const float* __restrict__ k2P, const float* __restrict__ k2PP,
			   const float* __restrict__ sP, const float* __restrict__ sPP, float* __restrict__ curr)
{
	const unsigned b = blockIdx.x * MUR_BX + threadIdx.x;
	const unsigned a = blockIdx.y * MUR_BY + threadIdx.y;
	if (b >= m.n1 || a >= m.n0)
		return;
	const unsigned t = a * row_stride + b;
	const size_t p = m.line0 + a * m.sP + b * m.sPP;
	const float nP = sP[t] * k2P[t] + curr[m.cP + p];
	const float nPP = sPP[t] * k2PP[t] + curr[m.cPP + p];
	curr[m.cP + p] = (float)((double)nP / ((double)k2P[t] + 1.0));
	curr[m.cPP + p] = (float)((double)nPP / ((double)k2PP[t] + 1.0));
}

const unsigned DISP_BLOCK = 128;

// Engine_Ext_LorentzMaterial::DoPreVoltageUpdatesImpl, one thread per field
// value; its elements (one per dispersion order that lists the value) each
// update their own state from the same V:
//   with the pole term:    volt_Lor_ADE += v_Lor_ADE*volt_ADE;
//                          volt_ADE *= v_int_ADE;
//                          volt_ADE += v_ext_ADE * (V - volt_Lor_ADE);
//   without it:            volt_ADE *= v_int_ADE;
//                          volt_ADE += v_ext_ADE * V;
template <bool LOR>
__global__ void __launch_bounds__(DISP_BLOCK)
k_disp_pre(unsigned targets, const unsigned long long* __restrict__ target, const unsigned* __restrict__ first,
		   const float* __restrict__ v_int, const float* __restrict__ v_ext, const float* __restrict__ v_lor,
		   const unsigned char* __restrict__ lor, float* __restrict__ a, float* __restrict__ l,
		   const float* __restrict__ volt)
{
	const unsigned t = blockIdx.x * DISP_BLOCK + threadIdx.x;
	if (t >= targets)
		return;
	const float v = volt[target[t]];
	const unsigned end = first[t + 1];
	for (unsigned e = first[t]; e < end; ++e)
	{
		if (LOR && lor[e])
		{
			float le = l[e];
			le += v_lor[e] * a[e];
			l[e] = le;
			float ae = a[e];
			ae *= v_int[e];
			ae += v_ext[e] * (v - le);
			a[e] = ae;
		}
		else
		{
			float ae = a[e];
			ae *= v_int[e];
			ae += v_ext[e] * v;
			a[e] = ae;
		}
	}
}

// Engine_Ext_Dispersive::Apply2VoltagesImpl, one thread per field value:
// SetVolt(GetVolt() - volt_ADE[o]) for each order o that lists it, in
// order (the group keeps the list order).
__global__ void __launch_bounds__(DISP_BLOCK)
k_disp_apply(unsigned targets, const unsigned long long* __restrict__ target, const unsigned* __restrict__ first,
			 const float* __restrict__ a, float* __restrict__ volt)
{
	const unsigned t = blockIdx.x * DISP_BLOCK + threadIdx.x;
	if (t >= targets)
		return;
	const unsigned long long idx = target[t];
	float v = volt[idx];
	const unsigned end = first[t + 1];
	for (unsigned e = first[t]; e < end; ++e)
		v = v - a[e];
	volt[idx] = v;
}

const unsigned DEBYE_BLOCK = 128;

// Engine_Ext_DebyeMaterial::DoPreVoltageUpdatesImpl, one thread per unique edge:
//   pre = 0;
//   for o in [0, poles):
//     W = relax[o]*pole[o] + drive[o]*volt;
//     pre += W - pole[o];
//     pole[o] = W;
//   pre_buf[e] = pre;
__global__ void __launch_bounds__(DEBYE_BLOCK)
k_debye_pre(unsigned count, unsigned poles, const unsigned long long* __restrict__ target,
			const float* __restrict__ relax, const float* __restrict__ drive,
			float* __restrict__ pole, float* __restrict__ pre_buf, const float* __restrict__ volt)
{
	const unsigned e = blockIdx.x * DEBYE_BLOCK + threadIdx.x;
	if (e >= count)
		return;
	const float v = volt[target[e]];
	float pre = 0.0f;
	for (unsigned o = 0; o < poles; ++o)
	{
		const size_t idx = (size_t)o * count + e;
		const float p_old = pole[idx];
		const float w = relax[idx] * p_old + drive[idx] * v;
		pre += w - p_old;
		pole[idx] = w;
	}
	pre_buf[e] = pre;
}

// Engine_Ext_DebyeMaterial::DoPostVoltageUpdatesImpl:
//   v_raw = volt[target];
//   v = (v_raw - pre) * solve;
//   ade = v_raw - v;
//   for o: pole[o] += drive[o] * v;
__global__ void __launch_bounds__(DEBYE_BLOCK)
k_debye_post(unsigned count, unsigned poles, const unsigned long long* __restrict__ target,
			 const float* __restrict__ solve, const float* __restrict__ drive,
			 float* __restrict__ pole, const float* __restrict__ pre_buf, float* __restrict__ ade,
			 const float* __restrict__ volt)
{
	const unsigned e = blockIdx.x * DEBYE_BLOCK + threadIdx.x;
	if (e >= count)
		return;
	const float v_raw = volt[target[e]];
	const float v = (v_raw - pre_buf[e]) * solve[e];
	ade[e] = v_raw - v;
	for (unsigned o = 0; o < poles; ++o)
	{
		const size_t idx = (size_t)o * count + e;
		pole[idx] += drive[idx] * v;
	}
}

// Engine_Ext_Dispersive::Apply2VoltagesImpl for Debye (order 0):
//   volt[target] = volt[target] - ade[e];
__global__ void __launch_bounds__(DEBYE_BLOCK)
k_debye_apply(unsigned count, const unsigned long long* __restrict__ target,
			  const float* __restrict__ ade, float* __restrict__ volt)
{
	const unsigned e = blockIdx.x * DEBYE_BLOCK + threadIdx.x;
	if (e >= count)
		return;
	const unsigned long long idx = target[e];
	volt[idx] = volt[idx] - ade[e];
}

__global__ void k_noop()
{
}

} // namespace

struct gpu_exc_list
{
	unsigned count;			// entries
	unsigned targets;		// distinct target field values
	unsigned max_run;		// most entries on one target
	int length;				// signal samples
	size_t bytes;			// device memory held
	unsigned long long* d_target;	// [targets]
	unsigned* d_first;		// [targets+1], entry range of each target
	unsigned* d_delay;		// [count], grouped by target
	float* d_amp;			// [count], grouped by target
	float* d_signal;		// [max(length,1)]
};

void gpu_exc_destroy(gpu_exc_list* l)
{
	if (!l)
		return;
	gpu_free(l->d_target);
	gpu_free(l->d_first);
	gpu_free(l->d_delay);
	gpu_free(l->d_amp);
	gpu_free(l->d_signal);
	delete l;
}

gpu_exc_list* gpu_exc_create(unsigned count, const unsigned long long* target, const unsigned* delay,
							 const float* amp, const float* signal, unsigned length, gpu_stream_t stream)
{
	if ((count > 0 && (!target || !delay || !amp)) || (length > 0 && !signal)
		|| length > (unsigned)std::numeric_limits<int>::max())
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	gpu_exc_list* l = new (std::nothrow) gpu_exc_list();
	if (!l)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	l->count = count;
	l->length = (int)length;

	// Group the entries by target with a stable sort, so the entries of one
	// target keep their original order.
	std::vector<unsigned> order(count);
	for (unsigned n = 0; n < count; ++n)
		order[n] = n;
	std::stable_sort(order.begin(), order.end(),
					 [target](unsigned a, unsigned b) { return target[a] < target[b]; });
	std::vector<unsigned long long> h_target;
	std::vector<unsigned> h_first, h_delay(count);
	std::vector<float> h_amp(count);
	for (unsigned n = 0; n < count; ++n)
	{
		unsigned src = order[n];
		if (n == 0 || target[src] != h_target.back())
		{
			h_target.push_back(target[src]);
			h_first.push_back(n);
		}
		h_delay[n] = delay[src];
		h_amp[n] = amp[src];
	}
	h_first.push_back(count);
	l->targets = (unsigned)h_target.size();
	l->max_run = 0;
	for (unsigned t = 0; t < l->targets; ++t)
		l->max_run = std::max(l->max_run, h_first[t + 1] - h_first[t]);

	// signal[0] is read even for an empty signal (as on the CPU); keep one
	// zero sample so that read stays inside the allocation.
	std::vector<float> h_signal(signal, signal + length);
	if (h_signal.empty())
		h_signal.push_back(0.0f);

	if (count == 0)
		return l;

	size_t b_target = h_target.size() * sizeof(unsigned long long);
	size_t b_first = h_first.size() * sizeof(unsigned);
	size_t b_delay = count * sizeof(unsigned);
	size_t b_amp = count * sizeof(float);
	size_t b_signal = h_signal.size() * sizeof(float);
	bool ok = gpu_malloc((void**)&l->d_target, b_target) && gpu_malloc((void**)&l->d_first, b_first)
			  && gpu_malloc((void**)&l->d_delay, b_delay) && gpu_malloc((void**)&l->d_amp, b_amp)
			  && gpu_malloc((void**)&l->d_signal, b_signal);
	// Pageable sources: the copies complete before gpu_stream_sync returns,
	// and the host vectors live until then.
	ok = ok && gpu_memcpy_h2d(l->d_target, h_target.data(), b_target, stream)
		 && gpu_memcpy_h2d(l->d_first, h_first.data(), b_first, stream)
		 && gpu_memcpy_h2d(l->d_delay, h_delay.data(), b_delay, stream)
		 && gpu_memcpy_h2d(l->d_amp, h_amp.data(), b_amp, stream)
		 && gpu_memcpy_h2d(l->d_signal, h_signal.data(), b_signal, stream)
		 && gpu_stream_sync(stream);
	if (!ok)
	{
		gpu_exc_destroy(l);
		return NULL;
	}
	l->bytes = b_target + b_first + b_delay + b_amp + b_signal;
	return l;
}

unsigned gpu_exc_count(const gpu_exc_list* l)
{
	return l ? l->count : 0;
}

unsigned gpu_exc_targets(const gpu_exc_list* l)
{
	return l ? l->targets : 0;
}

unsigned gpu_exc_max_run(const gpu_exc_list* l)
{
	return l ? l->max_run : 0;
}

size_t gpu_exc_device_bytes(const gpu_exc_list* l)
{
	return l ? l->bytes : 0;
}

bool gpu_exc_apply(const gpu_exc_list* l, float* field, int numTS, int p, gpu_stream_t stream)
{
	if (!l || p <= 0 || (l->targets > 0 && !field))
		return GPU_CHECK(gpuErrorInvalidValue);
	if (l->targets == 0)
		return true;
	unsigned blocks = (l->targets + EXC_BLOCK - 1) / EXC_BLOCK;
	// For non-periodic signals p = numTS + 1 > numTS, so 0 <= exc_pos <= numTS < p
	// and exc_pos % p is a no-op as long as numTS >= 0 and delay >= 0.
	if (numTS >= 0 && numTS < p)
		k_exc_apply<false><<<blocks, EXC_BLOCK, 0, to_stream(stream)>>>(
			l->targets, l->d_target, l->d_first, l->d_delay, l->d_amp, l->d_signal, l->length, numTS, p, field);
	else
		k_exc_apply<true><<<blocks, EXC_BLOCK, 0, to_stream(stream)>>>(
			l->targets, l->d_target, l->d_first, l->d_delay, l->d_amp, l->d_signal, l->length, numTS, p, field);
	return GPU_CHECK_LAUNCH();
}

bool gpu_exc_apply_devts(const gpu_exc_list* l, float* field, const unsigned int* d_ts, unsigned int ts_offset,
						 int period, gpu_stream_t stream)
{
	if (!l || !d_ts || period < 0 || (l->targets > 0 && !field))
		return GPU_CHECK(gpuErrorInvalidValue);
	if (l->targets == 0)
		return true;
	unsigned blocks = (l->targets + EXC_BLOCK - 1) / EXC_BLOCK;
	if (period > 0)
		k_exc_apply_devts<true><<<blocks, EXC_BLOCK, 0, to_stream(stream)>>>(
			l->targets, l->d_target, l->d_first, l->d_delay, l->d_amp, l->d_signal, l->length, d_ts, ts_offset,
			period, field);
	else
		k_exc_apply_devts<false><<<blocks, EXC_BLOCK, 0, to_stream(stream)>>>(
			l->targets, l->d_target, l->d_first, l->d_delay, l->d_amp, l->d_signal, l->length, d_ts, ts_offset, 0,
			field);
	return GPU_CHECK_LAUNCH();
}

struct gpu_tfsf_list
{
	unsigned count;
	unsigned targets;
	unsigned max_run;
	unsigned length;
	size_t bytes;
	unsigned long long* d_target;
	unsigned* d_first;
	unsigned* d_delay;
	float* d_delta;
	float* d_amp;
	float* d_signal;
};

size_t gpu_tfsf_bytes_needed(unsigned count, unsigned targets, unsigned length)
{
	if (count == 0)
		return 0;
	const size_t sig_len = length > 0 ? length : 1;
	return (size_t)targets * sizeof(unsigned long long) + ((size_t)targets + 1) * sizeof(unsigned)
		   + (size_t)count * sizeof(unsigned) + (size_t)2 * count * sizeof(float) + sig_len * sizeof(float);
}

void gpu_tfsf_destroy(gpu_tfsf_list* l)
{
	if (!l)
		return;
	gpu_free(l->d_target);
	gpu_free(l->d_first);
	gpu_free(l->d_delay);
	gpu_free(l->d_delta);
	gpu_free(l->d_amp);
	gpu_free(l->d_signal);
	delete l;
}

gpu_tfsf_list* gpu_tfsf_create(unsigned count, const unsigned long long* target, const unsigned* delay,
							   const float* delay_delta, const float* amp, const float* signal, unsigned length,
							   gpu_stream_t stream)
{
	gpu_tfsf_list* l = new (std::nothrow) gpu_tfsf_list();
	if (!l)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	l->count = count;
	l->length = length;
	if (count == 0)
		return l;
	if (!target || !delay || !delay_delta || !amp || !signal || length == 0)
	{
		delete l;
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}

	std::vector<unsigned> order(count);
	for (unsigned n = 0; n < count; ++n)
		order[n] = n;
	std::stable_sort(order.begin(), order.end(),
					 [target](unsigned a, unsigned b) { return target[a] < target[b]; });

	std::vector<unsigned long long> h_target;
	std::vector<unsigned> h_first;
	std::vector<unsigned> h_delay(count);
	std::vector<float> h_delta(count);
	std::vector<float> h_amp(count);
	for (unsigned n = 0; n < count; ++n)
	{
		const unsigned src = order[n];
		if (n == 0 || target[src] != h_target.back())
		{
			h_target.push_back(target[src]);
			h_first.push_back(n);
		}
		h_delay[n] = delay[src];
		h_delta[n] = delay_delta[src];
		h_amp[n] = amp[src];
	}
	h_first.push_back(count);
	l->targets = (unsigned)h_target.size();
	l->max_run = 0;
	for (unsigned t = 0; t < l->targets; ++t)
		l->max_run = std::max(l->max_run, h_first[t + 1] - h_first[t]);

	const size_t b_target = h_target.size() * sizeof(unsigned long long);
	const size_t b_first = h_first.size() * sizeof(unsigned);
	const size_t b_delay = (size_t)count * sizeof(unsigned);
	const size_t b_delta = (size_t)count * sizeof(float);
	const size_t b_amp = (size_t)count * sizeof(float);
	const size_t b_signal = (size_t)length * sizeof(float);
	bool ok = gpu_malloc((void**)&l->d_target, b_target) && gpu_malloc((void**)&l->d_first, b_first)
			  && gpu_malloc((void**)&l->d_delay, b_delay) && gpu_malloc((void**)&l->d_delta, b_delta)
			  && gpu_malloc((void**)&l->d_amp, b_amp) && gpu_malloc((void**)&l->d_signal, b_signal);
	ok = ok && gpu_memcpy_h2d(l->d_target, h_target.data(), b_target, stream)
		 && gpu_memcpy_h2d(l->d_first, h_first.data(), b_first, stream)
		 && gpu_memcpy_h2d(l->d_delay, h_delay.data(), b_delay, stream)
		 && gpu_memcpy_h2d(l->d_delta, h_delta.data(), b_delta, stream)
		 && gpu_memcpy_h2d(l->d_amp, h_amp.data(), b_amp, stream)
		 && gpu_memcpy_h2d(l->d_signal, signal, b_signal, stream)
		 && gpu_stream_sync(stream);
	if (!ok)
	{
		gpu_tfsf_destroy(l);
		return NULL;
	}
	l->bytes = b_target + b_first + b_delay + b_delta + b_amp + b_signal;
	return l;
}

unsigned gpu_tfsf_count(const gpu_tfsf_list* l)
{
	return l ? l->count : 0;
}

unsigned gpu_tfsf_targets(const gpu_tfsf_list* l)
{
	return l ? l->targets : 0;
}

unsigned gpu_tfsf_max_run(const gpu_tfsf_list* l)
{
	return l ? l->max_run : 0;
}

size_t gpu_tfsf_device_bytes(const gpu_tfsf_list* l)
{
	return l ? l->bytes : 0;
}

bool gpu_tfsf_apply(const gpu_tfsf_list* l, float* field, unsigned numTS, int p, gpu_stream_t stream)
{
	if (!l || p < 0 || (l->targets > 0 && !field))
		return GPU_CHECK(gpuErrorInvalidValue);
	if (l->targets == 0)
		return true;
	const unsigned blocks = (l->targets + EXC_BLOCK - 1) / EXC_BLOCK;
	if (p > 0)
		k_tfsf_apply<true><<<blocks, EXC_BLOCK, 0, to_stream(stream)>>>(
			l->targets, l->d_target, l->d_first, l->d_delay, l->d_delta, l->d_amp, l->d_signal, l->length, numTS,
			(unsigned)p, field);
	else
		k_tfsf_apply<false><<<blocks, EXC_BLOCK, 0, to_stream(stream)>>>(
			l->targets, l->d_target, l->d_first, l->d_delay, l->d_delta, l->d_amp, l->d_signal, l->length, numTS,
			0u, field);
	return GPU_CHECK_LAUNCH();
}

bool gpu_tfsf_apply_devts(const gpu_tfsf_list* l, float* field, const unsigned int* d_ts, unsigned int ts_offset,
						  int p, gpu_stream_t stream)
{
	if (!l || !d_ts || p < 0 || (l->targets > 0 && !field))
		return GPU_CHECK(gpuErrorInvalidValue);
	if (l->targets == 0)
		return true;
	const unsigned blocks = (l->targets + EXC_BLOCK - 1) / EXC_BLOCK;
	if (p > 0)
		k_tfsf_apply_devts<true><<<blocks, EXC_BLOCK, 0, to_stream(stream)>>>(
			l->targets, l->d_target, l->d_first, l->d_delay, l->d_delta, l->d_amp, l->d_signal, l->length, d_ts,
			ts_offset, (unsigned)p, field);
	else
		k_tfsf_apply_devts<false><<<blocks, EXC_BLOCK, 0, to_stream(stream)>>>(
			l->targets, l->d_target, l->d_first, l->d_delay, l->d_delta, l->d_amp, l->d_signal, l->length, d_ts,
			ts_offset, 0u, field);
	return GPU_CHECK_LAUNCH();
}

struct gpu_rlc
{
	unsigned count;			// entries
	unsigned targets;		// distinct field values
	unsigned max_run;		// most entries on one value
	size_t bytes;			// device memory held
	std::vector<unsigned> order;	// grouped position -> entry index
	unsigned long long* d_target;	// [targets]
	unsigned* d_first;		// [targets+1], entry range of each target
	float* d_coeff;			// [GPU_RLC_NCOEFF][count], grouped by target
	float* d_state;			// il[count], vd[3][count], j[3][count], grouped by target
};

void gpu_rlc_destroy(gpu_rlc* r)
{
	if (!r)
		return;
	gpu_free(r->d_target);
	gpu_free(r->d_first);
	gpu_free(r->d_coeff);
	gpu_free(r->d_state);
	delete r;
}

size_t gpu_rlc_bytes_needed(unsigned count, unsigned targets)
{
	if (count == 0)
		return 0;
	return (size_t)targets * sizeof(unsigned long long) + ((size_t)targets + 1) * sizeof(unsigned)
		   + (size_t)GPU_RLC_NCOEFF * count * sizeof(float) + (size_t)7 * count * sizeof(float);
}

gpu_rlc* gpu_rlc_create(unsigned count, const unsigned long long* target, const float* const coeff[GPU_RLC_NCOEFF],
						gpu_stream_t stream)
{
	gpu_rlc* r = new (std::nothrow) gpu_rlc();
	if (!r)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	r->count = count;
	if (count == 0)
		return r;
	if (!coeff || !target)
	{
		delete r;
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	for (int c = 0; c < GPU_RLC_NCOEFF; ++c)
		if (!coeff[c])
		{
			delete r;
			GPU_CHECK(gpuErrorInvalidValue);
			return NULL;
		}

	// Group the entries by target with a stable sort: the entries of one
	// target keep their list order, so the last of a group is the CPU's
	// last writer.
	r->order.resize(count);
	for (unsigned n = 0; n < count; ++n)
		r->order[n] = n;
	std::stable_sort(r->order.begin(), r->order.end(),
					 [target](unsigned a, unsigned b) { return target[a] < target[b]; });
	std::vector<unsigned long long> h_target;
	std::vector<unsigned> h_first;
	std::vector<float> h_coeff((size_t)GPU_RLC_NCOEFF * count);
	for (unsigned n = 0; n < count; ++n)
	{
		unsigned src = r->order[n];
		if (n == 0 || target[src] != h_target.back())
		{
			h_target.push_back(target[src]);
			h_first.push_back(n);
		}
		for (int c = 0; c < GPU_RLC_NCOEFF; ++c)
			h_coeff[(size_t)c * count + n] = coeff[c][src];
	}
	h_first.push_back(count);
	r->targets = (unsigned)h_target.size();
	r->max_run = 0;
	for (unsigned t = 0; t < r->targets; ++t)
		r->max_run = std::max(r->max_run, h_first[t + 1] - h_first[t]);

	size_t b_target = h_target.size() * sizeof(unsigned long long);
	size_t b_first = h_first.size() * sizeof(unsigned);
	size_t b_coeff = h_coeff.size() * sizeof(float);
	size_t b_state = (size_t)7 * count * sizeof(float);
	bool ok = gpu_malloc((void**)&r->d_target, b_target) && gpu_malloc((void**)&r->d_first, b_first)
			  && gpu_malloc((void**)&r->d_coeff, b_coeff) && gpu_malloc((void**)&r->d_state, b_state);
	ok = ok && gpu_memcpy_h2d(r->d_target, h_target.data(), b_target, stream)
		 && gpu_memcpy_h2d(r->d_first, h_first.data(), b_first, stream)
		 && gpu_memcpy_h2d(r->d_coeff, h_coeff.data(), b_coeff, stream)
		 && gpu_memset(r->d_state, 0, b_state, stream)	// the CPU starts from +0
		 && gpu_stream_sync(stream);
	if (!ok)
	{
		gpu_rlc_destroy(r);
		return NULL;
	}
	r->bytes = b_target + b_first + b_coeff + b_state;
	return r;
}

unsigned gpu_rlc_count(const gpu_rlc* r)
{
	return r ? r->count : 0;
}

unsigned gpu_rlc_targets(const gpu_rlc* r)
{
	return r ? r->targets : 0;
}

unsigned gpu_rlc_max_run(const gpu_rlc* r)
{
	return r ? r->max_run : 0;
}

size_t gpu_rlc_device_bytes(const gpu_rlc* r)
{
	return r ? r->bytes : 0;
}

bool gpu_rlc_pre(const gpu_rlc* r, unsigned vrot, gpu_stream_t stream)
{
	if (!r)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (r->count == 0)
		return true;
	const size_t n = r->count;
	const unsigned s1 = (1 + 3 - vrot % 3) % 3;
	unsigned blocks = (r->count + RLC_BLOCK - 1) / RLC_BLOCK;
	k_rlc_pre<<<blocks, RLC_BLOCK, 0, to_stream(stream)>>>(r->count, r->d_coeff + GPU_RLC_ILV * n,
														   r->d_coeff + GPU_RLC_I2V * n,
														   r->d_state + n + s1 * n, r->d_state);
	return GPU_CHECK_LAUNCH();
}

bool gpu_rlc_apply(const gpu_rlc* r, float* volt, unsigned vrot, unsigned jrot, gpu_stream_t stream)
{
	if (!r || (r->targets > 0 && !volt))
		return GPU_CHECK(gpuErrorInvalidValue);
	if (r->targets == 0)
		return true;
	const size_t n = r->count;
	const unsigned v = vrot % 3, jr = jrot % 3;
	const unsigned s0 = (3 - v) % 3, s2 = (2 + 3 - v) % 3;
	const unsigned t0 = (3 - jr) % 3, t1 = (1 + 3 - jr) % 3, t2 = (2 + 3 - jr) % 3;
	const float* vd = r->d_state + n;
	float* vd_mut = r->d_state + n;
	const float* j = r->d_state + 4 * n;
	float* j_mut = r->d_state + 4 * n;
	unsigned blocks = (r->targets + RLC_BLOCK - 1) / RLC_BLOCK;
	k_rlc_apply<<<blocks, RLC_BLOCK, 0, to_stream(stream)>>>(
		r->targets, r->d_target, r->d_first,
		r->d_coeff + GPU_RLC_VV2 * n, r->d_coeff + GPU_RLC_VJ1 * n, r->d_coeff + GPU_RLC_VJ2 * n,
		r->d_coeff + GPU_RLC_VVD * n, r->d_coeff + GPU_RLC_IB0 * n, r->d_coeff + GPU_RLC_B1 * n,
		r->d_coeff + GPU_RLC_B2 * n, r->d_state,
		vd_mut + s0 * n, vd + s2 * n, j_mut + t0 * n, j + t1 * n, j + t2 * n, volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_rlc_download_state(const gpu_rlc* r, float* il, float* vd, float* j, gpu_stream_t stream)
{
	if (!r)
		return GPU_CHECK(gpuErrorInvalidValue);
	const size_t n = r->count;
	if (n == 0)
		return true;
	std::vector<float> h(7 * n);
	if (!gpu_memcpy_d2h(h.data(), r->d_state, h.size() * sizeof(float), stream) || !gpu_stream_sync(stream))
		return false;
	for (size_t g = 0; g < n; ++g)
	{
		const size_t e = r->order[g];
		il[e] = h[g];
		for (size_t s = 0; s < 3; ++s)
		{
			vd[s * n + e] = h[n + s * n + g];
			j[s * n + e] = h[4 * n + s * n + g];
		}
	}
	return true;
}

struct gpu_mur
{
	mur_geom geom;
	size_t bytes;		// device memory held
	float* d_buf;		// cP[count], cPP[count], sP[count], sPP[count]
};

size_t gpu_mur_bytes_needed(unsigned num0, unsigned num1)
{
	return (size_t)4 * num0 * num1 * sizeof(float);
}

void gpu_mur_destroy(gpu_mur* m)
{
	if (!m)
		return;
	gpu_free(m->d_buf);
	delete m;
}

gpu_mur* gpu_mur_create(const gpu_core_grid& g, const gpu_mur_face& f, gpu_stream_t stream)
{
	const unsigned lines[3] = {g.nx, g.ny, g.nz};
	if (f.ny > 2 || !f.coeff_nyP || !f.coeff_nyPP)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	const unsigned nP = (f.ny + 1) % 3, nPP = (f.ny + 2) % 3;
	if (f.line >= lines[f.ny] || f.shift >= lines[f.ny]
		|| f.start[0] > lines[nP] || f.num[0] > lines[nP] - f.start[0]
		|| f.start[1] > lines[nPP] || f.num[1] > lines[nPP] - f.start[1]
		|| (size_t)f.num[0] * f.num[1] == 0 || (size_t)f.num[0] * f.num[1] > 0xFFFFFFFFu)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	gpu_mur* m = new (std::nothrow) gpu_mur();
	if (!m)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	// strides of x, y, z within one component of the [3][nx][ny][nzp] layout
	const size_t stride[3] = {(size_t)g.ny * g.nzp, g.nzp, 1};
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	mur_geom& geo = m->geom;
	geo.n0 = f.num[0];
	geo.n1 = f.num[1];
	geo.count = f.num[0] * f.num[1];
	geo.comp = comp;
	geo.line0 = f.line * stride[f.ny] + f.start[0] * stride[nP] + f.start[1] * stride[nPP];
	geo.dshift = ((long long)f.shift - (long long)f.line) * (long long)stride[f.ny];
	geo.sP = stride[nP];
	geo.sPP = stride[nPP];
	geo.cP = nP * comp;
	geo.cPP = nPP * comp;

	const size_t count = geo.count;
	const size_t b = gpu_mur_bytes_needed(f.num[0], f.num[1]);
	bool ok = gpu_malloc((void**)&m->d_buf, b);
	// Pageable sources: the copies complete before gpu_stream_sync returns.
	ok = ok && gpu_memcpy_h2d(m->d_buf, f.coeff_nyP, count * sizeof(float), stream)
		 && gpu_memcpy_h2d(m->d_buf + count, f.coeff_nyPP, count * sizeof(float), stream)
		 && gpu_memset(m->d_buf + 2 * count, 0, 2 * count * sizeof(float), stream)
		 && gpu_stream_sync(stream);
	if (!ok)
	{
		gpu_mur_destroy(m);
		return NULL;
	}
	m->bytes = b;
	return m;
}

size_t gpu_mur_device_bytes(const gpu_mur* m)
{
	return m ? m->bytes : 0;
}

bool gpu_mur_pre(const gpu_mur* m, const float* volt, gpu_stream_t stream)
{
	if (!m || !volt)
		return GPU_CHECK(gpuErrorInvalidValue);
	const size_t n = m->geom.count;
	const dim3 block(MUR_BX, MUR_BY, 1);
	const dim3 grid((m->geom.n1 + MUR_BX - 1) / MUR_BX, (m->geom.n0 + MUR_BY - 1) / MUR_BY, 1);
	k_mur_pre<<<grid, block, 0, to_stream(stream)>>>(m->geom, m->d_buf, m->d_buf + n, m->d_buf + 2 * n,
													 m->d_buf + 3 * n, volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_mur_post(const gpu_mur* m, const float* volt, gpu_stream_t stream)
{
	if (!m || !volt)
		return GPU_CHECK(gpuErrorInvalidValue);
	const size_t n = m->geom.count;
	const dim3 block(MUR_BX, MUR_BY, 1);
	const dim3 grid((m->geom.n1 + MUR_BX - 1) / MUR_BX, (m->geom.n0 + MUR_BY - 1) / MUR_BY, 1);
	k_mur_post<<<grid, block, 0, to_stream(stream)>>>(m->geom, m->d_buf, m->d_buf + n, m->d_buf + 2 * n,
													  m->d_buf + 3 * n, volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_mur_apply(const gpu_mur* m, float* volt, gpu_stream_t stream)
{
	if (!m || !volt)
		return GPU_CHECK(gpuErrorInvalidValue);
	const size_t n = m->geom.count;
	const dim3 block(MUR_BX, MUR_BY, 1);
	const dim3 grid((m->geom.n1 + MUR_BX - 1) / MUR_BX, (m->geom.n0 + MUR_BY - 1) / MUR_BY, 1);
	k_mur_apply<<<grid, block, 0, to_stream(stream)>>>(m->geom, m->d_buf + 2 * n, m->d_buf + 3 * n, volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_mur_download_state(const gpu_mur* m, float* s_nyP, float* s_nyPP, gpu_stream_t stream)
{
	if (!m || !s_nyP || !s_nyPP)
		return GPU_CHECK(gpuErrorInvalidValue);
	const size_t n = m->geom.count;
	return gpu_memcpy_d2h(s_nyP, m->d_buf + 2 * n, n * sizeof(float), stream)
		   && gpu_memcpy_d2h(s_nyPP, m->d_buf + 3 * n, n * sizeof(float), stream) && gpu_stream_sync(stream);
}

struct gpu_abc
{
	mur_geom gv;			// voltage sheet (n0 x n1)
	mur_geom gi;			// current sheet ((n0-1) x (n1-1)) when has_curr
	unsigned row_stride;	// n1 (stride in ArrayIJ)
	bool super_abs;
	bool has_curr;			// super_abs && n0 > 1 && n1 > 1
	size_t bytes;
	// [k1P, k1PP, sVP, sVPP] (4*n), plus [k2P, k2PP, sIP, sIPP] (4*n) if has_curr
	float* d_buf;
};

size_t gpu_abc_bytes_needed(unsigned num0, unsigned num1, bool super_abs)
{
	const size_t n = (size_t)num0 * num1;
	const bool has_curr = super_abs && num0 > 1 && num1 > 1;
	return (has_curr ? 8 : 4) * n * sizeof(float);
}

void gpu_abc_destroy(gpu_abc* abc)
{
	if (!abc)
		return;
	gpu_free(abc->d_buf);
	delete abc;
}

gpu_abc* gpu_abc_create(const gpu_core_grid& g, const gpu_abc_sheet& sheet, gpu_stream_t stream)
{
	if (sheet.ny >= 3 || sheet.num[0] == 0 || sheet.num[1] == 0 || !sheet.k1_nyP || !sheet.k1_nyPP)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	if (sheet.super_abs && (!sheet.k2_nyP || !sheet.k2_nyPP))
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	const unsigned ny = sheet.ny;
	const unsigned nyP = (ny + 1) % 3;
	const unsigned nyPP = (ny + 2) % 3;
	const unsigned lines[3] = {g.nx, g.ny, g.nz};
	if (sheet.start[ny] >= lines[ny] || sheet.start[nyP] > lines[nyP] || sheet.num[0] > lines[nyP] - sheet.start[nyP]
		|| sheet.start[nyPP] > lines[nyPP] || sheet.num[1] > lines[nyPP] - sheet.start[nyPP])
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	const unsigned v_line = sheet.start[ny];
	if (sheet.normal_positive ? (v_line + 1 >= lines[ny]) : (v_line < 1))
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	const unsigned v_shift = sheet.normal_positive ? (v_line + 1) : (v_line - 1);
	const unsigned cn0 = sheet.curr_num[0] ? sheet.curr_num[0] : (sheet.num[0] > 0 ? sheet.num[0] - 1 : 0);
	const unsigned cn1 = sheet.curr_num[1] ? sheet.curr_num[1] : (sheet.num[1] > 0 ? sheet.num[1] - 1 : 0);
	if (cn0 > sheet.num[0] || cn1 > sheet.num[1])
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	const bool has_curr = sheet.super_abs && cn0 > 0 && cn1 > 0;
	unsigned i_line = 0, i_shift = 0;
	if (has_curr)
	{
		if (sheet.normal_positive)
		{
			if (v_line + 1 >= lines[ny])
			{
				GPU_CHECK(gpuErrorInvalidValue);
				return NULL;
			}
			i_line = v_line;
			i_shift = v_line + 1;
		}
		else
		{
			if (v_line < 2)
			{
				GPU_CHECK(gpuErrorInvalidValue);
				return NULL;
			}
			i_line = v_line - 1;
			i_shift = v_line - 2;
		}
	}
	const size_t n = (size_t)sheet.num[0] * sheet.num[1];
	if (n > std::numeric_limits<unsigned>::max())
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	gpu_abc* abc = new (std::nothrow) gpu_abc();
	if (!abc)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	const size_t stride[3] = {(size_t)g.ny * g.nzp, (size_t)g.nzp, 1};
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	const size_t base_t = (size_t)sheet.start[nyP] * stride[nyP] + (size_t)sheet.start[nyPP] * stride[nyPP];
	abc->row_stride = sheet.num[1];
	abc->super_abs = sheet.super_abs;
	abc->has_curr = has_curr;
	abc->gv.n0 = sheet.num[0];
	abc->gv.n1 = sheet.num[1];
	abc->gv.count = (unsigned)n;
	abc->gv.comp = comp;
	abc->gv.line0 = base_t + (size_t)v_line * stride[ny];
	abc->gv.dshift = ((long long)v_shift - (long long)v_line) * (long long)stride[ny];
	abc->gv.sP = stride[nyP];
	abc->gv.sPP = stride[nyPP];
	abc->gv.cP = (size_t)nyP * comp;
	abc->gv.cPP = (size_t)nyPP * comp;
	if (has_curr)
	{
		abc->gi = abc->gv;
		abc->gi.n0 = cn0;
		abc->gi.n1 = cn1;
		abc->gi.count = cn0 * cn1;
		abc->gi.line0 = base_t + (size_t)i_line * stride[ny];
		abc->gi.dshift = ((long long)i_shift - (long long)i_line) * (long long)stride[ny];
	}
	abc->bytes = gpu_abc_bytes_needed(sheet.num[0], sheet.num[1], sheet.super_abs);
	bool ok = gpu_malloc((void**)&abc->d_buf, abc->bytes)
			  && gpu_memcpy_h2d(abc->d_buf, sheet.k1_nyP, n * sizeof(float), stream)
			  && gpu_memcpy_h2d(abc->d_buf + n, sheet.k1_nyPP, n * sizeof(float), stream)
			  && gpu_memset(abc->d_buf + 2 * n, 0, 2 * n * sizeof(float), stream);
	if (ok && has_curr)
		ok = gpu_memcpy_h2d(abc->d_buf + 4 * n, sheet.k2_nyP, n * sizeof(float), stream)
			 && gpu_memcpy_h2d(abc->d_buf + 5 * n, sheet.k2_nyPP, n * sizeof(float), stream)
			 && gpu_memset(abc->d_buf + 6 * n, 0, 2 * n * sizeof(float), stream);
	ok = ok && gpu_stream_sync(stream);
	if (!ok)
	{
		gpu_abc_destroy(abc);
		return NULL;
	}
	return abc;
}

size_t gpu_abc_device_bytes(const gpu_abc* abc)
{
	return abc ? abc->bytes : 0;
}

bool gpu_abc_volt_pre(const gpu_abc* abc, const float* volt, gpu_stream_t stream)
{
	if (!abc || !volt)
		return GPU_CHECK(gpuErrorInvalidValue);
	const size_t n = abc->gv.count;
	const dim3 block(MUR_BX, MUR_BY, 1);
	const dim3 grid((abc->gv.n1 + MUR_BX - 1) / MUR_BX, (abc->gv.n0 + MUR_BY - 1) / MUR_BY, 1);
	k_abc_pre<<<grid, block, 0, to_stream(stream)>>>(abc->gv, abc->row_stride, abc->d_buf, abc->d_buf + n,
													 abc->d_buf + 2 * n, abc->d_buf + 3 * n, volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_abc_volt_post(const gpu_abc* abc, const float* volt, gpu_stream_t stream)
{
	if (!abc || !volt)
		return GPU_CHECK(gpuErrorInvalidValue);
	const size_t n = abc->gv.count;
	const dim3 block(MUR_BX, MUR_BY, 1);
	const dim3 grid((abc->gv.n1 + MUR_BX - 1) / MUR_BX, (abc->gv.n0 + MUR_BY - 1) / MUR_BY, 1);
	k_abc_post<<<grid, block, 0, to_stream(stream)>>>(abc->gv, abc->row_stride, abc->d_buf, abc->d_buf + n,
													  abc->d_buf + 2 * n, abc->d_buf + 3 * n, volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_abc_volt_apply(const gpu_abc* abc, float* volt, gpu_stream_t stream)
{
	if (!abc || !volt)
		return GPU_CHECK(gpuErrorInvalidValue);
	const size_t n = abc->gv.count;
	const dim3 block(MUR_BX, MUR_BY, 1);
	const dim3 grid((abc->gv.n1 + MUR_BX - 1) / MUR_BX, (abc->gv.n0 + MUR_BY - 1) / MUR_BY, 1);
	k_mur_apply<<<grid, block, 0, to_stream(stream)>>>(abc->gv, abc->d_buf + 2 * n, abc->d_buf + 3 * n, volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_abc_curr_pre(const gpu_abc* abc, const float* curr, gpu_stream_t stream)
{
	if (!abc || !curr)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (!abc->has_curr)
		return true;
	const size_t n = abc->gv.count;
	const dim3 block(MUR_BX, MUR_BY, 1);
	const dim3 grid((abc->gi.n1 + MUR_BX - 1) / MUR_BX, (abc->gi.n0 + MUR_BY - 1) / MUR_BY, 1);
	k_abc_pre<<<grid, block, 0, to_stream(stream)>>>(abc->gi, abc->row_stride, abc->d_buf, abc->d_buf + n,
													 abc->d_buf + 6 * n, abc->d_buf + 7 * n, curr);
	return GPU_CHECK_LAUNCH();
}

bool gpu_abc_curr_post(const gpu_abc* abc, const float* curr, gpu_stream_t stream)
{
	if (!abc || !curr)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (!abc->has_curr)
		return true;
	const size_t n = abc->gv.count;
	const dim3 block(MUR_BX, MUR_BY, 1);
	const dim3 grid((abc->gi.n1 + MUR_BX - 1) / MUR_BX, (abc->gi.n0 + MUR_BY - 1) / MUR_BY, 1);
	k_abc_post<<<grid, block, 0, to_stream(stream)>>>(abc->gi, abc->row_stride, abc->d_buf, abc->d_buf + n,
													  abc->d_buf + 6 * n, abc->d_buf + 7 * n, curr);
	return GPU_CHECK_LAUNCH();
}

bool gpu_abc_curr_apply(const gpu_abc* abc, float* curr, gpu_stream_t stream)
{
	if (!abc || !curr)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (!abc->has_curr)
		return true;
	const size_t n = abc->gv.count;
	const dim3 block(MUR_BX, MUR_BY, 1);
	const dim3 grid((abc->gi.n1 + MUR_BX - 1) / MUR_BX, (abc->gi.n0 + MUR_BY - 1) / MUR_BY, 1);
	k_abc_sa_apply<<<grid, block, 0, to_stream(stream)>>>(abc->gi, abc->row_stride, abc->d_buf + 4 * n,
														  abc->d_buf + 5 * n, abc->d_buf + 6 * n, abc->d_buf + 7 * n,
														  curr);
	return GPU_CHECK_LAUNCH();
}

bool gpu_abc_download_state(const gpu_abc* abc, float* sV_nyP, float* sV_nyPP,
							float* sI_nyP, float* sI_nyPP, gpu_stream_t stream)
{
	if (!abc || !sV_nyP || !sV_nyPP)
		return GPU_CHECK(gpuErrorInvalidValue);
	const size_t n = abc->gv.count;
	bool ok = gpu_memcpy_d2h(sV_nyP, abc->d_buf + 2 * n, n * sizeof(float), stream)
			  && gpu_memcpy_d2h(sV_nyPP, abc->d_buf + 3 * n, n * sizeof(float), stream);
	if (ok && abc->has_curr && sI_nyP && sI_nyPP)
		ok = gpu_memcpy_d2h(sI_nyP, abc->d_buf + 6 * n, n * sizeof(float), stream)
			 && gpu_memcpy_d2h(sI_nyPP, abc->d_buf + 7 * n, n * sizeof(float), stream);
	return ok && gpu_stream_sync(stream);
}

struct gpu_disp
{
	unsigned count;			// elements
	unsigned targets;		// distinct field values
	unsigned max_run;		// most elements on one value
	unsigned lor_count;		// elements with the pole term
	size_t bytes;			// device memory held
	std::vector<unsigned> order;	// grouped position -> element index
	unsigned long long* d_target;	// [targets]
	unsigned* d_first;		// [targets+1], element range of each target
	float* d_coeff;			// v_int[count], v_ext[count], v_lor[count] (with lor), grouped
	unsigned char* d_lor;	// [count], grouped (NULL: no pole term)
	float* d_state;			// a[count], l[count] (with lor), grouped
};

size_t gpu_disp_bytes_needed(unsigned count, unsigned targets, bool with_lor)
{
	if (count == 0)
		return 0;
	return (size_t)targets * sizeof(unsigned long long) + ((size_t)targets + 1) * sizeof(unsigned)
		   + (size_t)(with_lor ? 3 : 2) * count * sizeof(float) + (with_lor ? (size_t)count : 0)
		   + (size_t)(with_lor ? 2 : 1) * count * sizeof(float);
}

void gpu_disp_destroy(gpu_disp* d)
{
	if (!d)
		return;
	gpu_free(d->d_target);
	gpu_free(d->d_first);
	gpu_free(d->d_coeff);
	gpu_free(d->d_lor);
	gpu_free(d->d_state);
	delete d;
}

gpu_disp* gpu_disp_create(unsigned count, const unsigned long long* target, const float* v_int, const float* v_ext,
						  const float* v_lor, const unsigned char* lor, gpu_stream_t stream)
{
	if ((v_lor == NULL) != (lor == NULL) || (count > 0 && (!target || !v_int || !v_ext)))
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	gpu_disp* d = new (std::nothrow) gpu_disp();
	if (!d)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	d->count = count;
	if (count == 0)
		return d;

	// Group the elements by target with a stable sort: a target's elements
	// keep their list order, the CPU's order of the subtractions.
	d->order.resize(count);
	for (unsigned n = 0; n < count; ++n)
		d->order[n] = n;
	std::stable_sort(d->order.begin(), d->order.end(),
					 [target](unsigned a, unsigned b) { return target[a] < target[b]; });
	const bool with_lor = v_lor != NULL;
	const size_t nc = with_lor ? 3 : 2;
	std::vector<unsigned long long> h_target;
	std::vector<unsigned> h_first;
	std::vector<float> h_coeff(nc * count);
	std::vector<unsigned char> h_lor(with_lor ? count : 0);
	for (unsigned n = 0; n < count; ++n)
	{
		unsigned src = d->order[n];
		if (n == 0 || target[src] != h_target.back())
		{
			h_target.push_back(target[src]);
			h_first.push_back(n);
		}
		h_coeff[n] = v_int[src];
		h_coeff[(size_t)count + n] = v_ext[src];
		if (with_lor)
		{
			h_coeff[2 * (size_t)count + n] = v_lor[src];
			h_lor[n] = lor[src] ? 1 : 0;
			d->lor_count += h_lor[n];
		}
	}
	h_first.push_back(count);
	d->targets = (unsigned)h_target.size();
	d->max_run = 0;
	for (unsigned t = 0; t < d->targets; ++t)
		d->max_run = std::max(d->max_run, h_first[t + 1] - h_first[t]);

	size_t b_target = h_target.size() * sizeof(unsigned long long);
	size_t b_first = h_first.size() * sizeof(unsigned);
	size_t b_coeff = h_coeff.size() * sizeof(float);
	size_t b_lor = h_lor.size();
	size_t b_state = (with_lor ? 2 : 1) * (size_t)count * sizeof(float);
	bool ok = gpu_malloc((void**)&d->d_target, b_target) && gpu_malloc((void**)&d->d_first, b_first)
			  && gpu_malloc((void**)&d->d_coeff, b_coeff) && gpu_malloc((void**)&d->d_state, b_state)
			  && (!with_lor || gpu_malloc((void**)&d->d_lor, b_lor));
	// Pageable sources: the copies complete before gpu_stream_sync returns.
	ok = ok && gpu_memcpy_h2d(d->d_target, h_target.data(), b_target, stream)
		 && gpu_memcpy_h2d(d->d_first, h_first.data(), b_first, stream)
		 && gpu_memcpy_h2d(d->d_coeff, h_coeff.data(), b_coeff, stream)
		 && (!with_lor || gpu_memcpy_h2d(d->d_lor, h_lor.data(), b_lor, stream))
		 && gpu_memset(d->d_state, 0, b_state, stream)	// the CPU starts from +0
		 && gpu_stream_sync(stream);
	if (!ok)
	{
		gpu_disp_destroy(d);
		return NULL;
	}
	d->bytes = b_target + b_first + b_coeff + b_lor + b_state;
	return d;
}

unsigned gpu_disp_count(const gpu_disp* d)
{
	return d ? d->count : 0;
}

unsigned gpu_disp_targets(const gpu_disp* d)
{
	return d ? d->targets : 0;
}

unsigned gpu_disp_max_run(const gpu_disp* d)
{
	return d ? d->max_run : 0;
}

unsigned gpu_disp_lor_count(const gpu_disp* d)
{
	return d ? d->lor_count : 0;
}

size_t gpu_disp_device_bytes(const gpu_disp* d)
{
	return d ? d->bytes : 0;
}

bool gpu_disp_pre(const gpu_disp* d, const float* volt, gpu_stream_t stream)
{
	if (!d || !volt)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (d->targets == 0)
		return true;
	const size_t n = d->count;
	const unsigned blocks = (d->targets + DISP_BLOCK - 1) / DISP_BLOCK;
	if (d->d_lor && d->lor_count > 0)
		k_disp_pre<true><<<blocks, DISP_BLOCK, 0, to_stream(stream)>>>(
			d->targets, d->d_target, d->d_first, d->d_coeff, d->d_coeff + n, d->d_coeff + 2 * n, d->d_lor,
			d->d_state, d->d_state + n, volt);
	else
		k_disp_pre<false><<<blocks, DISP_BLOCK, 0, to_stream(stream)>>>(
			d->targets, d->d_target, d->d_first, d->d_coeff, d->d_coeff + n, NULL, NULL, d->d_state, NULL, volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_disp_apply(const gpu_disp* d, float* volt, gpu_stream_t stream)
{
	if (!d || !volt)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (d->targets == 0)
		return true;
	const unsigned blocks = (d->targets + DISP_BLOCK - 1) / DISP_BLOCK;
	k_disp_apply<<<blocks, DISP_BLOCK, 0, to_stream(stream)>>>(d->targets, d->d_target, d->d_first, d->d_state,
															   volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_disp_download_state(const gpu_disp* d, float* a, float* l, gpu_stream_t stream)
{
	if (!d || !a)
		return GPU_CHECK(gpuErrorInvalidValue);
	const size_t n = d->count;
	if (n == 0)
		return true;
	const bool with_lor = d->d_lor != NULL;
	std::vector<float> h((with_lor ? 2 : 1) * n);
	if (!gpu_memcpy_d2h(h.data(), d->d_state, h.size() * sizeof(float), stream) || !gpu_stream_sync(stream))
		return false;
	for (size_t g = 0; g < n; ++g)
	{
		const size_t e = d->order[g];
		a[e] = h[g];
		if (l)
			l[e] = with_lor ? h[n + g] : 0.0f;
	}
	return true;
}

struct gpu_debye
{
	unsigned count;
	unsigned poles;
	size_t bytes;
	unsigned long long* d_target;	// [count]
	float* d_solve;					// [count]
	float* d_relax;					// [poles * count]
	float* d_drive;					// [poles * count]
	float* d_pole;					// [poles * count]
	float* d_pre;					// [count]
	float* d_ade;					// [count]
};

size_t gpu_debye_bytes_needed(unsigned count, unsigned poles)
{
	if (count == 0 || poles == 0)
		return 0;
	const size_t pc = (size_t)poles * count;
	return (size_t)count * sizeof(unsigned long long) + ((size_t)3 * count + 3 * pc) * sizeof(float);
}

void gpu_debye_destroy(gpu_debye* d)
{
	if (!d)
		return;
	gpu_free(d->d_target);
	gpu_free(d->d_solve);
	gpu_free(d->d_relax);
	gpu_free(d->d_drive);
	gpu_free(d->d_pole);
	gpu_free(d->d_pre);
	gpu_free(d->d_ade);
	delete d;
}

gpu_debye* gpu_debye_create(unsigned count, unsigned poles, const unsigned long long* target, const float* solve,
							const float* relax, const float* drive, gpu_stream_t stream)
{
	if (count > 0 && (poles == 0 || !target || !solve || !relax || !drive))
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	gpu_debye* d = new (std::nothrow) gpu_debye();
	if (!d)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	d->count = count;
	d->poles = poles;
	if (count == 0)
		return d;

	const size_t pc = (size_t)poles * count;
	const size_t b_target = (size_t)count * sizeof(unsigned long long);
	const size_t b_edge = (size_t)count * sizeof(float);
	const size_t b_pole = pc * sizeof(float);
	bool ok = gpu_malloc((void**)&d->d_target, b_target) && gpu_malloc((void**)&d->d_solve, b_edge)
			  && gpu_malloc((void**)&d->d_relax, b_pole) && gpu_malloc((void**)&d->d_drive, b_pole)
			  && gpu_malloc((void**)&d->d_pole, b_pole) && gpu_malloc((void**)&d->d_pre, b_edge)
			  && gpu_malloc((void**)&d->d_ade, b_edge);
	ok = ok && gpu_memcpy_h2d(d->d_target, target, b_target, stream)
		 && gpu_memcpy_h2d(d->d_solve, solve, b_edge, stream)
		 && gpu_memcpy_h2d(d->d_relax, relax, b_pole, stream)
		 && gpu_memcpy_h2d(d->d_drive, drive, b_pole, stream)
		 && gpu_memset(d->d_pole, 0, b_pole, stream)
		 && gpu_memset(d->d_pre, 0, b_edge, stream)
		 && gpu_memset(d->d_ade, 0, b_edge, stream)
		 && gpu_stream_sync(stream);
	if (!ok)
	{
		gpu_debye_destroy(d);
		return NULL;
	}
	d->bytes = b_target + 3 * b_edge + 3 * b_pole;
	return d;
}

unsigned gpu_debye_count(const gpu_debye* d)
{
	return d ? d->count : 0;
}

unsigned gpu_debye_poles(const gpu_debye* d)
{
	return d ? d->poles : 0;
}

size_t gpu_debye_device_bytes(const gpu_debye* d)
{
	return d ? d->bytes : 0;
}

bool gpu_debye_pre(const gpu_debye* d, const float* volt, gpu_stream_t stream)
{
	if (!d || !volt)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (d->count == 0)
		return true;
	const unsigned blocks = (d->count + DEBYE_BLOCK - 1) / DEBYE_BLOCK;
	k_debye_pre<<<blocks, DEBYE_BLOCK, 0, to_stream(stream)>>>(
		d->count, d->poles, d->d_target, d->d_relax, d->d_drive, d->d_pole, d->d_pre, volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_debye_post(const gpu_debye* d, const float* volt, gpu_stream_t stream)
{
	if (!d || !volt)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (d->count == 0)
		return true;
	const unsigned blocks = (d->count + DEBYE_BLOCK - 1) / DEBYE_BLOCK;
	k_debye_post<<<blocks, DEBYE_BLOCK, 0, to_stream(stream)>>>(
		d->count, d->poles, d->d_target, d->d_solve, d->d_drive, d->d_pole, d->d_pre, d->d_ade, volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_debye_apply(const gpu_debye* d, float* volt, gpu_stream_t stream)
{
	if (!d || !volt)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (d->count == 0)
		return true;
	const unsigned blocks = (d->count + DEBYE_BLOCK - 1) / DEBYE_BLOCK;
	k_debye_apply<<<blocks, DEBYE_BLOCK, 0, to_stream(stream)>>>(d->count, d->d_target, d->d_ade, volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_debye_download_state(const gpu_debye* d, float* pole, float* pre, float* ade, gpu_stream_t stream)
{
	if (!d)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (d->count == 0)
		return true;
	bool ok = true;
	if (pole)
		ok = ok && gpu_memcpy_d2h(pole, d->d_pole, (size_t)d->poles * d->count * sizeof(float), stream);
	if (pre)
		ok = ok && gpu_memcpy_d2h(pre, d->d_pre, (size_t)d->count * sizeof(float), stream);
	if (ade)
		ok = ok && gpu_memcpy_d2h(ade, d->d_ade, (size_t)d->count * sizeof(float), stream);
	return ok && gpu_stream_sync(stream);
}

const unsigned SS_BLOCK = 128;

__global__ void __launch_bounds__(SS_BLOCK)
k_ss_record(unsigned count, unsigned stride, unsigned rel_pos, const unsigned long long* __restrict__ target,
			const float* __restrict__ volt, float* __restrict__ records)
{
	const unsigned i = blockIdx.x * SS_BLOCK + threadIdx.x;
	if (i >= count)
		return;
	records[(size_t)i * stride + rel_pos] = volt[target[i]];
}

__global__ void __launch_bounds__(SS_BLOCK)
k_ss_record_devts(unsigned count, unsigned stride, const unsigned int* __restrict__ d_ts, unsigned int ts_offset,
				  const unsigned long long* __restrict__ target, const float* __restrict__ volt,
				  float* __restrict__ records)
{
	const unsigned i = blockIdx.x * SS_BLOCK + threadIdx.x;
	if (i >= count)
		return;
	const unsigned rel_pos = (*d_ts + ts_offset) % stride;
	records[(size_t)i * stride + rel_pos] = volt[target[i]];
}

struct gpu_ss
{
	unsigned count;
	unsigned period;
	size_t bytes;
	unsigned long long* d_target;
	float* d_records;	// [count][2*period]
};

size_t gpu_ss_bytes_needed(unsigned count, unsigned period)
{
	if (count == 0 || period == 0)
		return 0;
	return (size_t)count * sizeof(unsigned long long) + (size_t)count * 2 * period * sizeof(float);
}

void gpu_ss_destroy(gpu_ss* ss)
{
	if (!ss)
		return;
	gpu_free(ss->d_target);
	gpu_free(ss->d_records);
	delete ss;
}

gpu_ss* gpu_ss_create(unsigned count, unsigned period, const unsigned long long* target, gpu_stream_t stream)
{
	gpu_ss* ss = new (std::nothrow) gpu_ss();
	if (!ss)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	ss->count = count;
	ss->period = period;
	if (count == 0 || period == 0)
		return ss;
	if (!target)
	{
		delete ss;
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	const size_t b_target = (size_t)count * sizeof(unsigned long long);
	const size_t b_rec = (size_t)count * 2 * period * sizeof(float);
	bool ok = gpu_malloc((void**)&ss->d_target, b_target) && gpu_malloc((void**)&ss->d_records, b_rec)
			  && gpu_memcpy_h2d(ss->d_target, target, b_target, stream) && gpu_memset(ss->d_records, 0, b_rec, stream)
			  && gpu_stream_sync(stream);
	if (!ok)
	{
		gpu_ss_destroy(ss);
		return NULL;
	}
	ss->bytes = b_target + b_rec;
	return ss;
}

size_t gpu_ss_device_bytes(const gpu_ss* ss)
{
	return ss ? ss->bytes : 0;
}

bool gpu_ss_record(const gpu_ss* ss, const float* volt, unsigned rel_pos, gpu_stream_t stream)
{
	if (!ss || (ss->count > 0 && ss->period > 0 && (!volt || rel_pos >= 2 * ss->period)))
		return GPU_CHECK(gpuErrorInvalidValue);
	if (ss->count == 0 || ss->period == 0)
		return true;
	const unsigned blocks = (ss->count + SS_BLOCK - 1) / SS_BLOCK;
	k_ss_record<<<blocks, SS_BLOCK, 0, to_stream(stream)>>>(ss->count, 2 * ss->period, rel_pos, ss->d_target, volt,
															 ss->d_records);
	return GPU_CHECK_LAUNCH();
}

bool gpu_ss_record_devts(const gpu_ss* ss, const float* volt, const unsigned int* d_ts, unsigned int ts_offset,
						 gpu_stream_t stream)
{
	if (!ss || !d_ts || (ss->count > 0 && ss->period > 0 && !volt))
		return GPU_CHECK(gpuErrorInvalidValue);
	if (ss->count == 0 || ss->period == 0)
		return true;
	const unsigned blocks = (ss->count + SS_BLOCK - 1) / SS_BLOCK;
	k_ss_record_devts<<<blocks, SS_BLOCK, 0, to_stream(stream)>>>(ss->count, 2 * ss->period, d_ts, ts_offset,
																  ss->d_target, volt, ss->d_records);
	return GPU_CHECK_LAUNCH();
}

bool gpu_ss_download(const gpu_ss* ss, float* out, gpu_stream_t stream)
{
	if (!ss || (ss->count > 0 && ss->period > 0 && !out))
		return GPU_CHECK(gpuErrorInvalidValue);
	if (ss->count == 0 || ss->period == 0)
		return true;
	return gpu_memcpy_d2h(out, ss->d_records, (size_t)ss->count * 2 * ss->period * sizeof(float), stream)
		   && gpu_stream_sync(stream);
}

// ---- Cylindrical coordinates extension ------------------------------------

namespace
{
const unsigned CYL_BLOCK = 128;

__global__ void __launch_bounds__(CYL_BLOCK)
k_cyl_r0(unsigned ny, unsigned nz, unsigned nzp, size_t comp, const float* __restrict__ vv_r0,
		 const float* __restrict__ vi_r0, float* __restrict__ volt, const float* __restrict__ curr)
{
	const unsigned k = blockIdx.x * CYL_BLOCK + threadIdx.x;
	if (k >= nz)
		return;
	float* __restrict__ Vy = volt + comp;
	float* __restrict__ Vz = volt + 2 * comp;
	const float* __restrict__ Iy = curr + comp;
	float v = Vz[k] * vv_r0[k];
	const float vi = vi_r0[k];
	for (unsigned j = 0; j + 1 < ny; ++j)
		v += vi * Iy[(size_t)j * nzp + k];
	for (unsigned j = 0; j < ny; ++j)
	{
		const size_t idx = (size_t)j * nzp + k;
		Vy[idx] = 0.0f;
		Vz[idx] = v;
	}
}

__global__ void __launch_bounds__(CYL_BLOCK)
k_cyl_close_volt(unsigned nx, unsigned ny, unsigned nz, unsigned nzp, size_t comp, float* __restrict__ volt)
{
	const unsigned tid = blockIdx.x * CYL_BLOCK + threadIdx.x;
	const unsigned total = nx * nz;
	if (tid >= total)
		return;
	const unsigned i = tid / nz;
	const unsigned k = tid % nz;
	const size_t plane = (size_t)ny * nzp;
	const size_t dst = (size_t)i * plane + k;
	const size_t src = (size_t)i * plane + (size_t)(ny - 2) * nzp + k;
	volt[dst] = volt[src];
	volt[2 * comp + dst] = volt[2 * comp + src];
}

__global__ void __launch_bounds__(CYL_BLOCK)
k_cyl_close_curr(unsigned nx, unsigned ny, unsigned nz, unsigned nzp, size_t comp, float* __restrict__ curr)
{
	const unsigned tid = blockIdx.x * CYL_BLOCK + threadIdx.x;
	const unsigned nxm = nx - 1;
	const unsigned nzm = nz - 1;
	const unsigned total = nxm * nzm;
	if (tid >= total)
		return;
	const unsigned i = tid / nzm;
	const unsigned k = tid % nzm;
	const size_t plane = (size_t)ny * nzp;
	const size_t src = (size_t)i * plane + k;
	const size_t dst = (size_t)i * plane + (size_t)(ny - 2) * nzp + k;
	curr[dst] = curr[src];
	curr[2 * comp + dst] = curr[2 * comp + src];
}

__global__ void __launch_bounds__(CYL_BLOCK)
k_cmg_sync_volt(unsigned rPos, unsigned nHalf, unsigned nz, unsigned base_ny, unsigned base_nzp, size_t base_comp,
				unsigned inner_ny, unsigned inner_nzp, size_t inner_comp, const float* __restrict__ base_volt,
				float* __restrict__ inner_volt)
{
	const unsigned tid = blockIdx.x * CYL_BLOCK + threadIdx.x;
	const unsigned total = nHalf * nz;
	if (tid >= total)
		return;
	const unsigned j_half = tid / nz;
	const unsigned k = tid % nz;
	const unsigned j = j_half * 2;
	const size_t b0 = ((size_t)rPos * base_ny + j) * base_nzp + k;
	const size_t b1 = b0 + base_nzp;
	const size_t in = ((size_t)rPos * inner_ny + j_half) * inner_nzp + k;
	inner_volt[in] = 0.0f;
	inner_volt[2 * inner_comp + in] = base_volt[2 * base_comp + b0];
	inner_volt[inner_comp + in] = base_volt[base_comp + b0] + base_volt[base_comp + b1];
}

__global__ void __launch_bounds__(CYL_BLOCK)
k_cmg_interp(unsigned rStart, unsigned rCount, unsigned base_ny, unsigned nz, unsigned base_nzp, size_t base_comp,
			 unsigned inner_ny, unsigned inner_nzp, size_t inner_comp,
			 const unsigned* __restrict__ p2p0, const float* __restrict__ w2p0,
			 const unsigned* __restrict__ p2pp0, const float* __restrict__ w2pp0,
			 const unsigned* __restrict__ p2p1, const float* __restrict__ w2p1,
			 const unsigned* __restrict__ p2pp1, const float* __restrict__ w2pp1,
			 float* __restrict__ base_f, const float* __restrict__ inner_f)
{
	const size_t tid = (size_t)blockIdx.x * CYL_BLOCK + threadIdx.x;
	const size_t total = (size_t)rCount * base_ny * nz;
	if (tid >= total)
		return;
	const unsigned k = (unsigned)(tid % nz);
	const size_t rj = tid / nz;
	const unsigned j = (unsigned)(rj % base_ny);
	const unsigned r = rStart + (unsigned)(rj / base_ny);

	const size_t dst = ((size_t)r * base_ny + j) * base_nzp + k;
	const size_t in_r = (size_t)r * inner_ny;

	const size_t sp0 = (in_r + p2p0[j]) * inner_nzp + k;
	const size_t spp0 = (in_r + p2pp0[j]) * inner_nzp + k;
	const float wp0 = w2p0[j];
	const float wpp0 = w2pp0[j];
	base_f[dst] = wp0 * inner_f[sp0] + wpp0 * inner_f[spp0];
	base_f[2 * base_comp + dst] = wp0 * inner_f[2 * inner_comp + sp0] + wpp0 * inner_f[2 * inner_comp + spp0];

	const size_t sp1 = (in_r + p2p1[j]) * inner_nzp + k;
	const size_t spp1 = (in_r + p2pp1[j]) * inner_nzp + k;
	base_f[base_comp + dst] = w2p1[j] * inner_f[inner_comp + sp1] + w2pp1[j] * inner_f[inner_comp + spp1];
}
} // namespace

struct gpu_cyl
{
	gpu_core_grid grid;
	bool closed_alpha;
	bool r0_included;
	size_t bytes;
	float* d_vv_r0;
	float* d_vi_r0;
};

size_t gpu_cyl_bytes_needed(const gpu_core_grid& g, bool r0_included)
{
	return r0_included ? (size_t)2 * g.nz * sizeof(float) : 0;
}

void gpu_cyl_destroy(gpu_cyl* c)
{
	if (!c)
		return;
	gpu_free(c->d_vv_r0);
	gpu_free(c->d_vi_r0);
	delete c;
}

gpu_cyl* gpu_cyl_create(const gpu_core_grid& g, bool closed_alpha, bool r0_included, const float* vv_r0,
						const float* vi_r0, gpu_stream_t stream)
{
	if (r0_included && g.nz > 0 && (!vv_r0 || !vi_r0))
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	gpu_cyl* c = new (std::nothrow) gpu_cyl();
	if (!c)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	c->grid = g;
	c->closed_alpha = closed_alpha;
	c->r0_included = r0_included;
	if (r0_included && g.nz > 0)
	{
		const size_t nb = (size_t)g.nz * sizeof(float);
		bool ok = gpu_malloc((void**)&c->d_vv_r0, nb) && gpu_malloc((void**)&c->d_vi_r0, nb)
				  && gpu_memcpy_h2d(c->d_vv_r0, vv_r0, nb, stream)
				  && gpu_memcpy_h2d(c->d_vi_r0, vi_r0, nb, stream)
				  && gpu_stream_sync(stream);
		if (!ok)
		{
			gpu_cyl_destroy(c);
			return NULL;
		}
		c->bytes = 2 * nb;
	}
	return c;
}

size_t gpu_cyl_device_bytes(const gpu_cyl* c)
{
	return c ? c->bytes : 0;
}

bool gpu_cyl_post_volt(const gpu_cyl* c, float* volt, const float* curr, gpu_stream_t stream)
{
	if (!c || !volt || !curr)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (!c->closed_alpha)
		return true;
	const gpu_core_grid& g = c->grid;
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	if (c->r0_included && g.nz > 0)
	{
		const unsigned blocks = (g.nz + CYL_BLOCK - 1) / CYL_BLOCK;
		k_cyl_r0<<<blocks, CYL_BLOCK, 0, to_stream(stream)>>>(g.ny, g.nz, g.nzp, comp, c->d_vv_r0, c->d_vi_r0, volt,
															  curr);
		if (!GPU_CHECK_LAUNCH())
			return false;
	}
	if (g.nx > 0 && g.ny >= 2 && g.nz > 0)
	{
		const unsigned total = g.nx * g.nz;
		const unsigned blocks = (total + CYL_BLOCK - 1) / CYL_BLOCK;
		k_cyl_close_volt<<<blocks, CYL_BLOCK, 0, to_stream(stream)>>>(g.nx, g.ny, g.nz, g.nzp, comp, volt);
		if (!GPU_CHECK_LAUNCH())
			return false;
	}
	return true;
}

bool gpu_cyl_post_curr(const gpu_cyl* c, float* curr, gpu_stream_t stream)
{
	if (!c || !curr)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (!c->closed_alpha || c->grid.nx < 2 || c->grid.ny < 2 || c->grid.nz < 2)
		return true;
	const gpu_core_grid& g = c->grid;
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	const unsigned total = (g.nx - 1) * (g.nz - 1);
	const unsigned blocks = (total + CYL_BLOCK - 1) / CYL_BLOCK;
	k_cyl_close_curr<<<blocks, CYL_BLOCK, 0, to_stream(stream)>>>(g.nx, g.ny, g.nz, g.nzp, comp, curr);
	return GPU_CHECK_LAUNCH();
}

struct gpu_cmg
{
	unsigned base_ny;
	size_t bytes;
	unsigned* d_pos_v_2p[2];
	unsigned* d_pos_v_2pp[2];
	float* d_w_v_2p[2];
	float* d_w_v_2pp[2];
	unsigned* d_pos_i_2p[2];
	unsigned* d_pos_i_2pp[2];
	float* d_w_i_2p[2];
	float* d_w_i_2pp[2];
};

size_t gpu_cmg_bytes_needed(unsigned base_ny)
{
	return (size_t)base_ny * (8 * sizeof(unsigned) + 8 * sizeof(float));
}

void gpu_cmg_destroy(gpu_cmg* cmg)
{
	if (!cmg)
		return;
	for (int d = 0; d < 2; ++d)
	{
		gpu_free(cmg->d_pos_v_2p[d]);
		gpu_free(cmg->d_pos_v_2pp[d]);
		gpu_free(cmg->d_w_v_2p[d]);
		gpu_free(cmg->d_w_v_2pp[d]);
		gpu_free(cmg->d_pos_i_2p[d]);
		gpu_free(cmg->d_pos_i_2pp[d]);
		gpu_free(cmg->d_w_i_2p[d]);
		gpu_free(cmg->d_w_i_2pp[d]);
	}
	delete cmg;
}

gpu_cmg* gpu_cmg_create(unsigned base_ny,
						const unsigned* pos_v_2p_0, const float* w_v_2p_0,
						const unsigned* pos_v_2pp_0, const float* w_v_2pp_0,
						const unsigned* pos_v_2p_1, const float* w_v_2p_1,
						const unsigned* pos_v_2pp_1, const float* w_v_2pp_1,
						const unsigned* pos_i_2p_0, const float* w_i_2p_0,
						const unsigned* pos_i_2pp_0, const float* w_i_2pp_0,
						const unsigned* pos_i_2p_1, const float* w_i_2p_1,
						const unsigned* pos_i_2pp_1, const float* w_i_2pp_1,
						gpu_stream_t stream)
{
	if (base_ny == 0)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	gpu_cmg* cmg = new (std::nothrow) gpu_cmg();
	if (!cmg)
	{
		GPU_CHECK(gpuErrorInvalidValue);
		return NULL;
	}
	cmg->base_ny = base_ny;
	const unsigned* pv2p[2] = {pos_v_2p_0, pos_v_2p_1};
	const unsigned* pv2pp[2] = {pos_v_2pp_0, pos_v_2pp_1};
	const float* wv2p[2] = {w_v_2p_0, w_v_2p_1};
	const float* wv2pp[2] = {w_v_2pp_0, w_v_2pp_1};
	const unsigned* pi2p[2] = {pos_i_2p_0, pos_i_2p_1};
	const unsigned* pi2pp[2] = {pos_i_2pp_0, pos_i_2pp_1};
	const float* wi2p[2] = {w_i_2p_0, w_i_2p_1};
	const float* wi2pp[2] = {w_i_2pp_0, w_i_2pp_1};
	const size_t bu = (size_t)base_ny * sizeof(unsigned);
	const size_t bf = (size_t)base_ny * sizeof(float);
	bool ok = true;
	for (int d = 0; ok && d < 2; ++d)
	{
		ok = gpu_malloc((void**)&cmg->d_pos_v_2p[d], bu) && gpu_malloc((void**)&cmg->d_pos_v_2pp[d], bu)
			 && gpu_malloc((void**)&cmg->d_w_v_2p[d], bf) && gpu_malloc((void**)&cmg->d_w_v_2pp[d], bf)
			 && gpu_malloc((void**)&cmg->d_pos_i_2p[d], bu) && gpu_malloc((void**)&cmg->d_pos_i_2pp[d], bu)
			 && gpu_malloc((void**)&cmg->d_w_i_2p[d], bf) && gpu_malloc((void**)&cmg->d_w_i_2pp[d], bf)
			 && gpu_memcpy_h2d(cmg->d_pos_v_2p[d], pv2p[d], bu, stream)
			 && gpu_memcpy_h2d(cmg->d_pos_v_2pp[d], pv2pp[d], bu, stream)
			 && gpu_memcpy_h2d(cmg->d_w_v_2p[d], wv2p[d], bf, stream)
			 && gpu_memcpy_h2d(cmg->d_w_v_2pp[d], wv2pp[d], bf, stream)
			 && gpu_memcpy_h2d(cmg->d_pos_i_2p[d], pi2p[d], bu, stream)
			 && gpu_memcpy_h2d(cmg->d_pos_i_2pp[d], pi2pp[d], bu, stream)
			 && gpu_memcpy_h2d(cmg->d_w_i_2p[d], wi2p[d], bf, stream)
			 && gpu_memcpy_h2d(cmg->d_w_i_2pp[d], wi2pp[d], bf, stream);
	}
	ok = ok && gpu_stream_sync(stream);
	if (!ok)
	{
		gpu_cmg_destroy(cmg);
		return NULL;
	}
	cmg->bytes = gpu_cmg_bytes_needed(base_ny);
	return cmg;
}

size_t gpu_cmg_device_bytes(const gpu_cmg* cmg)
{
	return cmg ? cmg->bytes : 0;
}

bool gpu_cmg_sync_volt(const gpu_core_grid& g_base, const float* base_volt, const gpu_core_grid& g_inner,
					   float* inner_volt, unsigned rPos, gpu_stream_t stream)
{
	if (!base_volt || !inner_volt || rPos >= g_base.nx || rPos >= g_inner.nx || g_base.ny < 2)
		return GPU_CHECK(gpuErrorInvalidValue);
	const unsigned nHalf = g_base.ny / 2;	// pos[1] = 0, 2, ... < base_ny - 1
	if (nHalf == 0 || g_base.nz == 0)
		return true;
	const size_t base_comp = (size_t)g_base.nx * g_base.ny * g_base.nzp;
	const size_t inner_comp = (size_t)g_inner.nx * g_inner.ny * g_inner.nzp;
	const unsigned total = nHalf * g_base.nz;
	const unsigned blocks = (total + CYL_BLOCK - 1) / CYL_BLOCK;
	k_cmg_sync_volt<<<blocks, CYL_BLOCK, 0, to_stream(stream)>>>(
		rPos, nHalf, g_base.nz, g_base.ny, g_base.nzp, base_comp, g_inner.ny, g_inner.nzp, inner_comp, base_volt,
		inner_volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_cmg_interp_volt(const gpu_cmg* cmg, const gpu_core_grid& g_base, float* base_volt,
						 const gpu_core_grid& g_inner, const float* inner_volt, unsigned rStart, unsigned rStop,
						 gpu_stream_t stream)
{
	if (!cmg || !base_volt || !inner_volt || rStop > g_base.nx || rStop > g_inner.nx)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (rStart >= rStop || g_base.ny == 0 || g_base.nz == 0)
		return true;
	const unsigned rCount = rStop - rStart;
	const size_t base_comp = (size_t)g_base.nx * g_base.ny * g_base.nzp;
	const size_t inner_comp = (size_t)g_inner.nx * g_inner.ny * g_inner.nzp;
	const size_t total = (size_t)rCount * g_base.ny * g_base.nz;
	const unsigned blocks = (unsigned)((total + CYL_BLOCK - 1) / CYL_BLOCK);
	k_cmg_interp<<<blocks, CYL_BLOCK, 0, to_stream(stream)>>>(
		rStart, rCount, g_base.ny, g_base.nz, g_base.nzp, base_comp, g_inner.ny, g_inner.nzp, inner_comp,
		cmg->d_pos_v_2p[0], cmg->d_w_v_2p[0], cmg->d_pos_v_2pp[0], cmg->d_w_v_2pp[0],
		cmg->d_pos_v_2p[1], cmg->d_w_v_2p[1], cmg->d_pos_v_2pp[1], cmg->d_w_v_2pp[1],
		base_volt, inner_volt);
	return GPU_CHECK_LAUNCH();
}

bool gpu_cmg_interp_curr(const gpu_cmg* cmg, const gpu_core_grid& g_base, float* base_curr,
						 const gpu_core_grid& g_inner, const float* inner_curr, unsigned rStart, unsigned rStop,
						 gpu_stream_t stream)
{
	if (!cmg || !base_curr || !inner_curr || rStop > g_base.nx || rStop > g_inner.nx)
		return GPU_CHECK(gpuErrorInvalidValue);
	if (rStart >= rStop || g_base.ny == 0 || g_base.nz == 0)
		return true;
	const unsigned rCount = rStop - rStart;
	const size_t base_comp = (size_t)g_base.nx * g_base.ny * g_base.nzp;
	const size_t inner_comp = (size_t)g_inner.nx * g_inner.ny * g_inner.nzp;
	const size_t total = (size_t)rCount * g_base.ny * g_base.nz;
	const unsigned blocks = (unsigned)((total + CYL_BLOCK - 1) / CYL_BLOCK);
	k_cmg_interp<<<blocks, CYL_BLOCK, 0, to_stream(stream)>>>(
		rStart, rCount, g_base.ny, g_base.nz, g_base.nzp, base_comp, g_inner.ny, g_inner.nzp, inner_comp,
		cmg->d_pos_i_2p[0], cmg->d_w_i_2p[0], cmg->d_pos_i_2pp[0], cmg->d_w_i_2pp[0],
		cmg->d_pos_i_2p[1], cmg->d_w_i_2p[1], cmg->d_pos_i_2pp[1], cmg->d_w_i_2pp[1],
		base_curr, inner_curr);
	return GPU_CHECK_LAUNCH();
}

bool gpu_inject_fault(gpu_stream_t stream)
{
	// More threads per block than any device allows: the launch fails with a
	// configuration error and the device stays usable.
	k_noop<<<1, 4096, 0, to_stream(stream)>>>();
	return GPU_CHECK_LAUNCH();
}
