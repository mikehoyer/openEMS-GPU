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

// Scalar host reference of the core FDTD update, the yardstick for the GPU
// kernels in FDTD/gpu/kernels_core.cu. It transliterates Engine_sse
// (engine_sse.cpp), whose arithmetic the default multithreaded engine runs:
//
//  - the same expression per component, V *= vv; V += vi*(a - b - c + d),
//    evaluated left to right in float;
//  - voltages over every (i,j,k); a lower x/y neighbour on the lower face is
//    the cell itself (engine.cpp's shift[] rule, which engine_sse keeps for
//    x and y), the lower z neighbour at k=0 is 0 (engine_sse's temp.f[0]=0);
//  - currents over i < nx-1, j < ny-1 (engine.cpp:170-222, the x range of
//    the multithreaded engine) and every k, the upper z neighbour of
//    k = nz-1 reading 0 (engine_sse's last vector, temp.f[3] = 0, or the
//    zero padding lane above nz-1).
//
// It works on the device layout of gpu_backend.h ([3][nx][ny][nzp], k
// fastest) so that host and device arrays compare with memcmp.
//
// Build it with -ffp-contract=off and without -ffast-math, and run it with
// the MXCSR mode of the engine under test (ref_set_denormal_mode): the SSE
// engines set FTZ|DAZ (Denormal::Disable) unless ENABLE_FLUSH_TO_ZERO=OFF.

#ifndef REF_FDTD_H
#define REF_FDTD_H

#include "gpu_backend.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <limits>
#include <map>
#include <stdint.h>
#include <vector>
#if defined(__SSE__) || defined(__x86_64__)
#include <xmmintrin.h>
#define REF_HAVE_MXCSR 1
#endif

// MXCSR bit 15 = FTZ (flush underflowing results), bit 6 = DAZ (treat
// subnormal inputs as zero); the pair is what Denormal::Disable sets.
inline bool ref_set_denormal_mode(bool flush)
{
#ifdef REF_HAVE_MXCSR
	const unsigned bits = 0x8040;
	unsigned csr = _mm_getcsr();
	_mm_setcsr(flush ? (csr | bits) : (csr & ~bits));
	return true;
#else
	return !flush;
#endif
}

inline unsigned ref_get_mxcsr()
{
#ifdef REF_HAVE_MXCSR
	return _mm_getcsr();
#else
	return 0;
#endif
}

// Variants exist only to show that the unit test can tell the rules apart.
enum ref_z_lower
{
	REF_Z_LOWER_ZERO,	// engine_sse: curr(.,k-1) at k=0 reads 0 (the reference)
	REF_Z_LOWER_SHIFT	// basic engine: the cell itself
};

inline void ref_update_volt(const gpu_core_grid& g, float* volt, const float* curr,
							const float* vv, const float* vi, ref_z_lower zrule = REF_Z_LOWER_ZERO)
{
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	const float* Ix = curr;
	const float* Iy = curr + comp;
	const float* Iz = curr + 2 * comp;
	for (unsigned i = 0; i < g.nx; ++i)
		for (unsigned j = 0; j < g.ny; ++j)
			for (unsigned k = 0; k < g.nz; ++k)
			{
				const size_t c = gpu_core_index(g, 0, i, j, k);
				const size_t c_im = (i > 0) ? gpu_core_index(g, 0, i - 1, j, k) : c;
				const size_t c_jm = (j > 0) ? gpu_core_index(g, 0, i, j - 1, k) : c;
				float Ix_km, Iy_km;
				if (k > 0)
				{
					Ix_km = Ix[c - 1];
					Iy_km = Iy[c - 1];
				}
				else if (zrule == REF_Z_LOWER_SHIFT)
				{
					Ix_km = Ix[c];
					Iy_km = Iy[c];
				}
				else
					Ix_km = Iy_km = 0;

				// x-polarization (engine_sse.cpp, Engine_sse::UpdateVoltages)
				volt[c] *= vv[c];
				volt[c] += vi[c] * (Iz[c] - Iz[c_jm] - Iy[c] + Iy_km);
				// y-polarization
				const size_t cy = c + comp;
				volt[cy] *= vv[cy];
				volt[cy] += vi[cy] * (Ix[c] - Ix_km - Iz[c] + Iz[c_im]);
				// z-polarization
				const size_t cz = c + 2 * comp;
				volt[cz] *= vv[cz];
				volt[cz] += vi[cz] * (Iy[c] - Iy[c_im] - Ix[c] + Ix[c_jm]);
			}
}

enum ref_z_upper
{
	REF_Z_UPPER_ZERO,	// engine_sse: k = nz-1 is updated, volt(.,k+1) reads 0 (the reference)
	REF_Z_UPPER_SKIP	// basic engine: k < nz-1 only
};

inline void ref_update_curr(const gpu_core_grid& g, float* curr, const float* volt,
							const float* ii, const float* iv, ref_z_upper zrule = REF_Z_UPPER_ZERO)
{
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	const float* Vx = volt;
	const float* Vy = volt + comp;
	const float* Vz = volt + 2 * comp;
	const unsigned kend = (zrule == REF_Z_UPPER_ZERO) ? g.nz : g.nz - 1;
	for (unsigned i = 0; i + 1 < g.nx; ++i)
		for (unsigned j = 0; j + 1 < g.ny; ++j)
			for (unsigned k = 0; k < kend; ++k)
			{
				const size_t c = gpu_core_index(g, 0, i, j, k);
				const size_t c_ip = gpu_core_index(g, 0, i + 1, j, k);
				const size_t c_jp = gpu_core_index(g, 0, i, j + 1, k);
				const size_t c_kp = c + 1;
				const float Vx_kp = (k + 1 < g.nz) ? Vx[c_kp] : 0.0f;
				const float Vy_kp = (k + 1 < g.nz) ? Vy[c_kp] : 0.0f;

				// x-pol (engine_sse.cpp, Engine_sse::UpdateCurrents)
				curr[c] *= ii[c];
				curr[c] += iv[c] * (Vz[c] - Vz[c_jp] - Vy[c] + Vy_kp);
				// y-pol
				const size_t cy = c + comp;
				curr[cy] *= ii[cy];
				curr[cy] += iv[cy] * (Vx[c] - Vx_kp - Vz[c] + Vz[c_ip]);
				// z-pol
				const size_t cz = c + 2 * comp;
				curr[cz] *= ii[cz];
				curr[cz] += iv[cz] * (Vy[c] - Vy[c_ip] - Vx[c] + Vx[c_jp]);
			}
}

// One UPML slab (Operator_Ext_UPML + Engine_Ext_UPML): its box, its six
// coefficient arrays and its two flux arrays, each [3][num0][num1][num2]
// (the ArrayNIJK layout, k fastest).
// The compressed coefficient form of gpu_core_coeff for one half step,
// built from its two arrays a, b (vv, vi or ii, iv; [3][nx][ny][nzp] each):
// row 0 all NaN (the row of the padding cells, so a kernel that used it
// would poison the fields), then one row a[3], b[3] per bitwise distinct
// set in order of first use, and one row index per cell.
inline void ref_compress_coeff(const gpu_core_grid& g, const float* a, const float* b, std::vector<float>& rows,
							   std::vector<unsigned>& idx)
{
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	const float* src[2] = {a, b};
	rows.assign(6, std::numeric_limits<float>::quiet_NaN());
	idx.assign(comp, 0);
	std::map<std::vector<uint32_t>, unsigned> seen;
	std::vector<uint32_t> key(6);
	for (unsigned i = 0; i < g.nx; ++i)
		for (unsigned j = 0; j < g.ny; ++j)
			for (unsigned k = 0; k < g.nz; ++k)
			{
				const size_t c = ((size_t)i * g.ny + j) * g.nzp + k;
				for (int q = 0; q < 2; ++q)
					for (int n = 0; n < 3; ++n)
						memcpy(&key[3 * q + n], &src[q][n * comp + c], sizeof(float));
				std::map<std::vector<uint32_t>, unsigned>::iterator it = seen.find(key);
				if (it == seen.end())
				{
					it = seen.insert(std::make_pair(key, (unsigned)(rows.size() / 6))).first;
					for (int m = 0; m < 6; ++m)
					{
						float v;
						memcpy(&v, &key[m], sizeof(float));
						rows.push_back(v);
					}
				}
				idx[c] = it->second;
			}
}

// Device copies of both half steps' tables (ref_compress_coeff) of the four
// arrays, with 16-bit indices if idx16; fills c (and the pointers to free).
inline bool ref_upload_compressed(const gpu_core_grid& g, const float* vv, const float* vi, const float* ii,
								  const float* iv, bool idx16, gpu_stream_t s, gpu_core_coeff* c, void* d_idx[2],
								  float* d_tab[2])
{
	*c = gpu_core_coeff();
	bool ok = true;
	for (int h = 0; ok && h < 2; ++h)
	{
		std::vector<float> rows;
		std::vector<unsigned> idx;
		ref_compress_coeff(g, h ? ii : vv, h ? iv : vi, rows, idx);
		const unsigned nrows = (unsigned)(rows.size() / 6);
		if (idx16 && nrows > 65536)
			return false;
		std::vector<unsigned short> i16(idx16 ? idx.size() : 0);
		for (size_t n = 0; n < i16.size(); ++n)
			i16[n] = (unsigned short)idx[n];
		const size_t ib = idx16 ? i16.size() * sizeof(unsigned short) : idx.size() * sizeof(unsigned);
		ok = gpu_malloc(&d_idx[h], ib) && gpu_malloc((void**)&d_tab[h], rows.size() * sizeof(float))
			 && gpu_memcpy_h2d(d_idx[h], idx16 ? (const void*)&i16[0] : (const void*)&idx[0], ib, s)
			 && gpu_memcpy_h2d(d_tab[h], &rows[0], rows.size() * sizeof(float), s) && gpu_stream_sync(s);
		c->idx[h] = d_idx[h];
		c->idx16[h] = idx16;
		c->tab[h] = d_tab[h];
		c->rows[h] = nrows;
	}
	return ok;
}

struct ref_upml_slab
{
	unsigned start[3];
	unsigned num[3];
	std::vector<float> vv, vvfo, vvfn, ii, iifo, iifn;
	std::vector<float> volt_flux, curr_flux;

	size_t at(unsigned n, unsigned li, unsigned lj, unsigned lk) const
	{
		return (((size_t)n * num[0] + li) * num[1] + lj) * num[2] + lk;
	}
};

// Engine_Ext_UPML::DoPreVoltageUpdatesImpl (current = false) and
// DoPreCurrentUpdatesImpl (current = true), one thread's loop over the whole
// slab, per value: f_help = c*V - cfo*F; V := F; F := f_help.
// skip_noncore is a deliberately wrong variant for the test's sensitivity
// check: it leaves out the slab currents the core does not update (i = nx-1
// or j = ny-1), which the CPU extension does visit.
inline void ref_upml_pre(const gpu_core_grid& g, float* field, ref_upml_slab& s, bool current,
						 bool skip_noncore = false)
{
	const std::vector<float>& c = current ? s.ii : s.vv;
	const std::vector<float>& cfo = current ? s.iifo : s.vvfo;
	std::vector<float>& flux = current ? s.curr_flux : s.volt_flux;
	float f_help;
	for (unsigned li = 0; li < s.num[0]; ++li)
		for (unsigned lj = 0; lj < s.num[1]; ++lj)
			for (unsigned lk = 0; lk < s.num[2]; ++lk)
				for (unsigned n = 0; n < 3; ++n)
				{
					if (skip_noncore && current && (li + s.start[0] + 1 >= g.nx || lj + s.start[1] + 1 >= g.ny))
						continue;
					const size_t l = s.at(n, li, lj, lk);
					float& V = field[gpu_core_index(g, n, li + s.start[0], lj + s.start[1], lk + s.start[2])];
					f_help = c[l] * V - cfo[l] * flux[l];
					V = flux[l];
					flux[l] = f_help;
				}
}

// Engine_Ext_UPML::DoPostVoltageUpdatesImpl / DoPostCurrentUpdatesImpl:
// f_help = F; F := V; V = f_help + cfn*F.
inline void ref_upml_post(const gpu_core_grid& g, float* field, ref_upml_slab& s, bool current,
						 bool skip_noncore = false)
{
	const std::vector<float>& cfn = current ? s.iifn : s.vvfn;
	std::vector<float>& flux = current ? s.curr_flux : s.volt_flux;
	float f_help;
	for (unsigned li = 0; li < s.num[0]; ++li)
		for (unsigned lj = 0; lj < s.num[1]; ++lj)
			for (unsigned lk = 0; lk < s.num[2]; ++lk)
				for (unsigned n = 0; n < 3; ++n)
				{
					if (skip_noncore && current && (li + s.start[0] + 1 >= g.nx || lj + s.start[1] + 1 >= g.ny))
						continue;
					const size_t l = s.at(n, li, lj, lk);
					float& V = field[gpu_core_index(g, n, li + s.start[0], lj + s.start[1], lk + s.start[2])];
					f_help = flux[l];
					flux[l] = V;
					V = f_help + cfn[l] * flux[l];
				}
}

// One CPU timestep with UPML and no other extension (Engine::IterateTS):
// pre hooks in reverse extension order, core, post hooks in order, for the
// voltages and then the currents. The slabs are the sorted UPML extensions.
inline void ref_step_upml(const gpu_core_grid& g, float* volt, float* curr, const float* vv, const float* vi,
						  const float* ii, const float* iv, std::vector<ref_upml_slab>& slabs,
						  ref_z_upper zrule = REF_Z_UPPER_ZERO, bool skip_noncore = false)
{
	for (size_t n = slabs.size(); n-- > 0;)
		ref_upml_pre(g, volt, slabs[n], false);
	ref_update_volt(g, volt, curr, vv, vi);
	for (size_t n = 0; n < slabs.size(); ++n)
		ref_upml_post(g, volt, slabs[n], false);

	for (size_t n = slabs.size(); n-- > 0;)
		ref_upml_pre(g, curr, slabs[n], true, skip_noncore);
	ref_update_curr(g, curr, volt, ii, iv, zrule);
	for (size_t n = 0; n < slabs.size(); ++n)
		ref_upml_post(g, curr, slabs[n], true, skip_noncore);
}

// Soft excitation, Engine_Ext_Excitation::Apply2VoltagesImpl (and the
// identical Apply2CurrentImpl), entry by entry in list order. target[n] is
// the gpu_core_index of entry n; p is numTS+1, or the period in timesteps.
// reverse = true applies the entries last to first: a wrong order, only for
// showing that the test sees the order of entries sharing a target.
inline void ref_excitation(float* field, unsigned count, const unsigned long long* target, const unsigned* delay,
						   const float* amp, const float* signal, unsigned length, int numTS, int p,
						   bool reverse = false)
{
	for (unsigned m = 0; m < count; ++m)
	{
		unsigned n = reverse ? count - 1 - m : m;
		int exc_pos = numTS - (int)delay[n];
		exc_pos *= (exc_pos>0);
		exc_pos %= p;
		exc_pos *= (exc_pos<(int)length);
		field[target[n]] = field[target[n]] + amp[n]*signal[exc_pos];
	}
}

// Lumped RLC, Engine_Ext_LumpedRLC (engine_ext_lumpedRLC.cpp) line for
// line: the same pointer triples rotated the same way, the same three loops
// in Apply2Voltages (read every V, update every entry, write every V). The
// arrays the pointers start at are buffer slots 0, 1, 2 (vd_buf/j_buf), the
// layout gpu_rlc_download_state returns. coeff[c] is coefficient c of
// gpu_backend.h's gpu_rlc_coeff, target[n] entry n's gpu_core_index.
// Mutations, only for the test's sensitivity checks: reverse_write writes
// the entries last to first (the first entry wins a shared target),
// no_rotate never rotates the pointers.
struct ref_rlc
{
	unsigned count;
	const unsigned long long* target;
	const float* coeff[GPU_RLC_NCOEFF];
	std::vector<float> il;
	std::vector<float> vd_buf[3], j_buf[3];
	float* vdn[3];
	float* jn[3];
	bool reverse_write, no_rotate;

	ref_rlc(unsigned n, const unsigned long long* t, const float* const c[GPU_RLC_NCOEFF])
		: count(n), target(t), il(n, 0.0f), reverse_write(false), no_rotate(false)
	{
		for (int k = 0; k < GPU_RLC_NCOEFF; ++k)
			coeff[k] = c[k];
		for (int k = 0; k < 3; ++k)
		{
			vd_buf[k].assign(n, 0.0f);
			j_buf[k].assign(n, 0.0f);
			vdn[k] = vd_buf[k].data();
			jn[k] = j_buf[k].data();
		}
	}
	ref_rlc(const ref_rlc& o)
		: count(o.count), target(o.target), il(o.il), reverse_write(o.reverse_write), no_rotate(o.no_rotate)
	{
		for (int k = 0; k < GPU_RLC_NCOEFF; ++k)
			coeff[k] = o.coeff[k];
		for (int k = 0; k < 3; ++k)
		{
			vd_buf[k] = o.vd_buf[k];
			j_buf[k] = o.j_buf[k];
		}
		for (int k = 0; k < 3; ++k)
			for (int b = 0; b < 3; ++b)
			{
				if (o.vdn[k] == o.vd_buf[b].data())
					vdn[k] = vd_buf[b].data();
				if (o.jn[k] == o.j_buf[b].data())
					jn[k] = j_buf[b].data();
			}
	}

	void pre()
	{
		if (!count)
			return;
		if (!no_rotate)
		{
			float* v_temp = vdn[2];
			vdn[2] = vdn[1];
			vdn[1] = vdn[0];
			vdn[0] = v_temp;
		}
		const float* ilv = coeff[GPU_RLC_ILV];
		const float* i2v = coeff[GPU_RLC_I2V];
		for (unsigned p = 0; p < count; p++)
			il[p] += (i2v[p])*(ilv[p])*vdn[1][p];
	}

	void apply(float* volt)
	{
		if (!count)
			return;
		if (!no_rotate)
		{
			float* v_temp = jn[2];
			jn[2] = jn[1];
			jn[1] = jn[0];
			jn[0] = v_temp;
		}
		const float* vv2 = coeff[GPU_RLC_VV2];
		const float* vj1 = coeff[GPU_RLC_VJ1];
		const float* vj2 = coeff[GPU_RLC_VJ2];
		const float* vvd = coeff[GPU_RLC_VVD];
		const float* ib0 = coeff[GPU_RLC_IB0];
		const float* b1 = coeff[GPU_RLC_B1];
		const float* b2 = coeff[GPU_RLC_B2];
		for (unsigned p = 0; p < count; p++)
			vdn[0][p] = volt[target[p]];
		for (unsigned p = 0; p < count; p++)
		{
			vdn[0][p] = 	(vvd[p])*(
							vdn[0][p] - il[p]
							+
							(vv2[p])*vdn[2][p]
							+
							(vj1[p])*jn[1][p]
							+
							(vj2[p])*jn[2][p]);
			jn[0][p] =	(ib0[p])*(vdn[0][p] - vdn[2][p])
						-
						((b1[p])*(ib0[p]))*jn[1][p]
						-
						((b2[p])*(ib0[p]))*jn[2][p];
		}
		for (unsigned m = 0; m < count; m++)
		{
			unsigned p = reverse_write ? count - 1 - m : m;
			volt[target[p]] = vdn[0][p];
		}
	}
};

// Mur ABC, Engine_Ext_Mur_ABC (engine_ext_mur_abc.cpp) line for line: the
// same pos/pos_shift arrays, loops and expressions, on the device layout.
// The state m_volt_nyP/m_volt_nyPP is [num0][num1] (j fastest), the layout
// gpu_mur_download_state returns. Mutation, only for the test's sensitivity
// checks: fused contracts the pre update into fma(-c, V(line), V(shift)).
struct ref_mur
{
	gpu_core_grid g;
	int ny, nyP, nyPP;
	unsigned line;
	int shift;
	unsigned num[2];
	const float* cP;
	const float* cPP;
	std::vector<float> sP, sPP;
	bool fused;

	ref_mur(const gpu_core_grid& grid, const gpu_mur_face& f)
		: g(grid), ny((int)f.ny), nyP(((int)f.ny + 1) % 3), nyPP(((int)f.ny + 2) % 3), line(f.line),
		  shift((int)f.shift), cP(f.coeff_nyP), cPP(f.coeff_nyPP), fused(false)
	{
		num[0] = f.num[0];
		num[1] = f.num[1];
		sP.assign((size_t)num[0] * num[1], 0.0f);
		sPP.assign((size_t)num[0] * num[1], 0.0f);
	}
	size_t at(int n, const unsigned pos[3]) const {return gpu_core_index(g, n, pos[0], pos[1], pos[2]);}

	void pre(const float* volt)
	{
		unsigned int pos[] = {0,0,0};
		unsigned int pos_shift[] = {0,0,0};
		pos[ny] = line;
		pos_shift[ny] = shift;
		for (unsigned int i = 0; i < num[0]; i++)
		{
			pos[nyP] = i;
			pos_shift[nyP] = i;
			for (unsigned int j = 0; j < num[1]; j++)
			{
				pos[nyPP] = j;
				pos_shift[nyPP] = j;
				const size_t ij = (size_t)i * num[1] + j;
				if (fused)
				{
					sP[ij] = std::fma(-cP[ij], volt[at(nyP, pos)], volt[at(nyP, pos_shift)]);
					sPP[ij] = std::fma(-cPP[ij], volt[at(nyPP, pos)], volt[at(nyPP, pos_shift)]);
					continue;
				}
				sP[ij] = volt[at(nyP, pos_shift)] -
					cP[ij] * volt[at(nyP, pos)];
				sPP[ij] = volt[at(nyPP, pos_shift)] -
					cPP[ij] * volt[at(nyPP, pos)];
			}
		}
	}

	void post(const float* volt)
	{
		unsigned int pos_shift[] = {0,0,0};
		pos_shift[ny] = shift;
		for (unsigned int i = 0; i < num[0]; i++)
		{
			pos_shift[nyP] = i;
			for (unsigned int j = 0; j < num[1]; j++)
			{
				pos_shift[nyPP] = j;
				const size_t ij = (size_t)i * num[1] + j;
				sP[ij] +=
					cP[ij] * volt[at(nyP, pos_shift)];
				sPP[ij] +=
					cPP[ij] * volt[at(nyPP, pos_shift)];
			}
		}
	}

	void apply(float* volt) const
	{
		unsigned int pos[] = {0,0,0};
		pos[ny] = line;
		for (unsigned int i = 0; i < num[0]; i++)
		{
			pos[nyP] = i;
			for (unsigned int j = 0; j < num[1]; j++)
			{
				pos[nyPP] = j;
				const size_t ij = (size_t)i * num[1] + j;
				volt[at(nyP, pos)] = sP[ij];
				volt[at(nyPP, pos)] = sPP[ij];
			}
		}
	}
};

// The voltage ADE of Engine_Ext_LorentzMaterial / Engine_Ext_Dispersive
// (engine_ext_lorentzmaterial.cpp, engine_ext_dispersive.cpp), with the
// CPU's arrays: per order o a cell list pos[o][3][count], coefficients
// v_int/v_ext/v_lor[o][n][i] and state volt_ADE/volt_Lor_ADE[o][n][i], and
// the CPU's loops and statements. An order whose volt_on is false is
// skipped by both hooks; lor_on selects the pole-term branch.
// Variants exist only to show that the unit test can tell the rules apart:
// reverse_apply subtracts the orders last to first, fused contracts the
// pre update into an FMA.
struct ref_disp
{
	struct order
	{
		bool volt_on, lor_on;
		std::vector<unsigned> pos[3];
		std::vector<float> v_int[3], v_ext[3], v_lor[3];
		std::vector<float> volt_ADE[3], volt_Lor_ADE[3];
	};
	gpu_core_grid g;
	std::vector<order> orders;
	bool reverse_apply, fused;

	explicit ref_disp(const gpu_core_grid& grid) : g(grid), reverse_apply(false), fused(false) {}
	size_t at(int n, const order& od, unsigned i) const
	{
		return gpu_core_index(g, n, od.pos[0][i], od.pos[1][i], od.pos[2][i]);
	}
	float GetVolt(const float* volt, int n, const order& od, unsigned i) const {return volt[at(n, od, i)];}

	// Engine_Ext_LorentzMaterial::DoPreVoltageUpdatesImpl
	void pre(const float* volt)
	{
		for (size_t o = 0; o < orders.size(); ++o)
		{
			order& od = orders[o];
			if (!od.volt_on)
				continue;
			const unsigned count = (unsigned)od.pos[0].size();
			if (od.lor_on)
			{
				for (unsigned i = 0; i < count; ++i)
					for (int n = 0; n < 3; ++n)
					{
						od.volt_Lor_ADE[n][i] += od.v_lor[n][i] * od.volt_ADE[n][i];
						od.volt_ADE[n][i] *= od.v_int[n][i];
						if (fused)
							od.volt_ADE[n][i] = std::fma(od.v_ext[n][i], (GetVolt(volt, n, od, i) - od.volt_Lor_ADE[n][i]),
														 od.volt_ADE[n][i]);
						else
							od.volt_ADE[n][i] += od.v_ext[n][i] * (GetVolt(volt, n, od, i) - od.volt_Lor_ADE[n][i]);
					}
			}
			else
			{
				for (unsigned i = 0; i < count; ++i)
					for (int n = 0; n < 3; ++n)
					{
						od.volt_ADE[n][i] *= od.v_int[n][i];
						if (fused)
							od.volt_ADE[n][i] = std::fma(od.v_ext[n][i], GetVolt(volt, n, od, i), od.volt_ADE[n][i]);
						else
							od.volt_ADE[n][i] += od.v_ext[n][i] * GetVolt(volt, n, od, i);
					}
			}
		}
	}

	// Engine_Ext_Dispersive::Apply2VoltagesImpl
	void apply(float* volt) const
	{
		for (size_t m = 0; m < orders.size(); ++m)
		{
			const order& od = orders[reverse_apply ? orders.size() - 1 - m : m];
			if (!od.volt_on)
				continue;
			for (unsigned i = 0; i < od.pos[0].size(); ++i)
				for (int n = 0; n < 3; ++n)
					volt[at(n, od, i)] = volt[at(n, od, i)] - od.volt_ADE[n][i];
		}
	}
};

// Engine_Interface_FDTD::CalcFastEnergy, basic-engine branch, without the
// EPS0/MUE0 factors: over i < nx-1, j < ny-1, k < nz-1, in that loop order,
// E += Vx*Vx; E += Vy*Vy; E += Vz*Vz (float products, double sum), and the
// same for H. Run it under the denormal mode of the engine under test.
inline void ref_energy(const gpu_core_grid& g, const float* volt, const float* curr, double* e, double* h)
{
	double E = 0, H = 0;
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	for (unsigned i = 0; i + 1 < g.nx; ++i)
		for (unsigned j = 0; j + 1 < g.ny; ++j)
			for (unsigned k = 0; k + 1 < g.nz; ++k)
			{
				const size_t c = gpu_core_index(g, 0, i, j, k);
				E += volt[c] * volt[c];
				E += volt[c + comp] * volt[c + comp];
				E += volt[c + 2 * comp] * volt[c + 2 * comp];
				H += curr[c] * curr[c];
				H += curr[c + comp] * curr[c + comp];
				H += curr[c + 2 * comp] * curr[c + 2 * comp];
			}
	*e = E;
	*h = H;
}

// The same float squares summed in long double: an accuracy reference for
// both sums (64-bit mantissa: its rounding error is ~2^11 times smaller
// than that of a double sum).
inline void ref_energy_long(const gpu_core_grid& g, const float* volt, const float* curr, long double* e,
							long double* h)
{
	long double E = 0, H = 0;
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i + 1 < g.nx; ++i)
			for (unsigned j = 0; j + 1 < g.ny; ++j)
				for (unsigned k = 0; k + 1 < g.nz; ++k)
				{
					const size_t c = gpu_core_index(g, 0, i, j, k) + n * comp;
					const float v2 = volt[c] * volt[c];
					const float c2 = curr[c] * curr[c];
					E += v2;
					H += c2;
				}
	*e = E;
	*h = H;
}

// Engine_Interface_FDTD's field interpolation (engine_interface_fdtd.cpp,
// GetRawInterpolatedField and GetRawInterpolatedDualField with type 0, i.e.
// E and H) on the device layout, the operator's edge lengths given as one
// table per axis (Operator::GetEdgeLength depends on the position along its
// own axis only): len for E (the primary mesh), dlen for H (the dual mesh).
// The code follows the CPU's line by line. The variants exist only to show
// that the unit test can tell the rounding apart.
enum ref_fd_variant
{
	REF_FD_EXACT,	// the CPU's arithmetic (the reference)
	REF_FD_FMA,		// the two-tap programs contracted into an FMA
	REF_FD_RECIP	// value * (1/delta) instead of value / delta
};

struct ref_fd_mesh
{
	gpu_core_grid g;
	const double* len[3];
	const double* dlen[3];
	ref_fd_variant variant;
};

// GetRawField / GetRawDualField, type 0
inline double ref_fd_raw(const ref_fd_mesh& m, const float* field, bool dual, unsigned n, const unsigned* pos)
{
	double value = field[gpu_core_index(m.g, n, pos[0], pos[1], pos[2])];
	double delta = (dual ? m.dlen : m.len)[n][pos[n]];
	if (delta)
		return m.variant == REF_FD_RECIP ? value * (1.0 / delta) : value / delta;
	return 0.0;
}

inline double ref_fd_two_tap(const ref_fd_mesh& m, double a, double wa, double b, double wb)
{
	if (m.variant == REF_FD_FMA)
		return std::fma(b, wb, a * wa);
	return a * wa + b * wb;
}

// interp: 0 none, 1 node, 2 cell (Engine_Interface_Base::InterpolationType)
inline void ref_fd_efield(const ref_fd_mesh& m, const float* volt, int interp, const unsigned* pos, double* out)
{
	const unsigned lines[3] = {m.g.nx, m.g.ny, m.g.nz};
	unsigned iPos[] = {pos[0], pos[1], pos[2]};
	int nP, nPP;
	double delta;
	switch (interp)
	{
	default:
	case 0:
		for (int n = 0; n < 3; ++n)
			out[n] = ref_fd_raw(m, volt, false, n, pos);
		break;
	case 1:
		for (int n = 0; n < 3; ++n)
		{
			if (pos[n] == lines[n] - 1)
			{
				--iPos[n];
				out[n] = (double)ref_fd_raw(m, volt, false, n, iPos);
				++iPos[n];
				continue;
			}
			delta = m.len[n][iPos[n]];
			out[n] = ref_fd_raw(m, volt, false, n, iPos);
			if (delta == 0)
			{
				out[n] = 0;
				continue;
			}
			if (pos[n] == 0)
				continue;
			--iPos[n];
			double deltaDown = m.len[n][iPos[n]];
			double deltaRel = delta / (delta + deltaDown);
			out[n] = ref_fd_two_tap(m, out[n], 1.0 - deltaRel, (double)ref_fd_raw(m, volt, false, n, iPos), deltaRel);
			++iPos[n];
		}
		break;
	case 2:
		for (int n = 0; n < 3; ++n)
		{
			nP = (n + 1) % 3;
			nPP = (n + 2) % 3;
			if ((pos[0] == lines[0] - 1) || (pos[1] == lines[1] - 1) || (pos[2] == lines[2] - 1))
			{
				out[n] = 0;
				continue;
			}
			out[n] = ref_fd_raw(m, volt, false, n, iPos);
			++iPos[nP];
			out[n] += ref_fd_raw(m, volt, false, n, iPos);
			++iPos[nPP];
			out[n] += ref_fd_raw(m, volt, false, n, iPos);
			--iPos[nP];
			out[n] += ref_fd_raw(m, volt, false, n, iPos);
			--iPos[nPP];
			out[n] /= 4;
		}
		break;
	}
}

inline void ref_fd_hfield(const ref_fd_mesh& m, const float* curr, int interp, const unsigned* pos, double* out)
{
	const unsigned lines[3] = {m.g.nx, m.g.ny, m.g.nz};
	unsigned iPos[] = {pos[0], pos[1], pos[2]};
	int nP, nPP;
	double delta;
	switch (interp)
	{
	default:
	case 0:
		for (int n = 0; n < 3; ++n)
			out[n] = ref_fd_raw(m, curr, true, n, pos);
		break;
	case 1:
		for (int n = 0; n < 3; ++n)
		{
			nP = (n + 1) % 3;
			nPP = (n + 2) % 3;
			if ((pos[0] == lines[0] - 1) || (pos[1] == lines[1] - 1) || (pos[2] == lines[2] - 1) || (pos[nP] == 0)
				|| (pos[nPP] == 0))
			{
				out[n] = 0;
				continue;
			}
			out[n] = ref_fd_raw(m, curr, true, n, iPos);
			--iPos[nP];
			out[n] += ref_fd_raw(m, curr, true, n, iPos);
			--iPos[nPP];
			out[n] += ref_fd_raw(m, curr, true, n, iPos);
			++iPos[nP];
			out[n] += ref_fd_raw(m, curr, true, n, iPos);
			++iPos[nPP];
			out[n] /= 4;
		}
		break;
	case 2:
		for (int n = 0; n < 3; ++n)
		{
			delta = m.dlen[n][iPos[n]];
			out[n] = ref_fd_raw(m, curr, true, n, iPos);
			if (pos[n] >= lines[n] - 1)
			{
				out[n] = 0;
				continue;
			}
			++iPos[n];
			double deltaUp = m.dlen[n][iPos[n]];
			double deltaRel = delta / (delta + deltaUp);
			out[n] = ref_fd_two_tap(m, out[n], 1.0 - deltaRel, (double)ref_fd_raw(m, curr, true, n, iPos), deltaRel);
			--iPos[n];
		}
		break;
	}
}

// ProcessFields::CalcField for an E (field 0) or H (field 1) dump at the
// grid lines pos[n][0..num[n]-1]: td[n][i][j][k] = (float) the interpolated
// value, the ArrayNIJK order.
inline void ref_fd_calc_field(const ref_fd_mesh& m, const float* fieldptr, int field, int interp,
							  const unsigned* num, const unsigned* const* pos, float* td)
{
	const size_t per = (size_t)num[0] * num[1] * num[2];
	unsigned p[3];
	double out[3];
	for (unsigned i = 0; i < num[0]; ++i)
	{
		p[0] = pos[0][i];
		for (unsigned j = 0; j < num[1]; ++j)
		{
			p[1] = pos[1][j];
			for (unsigned k = 0; k < num[2]; ++k)
			{
				p[2] = pos[2][k];
				if (field == 0)
					ref_fd_efield(m, fieldptr, interp, p, out);
				else
					ref_fd_hfield(m, fieldptr, interp, p, out);
				const size_t o = ((size_t)i * num[1] + j) * num[2] + k;
				td[o] = out[0];
				td[o + per] = out[1];
				td[o + 2 * per] = out[2];
			}
		}
	}
}

// ProcessFieldsFD::Process: field_fd[ijk] += field_td[ijk] * exp_jwt_2_dt,
// written exactly as there (float * complex<float>, complex<float> +=).
inline void ref_fd_accumulate(std::complex<float>* field_fd, const float* field_td, size_t N,
							  std::complex<float> exp_jwt_2_dt)
{
	for (unsigned int ijk = 0; ijk < N; ++ijk)
		field_fd[ijk] += field_td[ijk] * exp_jwt_2_dt;
}

#endif // REF_FDTD_H
