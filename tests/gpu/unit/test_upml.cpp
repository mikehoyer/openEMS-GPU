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

// Bitwise test of the UPML fused into the core kernels (kernels_core.cu)
// against the CPU sequence UPML pre, core, UPML post (ref_step_upml in
// ref_fdtd.h, transliterated from engine_ext_upml.cpp and engine_sse.cpp).
//
//   test_upml [--device N|pci:BB[:DD]|auto] [--steps N] [--seed S]
//
// Each case is a grid and a set of PML faces with their sizes. The slabs are
// cut as Operator_Ext_UPML::Create_UPML cuts them (x slabs over the whole
// yz extent, so they hold the corners; y slabs between them; z slabs in the
// rest), which covers all six faces, edges and corners, slabs reaching the
// last lines where the core does not update currents, and faces of
// different sizes. Slab coefficients follow BuildExtension's three kinds of
// cell: graded PML (operator vv/vi rewritten, the slab's vv/vvfo/vvfn from
// random gradings), disabled ("metal", the operator's vv moved into the
// slab, vvfo = 0, vvfn = 1) and PEC (everything 0), plus some subnormal
// coefficients. The core coefficients elsewhere are random, padding NaN.
//
// Every case runs in four variants (VARIANTS): coefficient arrays and the
// compressed tables with a 32-bit and a 16-bit index, with several launch
// shapes.
//
// After every step (voltages, then currents) the device fields, padding
// included, and every slab's two flux arrays must equal the reference byte
// for byte. Three deliberately wrong references run alongside and must
// differ from the device: the other denormal mode; no UPML on the slab
// currents the core skips (i = nx-1, j = ny-1); currents only to k < nz-1.

#include "gpu_backend.h"
#include "gpu_test_device.h"
#include "ref_fdtd.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <stdint.h>

static int g_failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { ++g_failures; printf("FAIL: " __VA_ARGS__); printf("\n"); \
	if (!gpu_status_ok()) { printf("      %s\n", gpu_status_message()); gpu_status_clear(); } } } while (0)

struct Rng
{
	uint64_t s;
	explicit Rng(uint64_t seed) : s(seed) {}
	uint64_t next()
	{
		uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
		z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
		return z ^ (z >> 31);
	}
	double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }	// [0,1)
	bool coin() { return next() & 1; }
	unsigned below(unsigned n) { return (unsigned)(next() % n); }
};

static float from_bits(uint32_t b)
{
	float f;
	memcpy(&f, &b, 4);
	return f;
}

static uint32_t to_bits(float f)
{
	uint32_t b;
	memcpy(&b, &f, 4);
	return b;
}

static float subnormal(Rng& r, bool sign)
{
	uint32_t m = (uint32_t)(r.next() & 0x7FFFFF);
	if (m == 0)
		m = 1;
	return from_bits((sign ? 0x80000000u : 0u) | m);
}

static float pow2_range(Rng& r, int emin, int emax)
{
	int e = emin + (int)(r.next() % (uint64_t)(emax - emin + 1));
	return (float)std::ldexp(1.0 + r.uniform(), e);
}

// Field values: some +-0, subnormals and tiny normals, mostly O(1).
static float rand_field(Rng& r)
{
	double u = r.uniform();
	bool neg = r.coin();
	float v;
	if (u < 0.05)
		v = 0.0f;
	else if (u < 0.15)
		return subnormal(r, neg);
	else if (u < 0.20)
		v = pow2_range(r, -126, -120);
	else
		v = (float)r.uniform();
	return neg ? -v : v;
}

// Core decay factor (vv/ii) outside the slabs, as in test_core.
static float rand_decay(Rng& r)
{
	double u = r.uniform();
	if (u < 0.05)
		return 0.0f;
	if (u < 0.10)
		return subnormal(r, false);
	if (u < 0.15)
		return 1.0f;
	if (u < 0.17)
		return -(float)(0.5 * r.uniform());
	return (float)(0.9 + 0.1 * r.uniform());
}

// Core coupling (vi/iv), as in test_core.
static float rand_coupling(Rng& r)
{
	double u = r.uniform();
	if (u < 0.05)
		return 0.0f;
	if (u < 0.10)
		return subnormal(r, false);
	if (u < 0.20)
		return pow2_range(r, -149, -100);
	return (float)(0.3 * r.uniform());
}

struct Case
{
	const char* name;
	unsigned n[3];
	int bc[6];			// 1 = PML on that face (x-min, x-max, y-min, ...)
	unsigned size[6];	// PML cells
	unsigned pool;		// 0: every slab cell its own coefficients; N: each
						// cell takes one of N random sets (repeated rows in
						// the device's compressed table)
};

// The slab boxes of Operator_Ext_UPML::Create_UPML, in its insertion order.
static std::vector<ref_upml_slab> cut_slabs(const Case& c)
{
	int BC[6];
	unsigned size[6];
	for (int f = 0; f < 6; ++f)
	{
		BC[f] = c.bc[f];
		size[f] = c.bc[f] ? c.size[f] : 0;
	}
	for (int a = 0; a < 3; ++a)
		if (size[2 * a] * BC[2 * a] + size[2 * a + 1] * BC[2 * a + 1] >= c.n[a])
			BC[2 * a] = BC[2 * a + 1] = size[2 * a] = size[2 * a + 1] = 0;	// "resetting to PEC"

	std::vector<ref_upml_slab> slabs;
	unsigned start[3] = {0, 0, 0};
	unsigned stop[3] = {c.n[0] - 1, c.n[1] - 1, c.n[2] - 1};
	auto add = [&]() {
		// a slab with no lines (a box exactly two lines wider than its
		// opposite PMLs) is a valid, idle extension on the CPU; the engine
		// leaves it out
		if (stop[0] + 1 == start[0] || stop[1] + 1 == start[1] || stop[2] + 1 == start[2])
			return;
		ref_upml_slab s;
		for (int a = 0; a < 3; ++a)
		{
			s.start[a] = start[a];
			s.num[a] = stop[a] - start[a] + 1;
		}
		slabs.push_back(s);
	};
	if (BC[0])
	{
		start[0] = 0;
		stop[0] = size[0];
		add();
	}
	if (BC[1])
	{
		start[0] = c.n[0] - 1 - size[1];
		stop[0] = c.n[0] - 1;
		add();
	}
	start[0] = (size[0] + 1) * (BC[0] != 0);
	stop[0] = c.n[0] - 1 - (size[1] + 1) * (BC[1] != 0);
	if (BC[2])
	{
		start[1] = 0;
		stop[1] = size[2];
		add();
	}
	if (BC[3])
	{
		start[1] = c.n[1] - 1 - size[3];
		stop[1] = c.n[1] - 1;
		add();
	}
	start[1] = (size[2] + 1) * (BC[2] != 0);
	stop[1] = c.n[1] - 1 - (size[3] + 1) * (BC[3] != 0);
	if (BC[4])
	{
		start[2] = 0;
		stop[2] = size[4];
		add();
	}
	if (BC[5])
	{
		start[2] = c.n[2] - 1 - size[5];
		stop[2] = c.n[2] - 1;
		add();
	}
	return slabs;
}

struct CellKinds
{
	size_t graded, disabled, pec, odd;
};

// The PML grading of one cell: x[a] = kappa_a*dT/(2*EPS0) per axis, the
// same for all three components (BuildExtension's kappa_v or kappa_i), the
// relative material value and the cell's coupling scale.
struct Grading
{
	double x[3];
	double mat;
	double coupling;
};

static Grading rand_grading(Rng& r)
{
	Grading gr;
	// Random coefficients are not a stable scheme by construction: every
	// axis gets some loss and the coupling stays weak, so 300 steps stay
	// finite.
	for (int a = 0; a < 3; ++a)
		gr.x[a] = 0.05 + 0.4 * r.uniform();
	gr.mat = 1.0 + 3.0 * r.uniform();
	gr.coupling = 0.1 * r.uniform();
	return gr;
}

// BuildExtension for one half step of component n of one slab cell: the
// operator's decay/coupling pair (cm, cc) there and the slab's c/cfo/cfn.
static void slab_value(Rng& r, const Grading& gr, unsigned n, float& cm, float& cc, float& c, float& cfo, float& cfn,
					   CellKinds& k)
{
	const double x_n = gr.x[n], x_nP = gr.x[(n + 1) % 3], x_nPP = gr.x[(n + 2) % 3];
	double u = r.uniform();
	if (u < 0.70 || u >= 0.95)
	{
		// graded (the factor 2*EPS0 of BuildExtension cancels in x)
		cm = (float)((1 - x_nP) / (1 + x_nP));
		cc = (float)(gr.coupling / (1 + x_nP));
		c = (float)((1 - x_nPP) / (1 + x_nPP));
		cfn = (float)((1 + x_n) / (1 + x_nPP) / gr.mat);
		cfo = (float)((1 - x_n) / (1 + x_nPP) / gr.mat);
		if (u < 0.70)
			++k.graded;
		else
		{
			// one coefficient subnormal
			float* which[5] = {&cm, &cc, &c, &cfo, &cfn};
			*which[r.below(5)] = subnormal(r, false);
			++k.odd;
		}
	}
	else if (u < 0.85)
	{
		// disabled ("metal"): the slab takes the operator's decay, the
		// operator's becomes 0
		c = rand_decay(r);
		cm = 0;
		cc = (float)gr.coupling;
		cfo = 0;
		cfn = 1;
		++k.disabled;
	}
	else
	{
		// PEC: vv + vi == 0, nothing written into the slab
		cm = cc = c = cfo = cfn = 0;
		++k.pec;
	}
}

// One cell's coefficients of one half step (pool cases).
struct CellSet
{
	float cm[3], cc[3], c[3], cfo[3], cfn[3];
};

static size_t count_diff(const std::vector<float>& a, const std::vector<float>& b, size_t* first)
{
	if (memcmp(&a[0], &b[0], a.size() * sizeof(float)) == 0)
		return 0;
	size_t n = 0;
	for (size_t x = 0; x < a.size(); ++x)
		if (to_bits(a[x]) != to_bits(b[x]))
		{
			if (n == 0)
				*first = x;
			++n;
		}
	return n;
}

static void decode(const gpu_core_grid& g, size_t idx, unsigned* n, unsigned* i, unsigned* j, unsigned* k)
{
	*k = idx % g.nzp;
	idx /= g.nzp;
	*j = idx % g.ny;
	idx /= g.ny;
	*i = idx % g.nx;
	*n = (unsigned)(idx / g.nx);
}

struct State
{
	std::vector<float> volt, curr;
	std::vector<ref_upml_slab> slabs;
};

static bool same(const State& a, const State& b)
{
	if (memcmp(&a.volt[0], &b.volt[0], a.volt.size() * 4) || memcmp(&a.curr[0], &b.curr[0], a.curr.size() * 4))
		return false;
	for (size_t s = 0; s < a.slabs.size(); ++s)
		if (memcmp(&a.slabs[s].volt_flux[0], &b.slabs[s].volt_flux[0], a.slabs[s].volt_flux.size() * 4)
			|| memcmp(&a.slabs[s].curr_flux[0], &b.slabs[s].curr_flux[0], a.slabs[s].curr_flux.size() * 4))
			return false;
	return true;
}

static void ref_run(const gpu_core_grid& g, State& st, const std::vector<float>& vv, const std::vector<float>& vi,
					const std::vector<float>& ii, const std::vector<float>& iv, bool ftz, ref_z_upper zrule,
					bool skip_noncore)
{
	unsigned saved = ref_get_mxcsr();
	ref_set_denormal_mode(ftz);
	ref_step_upml(g, &st.volt[0], &st.curr[0], &vv[0], &vi[0], &ii[0], &iv[0], st.slabs, zrule, skip_noncore);
#ifdef REF_HAVE_MXCSR
	_mm_setcsr(saved);
#else
	(void)saved;
#endif
}

// How a case runs: the UPML path, the coefficient form and the launch shape.
struct Variant
{
	const char* name;
	int coeff;			// 0 arrays, 32 or 16: compressed with that index width
	gpu_core_launch launch;
	int fused;			// 0 split, 1 fused (T=1), 2 fused2 (T=2)
};
static const Variant VARIANTS[] = {
	{"coefficient arrays, default launch", 0, {0, 0}, 0},
	{"coefficient arrays, launch 64x4", 0, {64, 4}, 0},
	{"compressed 32-bit, launch 128x2", 32, {128, 2}, 0},
	{"compressed 16-bit, launch 16x16", 16, {16, 16}, 0},
	{"fused compressed 16-bit", 16, {0, 0}, 1},
	{"fused arrays", 0, {0, 0}, 1},
	{"fused2 compressed 16-bit", 16, {0, 0}, 2},
	{"fused2 arrays", 0, {0, 0}, 2},
};

static void run_case(const Case& cs, unsigned steps, uint64_t seed, bool ftz, const Variant& var)
{
	gpu_core_grid g;
	g.nx = cs.n[0];
	g.ny = cs.n[1];
	g.nz = cs.n[2];
	g.nzp = gpu_core_padded_nz(g.nz, 32);
	const size_t count = gpu_core_array_size(g);
	const size_t bytes = count * sizeof(float);

	State init;
	init.slabs = cut_slabs(cs);
	// the engine sorts the equal-priority UPML extensions into reverse
	// insertion order (stable_sort, then reverse)
	std::vector<ref_upml_slab> sorted(init.slabs.rbegin(), init.slabs.rend());
	init.slabs = sorted;

	static const char* face[6] = {"x-", "x+", "y-", "y+", "z-", "z+"};
	printf("case %s: grid %ux%ux%u (nzp %u), PML", cs.name, g.nx, g.ny, g.nz, g.nzp);
	for (int f = 0; f < 6; ++f)
		if (cs.bc[f])
			printf(" %s:%u", face[f], cs.size[f]);
	printf(", %zu slabs, %u steps, seed %llu\n", init.slabs.size(), steps, (unsigned long long)seed);
	for (size_t s = 0; s < init.slabs.size(); ++s)
	{
		const ref_upml_slab& b = init.slabs[s];
		printf("  slab %zu: [%u,%u,%u] to [%u,%u,%u]\n", s, b.start[0], b.start[1], b.start[2],
			   b.start[0] + b.num[0] - 1, b.start[1] + b.num[1] - 1, b.start[2] + b.num[2] - 1);
	}

	Rng r(seed);
	const float nan = std::numeric_limits<float>::quiet_NaN();
	std::vector<float> vv(count, nan), vi(count, nan), ii(count, nan), iv(count, nan);
	init.volt.assign(count, 0.0f);
	init.curr.assign(count, 0.0f);
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < g.nx; ++i)
			for (unsigned j = 0; j < g.ny; ++j)
				for (unsigned k = 0; k < g.nz; ++k)
				{
					size_t x = gpu_core_index(g, n, i, j, k);
					vv[x] = rand_decay(r);
					vi[x] = rand_coupling(r);
					ii[x] = rand_decay(r);
					iv[x] = rand_coupling(r);
					init.volt[x] = rand_field(r);
					init.curr[x] = rand_field(r);
				}
	CellKinds kinds = {0, 0, 0, 0};
	std::vector<CellSet> pool_v(cs.pool), pool_i(cs.pool);
	for (unsigned p = 0; p < cs.pool; ++p)
	{
		Grading gv = rand_grading(r), gi = rand_grading(r);
		for (unsigned n = 0; n < 3; ++n)
		{
			slab_value(r, gv, n, pool_v[p].cm[n], pool_v[p].cc[n], pool_v[p].c[n], pool_v[p].cfo[n], pool_v[p].cfn[n],
					   kinds);
			slab_value(r, gi, n, pool_i[p].cm[n], pool_i[p].cc[n], pool_i[p].c[n], pool_i[p].cfo[n], pool_i[p].cfn[n],
					   kinds);
		}
	}
	for (size_t s = 0; s < init.slabs.size(); ++s)
	{
		ref_upml_slab& b = init.slabs[s];
		size_t m = (size_t)3 * b.num[0] * b.num[1] * b.num[2];
		b.vv.resize(m);
		b.vvfo.resize(m);
		b.vvfn.resize(m);
		b.ii.resize(m);
		b.iifo.resize(m);
		b.iifn.resize(m);
		b.volt_flux.assign(m, 0.0f);
		b.curr_flux.assign(m, 0.0f);
		for (unsigned li = 0; li < b.num[0]; ++li)
			for (unsigned lj = 0; lj < b.num[1]; ++lj)
				for (unsigned lk = 0; lk < b.num[2]; ++lk)
				{
					if (cs.pool)
					{
						const CellSet& sv = pool_v[r.below(cs.pool)];
						const CellSet& si = pool_i[r.below(cs.pool)];
						for (unsigned n = 0; n < 3; ++n)
						{
							size_t l = b.at(n, li, lj, lk);
							size_t x = gpu_core_index(g, n, li + b.start[0], lj + b.start[1], lk + b.start[2]);
							vv[x] = sv.cm[n];
							vi[x] = sv.cc[n];
							b.vv[l] = sv.c[n];
							b.vvfo[l] = sv.cfo[n];
							b.vvfn[l] = sv.cfn[n];
							ii[x] = si.cm[n];
							iv[x] = si.cc[n];
							b.ii[l] = si.c[n];
							b.iifo[l] = si.cfo[n];
							b.iifn[l] = si.cfn[n];
						}
						continue;
					}
					Grading gv = rand_grading(r), gi = rand_grading(r);
					for (unsigned n = 0; n < 3; ++n)
					{
						size_t l = b.at(n, li, lj, lk);
						size_t x = gpu_core_index(g, n, li + b.start[0], lj + b.start[1], lk + b.start[2]);
						slab_value(r, gv, n, vv[x], vi[x], b.vv[l], b.vvfo[l], b.vvfn[l], kinds);
						slab_value(r, gi, n, ii[x], iv[x], b.ii[l], b.iifo[l], b.iifn[l], kinds);
					}
				}
	}
	printf("  slab values: %zu graded, %zu disabled, %zu PEC, %zu with a subnormal coefficient\n", kinds.graded,
		   kinds.disabled, kinds.pec, kinds.odd);

	size_t free_b = 0, total_b = 0;
	CHECK(gpu_mem_info(&free_b, &total_b), "memory info");

	std::vector<gpu_upml_slab> desc(init.slabs.size());
	for (size_t s = 0; s < init.slabs.size(); ++s)
	{
		const ref_upml_slab& b = init.slabs[s];
		for (int a = 0; a < 3; ++a)
		{
			desc[s].start[a] = b.start[a];
			desc[s].num[a] = b.num[a];
		}
		desc[s].vv = &b.vv[0];
		desc[s].vvfo = &b.vvfo[0];
		desc[s].vvfn = &b.vvfn[0];
		desc[s].ii = &b.ii[0];
		desc[s].iifo = &b.iifo[0];
		desc[s].iifn = &b.iifn[0];
	}
	const bool is_fused = var.fused > 0;
	const bool is_fused2 = var.fused == 2;
	size_t upml_bytes = is_fused ? gpu_upml_bytes_needed_ex((unsigned)desc.size(), desc.data(), true, is_fused2)
								 : gpu_upml_bytes_needed((unsigned)desc.size(), desc.data());
	if ((is_fused ? 8 : 6) * bytes + upml_bytes + ((size_t)256 << 20) > free_b)
	{
		CHECK(false, "case needs %zu MiB, only %zu MiB free", ((is_fused ? 8 : 6) * bytes + upml_bytes) >> 20,
			  free_b >> 20);
		return;
	}

	float *d_volt = 0, *d_curr = 0, *d_volt_alt = 0, *d_curr_alt = 0, *d_vv = 0, *d_vi = 0, *d_ii = 0, *d_iv = 0;
	gpu_stream_t st = 0;
	bool ok = gpu_stream_create(&st) && gpu_malloc((void**)&d_volt, bytes) && gpu_malloc((void**)&d_curr, bytes)
			  && (!is_fused || (gpu_malloc((void**)&d_volt_alt, bytes) && gpu_malloc((void**)&d_curr_alt, bytes)))
			  && gpu_malloc((void**)&d_vv, bytes) && gpu_malloc((void**)&d_vi, bytes)
			  && gpu_malloc((void**)&d_ii, bytes) && gpu_malloc((void**)&d_iv, bytes)
			  && gpu_memcpy_h2d(d_volt, &init.volt[0], bytes, st) && gpu_memcpy_h2d(d_curr, &init.curr[0], bytes, st)
			  && (!is_fused || (gpu_memset(d_volt_alt, 0, bytes, st) && gpu_memset(d_curr_alt, 0, bytes, st)))
			  && gpu_memcpy_h2d(d_vv, &vv[0], bytes, st) && gpu_memcpy_h2d(d_vi, &vi[0], bytes, st)
			  && gpu_memcpy_h2d(d_ii, &ii[0], bytes, st) && gpu_memcpy_h2d(d_iv, &iv[0], bytes, st)
			  && gpu_stream_sync(st);
	CHECK(ok, "allocation/upload");
	gpu_upml* upml = ok ? (is_fused ? gpu_upml_create_ex(g, (unsigned)desc.size(), desc.data(), true, is_fused2, st)
									: gpu_upml_create(g, (unsigned)desc.size(), desc.data(), st))
						: NULL;
	CHECK(upml != NULL, "gpu_upml_create");
	ok = ok && upml;
	if (ok)
	{
		CHECK(gpu_upml_count(upml) == desc.size(), "slab count %u", gpu_upml_count(upml));
		CHECK(gpu_upml_device_bytes(upml) == upml_bytes, "device bytes %zu, expected %zu",
			  gpu_upml_device_bytes(upml), upml_bytes);
		size_t cells = 0;
		for (size_t s = 0; s < desc.size(); ++s)
			cells += (size_t)desc[s].num[0] * desc[s].num[1] * desc[s].num[2];
		const unsigned rv = gpu_upml_rows(upml, 0), ri = gpu_upml_rows(upml, 1);
		printf("  device coefficient table: %u + %u distinct sets for %zu slab cells\n", rv, ri, cells);
		if (cs.pool)
			CHECK(rv > 1 && ri > 1 && rv <= cs.pool && ri <= cs.pool, "pool of %u sets gave %u + %u table rows",
				  cs.pool, rv, ri);
	}

	if (var.launch.bx)
		CHECK(gpu_core_set_launch(var.launch), "launch shape");
	else
		gpu_core_reset_launch();
	const gpu_core_launch L = gpu_core_get_launch(NULL);
	gpu_core_coeff cf = gpu_core_coeff();
	cf.vv = d_vv;
	cf.vi = d_vi;
	cf.ii = d_ii;
	cf.iv = d_iv;
	void* d_idx[2] = {0, 0};
	float* d_tab[2] = {0, 0};
	if (ok && var.coeff)
	{
		ok = ref_upload_compressed(g, &vv[0], &vi[0], &ii[0], &iv[0], var.coeff == 16, st, &cf, d_idx, d_tab);
		CHECK(ok, "table upload");
		printf("  core coefficients: %u + %u rows (row 0 NaN, for the padding)\n", cf.rows[0], cf.rows[1]);
	}
	printf("  %s: launch %ux%u\n", var.name, L.bx, L.by);

	State ref = init, wrong_ftz = init, wrong_edge = init, wrong_zu = init, dev = init;
	unsigned first_bad = 0, ftz_at = 0, edge_at = 0, zu_at = 0;
	size_t bad_total = 0;
	bool edge_matters = false;	// some slab reaches i = nx-1 or j = ny-1
	for (size_t s = 0; s < init.slabs.size(); ++s)
		edge_matters = edge_matters || init.slabs[s].start[0] + init.slabs[s].num[0] == g.nx
					   || init.slabs[s].start[1] + init.slabs[s].num[1] == g.ny;
	int vphase = 0, cphase = 0;
	const unsigned stride_step = is_fused2 ? 2u : 1u;
	for (unsigned step = 1; ok && step <= steps; step += stride_step)
	{
		if (is_fused2)
		{
			ok = gpu_core_step_fused2(g, d_volt, d_volt_alt, d_curr, d_curr_alt, cf, st, upml, vphase, cphase);
			std::swap(d_volt, d_volt_alt);
			std::swap(d_curr, d_curr_alt);
			vphase ^= 1;
			cphase ^= 1;
		}
		else if (is_fused)
		{
			ok = gpu_core_step_fused(g, d_volt, d_volt_alt, d_curr, d_curr_alt, cf, st, upml, vphase, 0);
			std::swap(d_volt, d_volt_alt);
			std::swap(d_curr, d_curr_alt);
			vphase ^= 1;
		}
		else
			ok = gpu_core_update_volt(g, d_volt, d_curr, cf, st, upml)
				 && gpu_core_update_curr(g, d_curr, d_volt, cf, st, upml);
		ok = ok && gpu_memcpy_d2h(&dev.volt[0], d_volt, bytes, st) && gpu_memcpy_d2h(&dev.curr[0], d_curr, bytes, st)
			 && gpu_stream_sync(st);
		for (size_t s = 0; ok && s < dev.slabs.size(); ++s)
			ok = is_fused ? gpu_upml_download_flux_phase(upml, (unsigned)s, vphase, is_fused2 ? cphase : 0,
														 &dev.slabs[s].volt_flux[0], &dev.slabs[s].curr_flux[0], st)
						  : gpu_upml_download_flux(upml, (unsigned)s, &dev.slabs[s].volt_flux[0],
												   &dev.slabs[s].curr_flux[0], st);
		CHECK(ok, "step %u: kernels or read-back", step);
		if (!ok)
			break;

		for (unsigned q = 0; q < stride_step; ++q)
		{
			ref_run(g, ref, vv, vi, ii, iv, ftz, REF_Z_UPPER_ZERO, false);
			ref_run(g, wrong_ftz, vv, vi, ii, iv, !ftz, REF_Z_UPPER_ZERO, false);
			ref_run(g, wrong_edge, vv, vi, ii, iv, ftz, REF_Z_UPPER_ZERO, true);
			ref_run(g, wrong_zu, vv, vi, ii, iv, ftz, REF_Z_UPPER_SKIP, false);
		}

		size_t first = 0, nd;
		const char* what[2] = {"volt", "curr"};
		const std::vector<float>* rf[2] = {&ref.volt, &ref.curr};
		const std::vector<float>* df[2] = {&dev.volt, &dev.curr};
		for (int q = 0; q < 2; ++q)
			if ((nd = count_diff(*rf[q], *df[q], &first)))
			{
				if (!first_bad)
				{
					unsigned n, i, j, k;
					decode(g, first, &n, &i, &j, &k);
					printf("  step %u: %s differs in %zu floats; first (n=%u,i=%u,j=%u,k=%u%s): ref %a, gpu %a\n",
						   step, what[q], nd, n, i, j, k, k >= g.nz ? ", padding" : "", (*rf[q])[first],
						   (*df[q])[first]);
				}
				bad_total += nd;
			}
		for (size_t s = 0; s < ref.slabs.size(); ++s)
		{
			const std::vector<float>* rx[2] = {&ref.slabs[s].volt_flux, &ref.slabs[s].curr_flux};
			const std::vector<float>* dx[2] = {&dev.slabs[s].volt_flux, &dev.slabs[s].curr_flux};
			for (int q = 0; q < 2; ++q)
				if ((nd = count_diff(*rx[q], *dx[q], &first)))
				{
					if (!first_bad)
						printf("  step %u: slab %zu %s flux differs in %zu floats; first at %zu: ref %a, gpu %a\n", step,
							   s, what[q], nd, first, (*rx[q])[first], (*dx[q])[first]);
					bad_total += nd;
				}
		}
		if (bad_total && !first_bad)
			first_bad = step;
		if (!ftz_at && !same(wrong_ftz, dev))
			ftz_at = step;
		if (!edge_at && !same(wrong_edge, dev))
			edge_at = step;
		if (!zu_at && !same(wrong_zu, dev))
			zu_at = step;
	}

	// health of the reference: no overflow, not decayed to nothing, the
	// fluxes in use
	size_t nonfinite = 0, zero = 0, total = 0, flux_nonzero = 0, flux_total = 0;
	float maxabs = 0;
	for (int q = 0; q < 2; ++q)
	{
		const std::vector<float>& a = q ? ref.curr : ref.volt;
		for (unsigned n = 0; n < 3; ++n)
			for (unsigned i = 0; i < g.nx; ++i)
				for (unsigned j = 0; j < g.ny; ++j)
					for (unsigned k = 0; k < g.nz; ++k)
					{
						float v = a[gpu_core_index(g, n, i, j, k)];
						++total;
						if (!std::isfinite(v))
							++nonfinite;
						else
						{
							zero += (v == 0);
							maxabs = std::max(maxabs, std::fabs(v));
						}
					}
	}
	for (size_t s = 0; s < ref.slabs.size(); ++s)
		for (int q = 0; q < 2; ++q)
		{
			const std::vector<float>& a = q ? ref.slabs[s].curr_flux : ref.slabs[s].volt_flux;
			for (size_t x = 0; x < a.size(); ++x)
			{
				++flux_total;
				flux_nonzero += (a[x] != 0);
				if (!std::isfinite(a[x]))
					++nonfinite;
			}
		}
	printf("  after %u steps: fields max|v| %.3g, %zu of %zu zero; fluxes %zu of %zu nonzero\n", steps, maxabs, zero,
		   total, flux_nonzero, flux_total);
	CHECK(nonfinite == 0, "the reference overflowed (%zu non-finite values)", nonfinite);
	CHECK(zero < total / 2, "the fields decayed to mostly zero, a weak test");
	CHECK(flux_nonzero > flux_total / 2, "the fluxes are mostly zero, a weak test");
	if (ok)
	{
		if (first_bad == 0)
			printf("  bitwise IDENTICAL to the reference at all %u steps (fields with padding, fluxes)\n", steps);
		CHECK(first_bad == 0, "GPU differs from the reference from step %u on (%zu floats summed over steps)",
			  first_bad, bad_total);
		printf("  sensitivity: reference with FTZ %s differs from step %u, without UPML on the non-core slab currents "
			   "from step %u%s, with currents only to k < nz-1 from step %u\n", ftz ? "off" : "on", ftz_at, edge_at,
			   edge_matters ? "" : " (no slab reaches them)", zu_at);
		CHECK(ftz_at > 0, "the inputs do not exercise denormal handling");
		CHECK(!edge_matters || edge_at > 0, "the slab currents at i = nx-1 / j = ny-1 are not exercised");
		CHECK(zu_at > 0, "the inputs do not exercise the k = nz-1 current rule");
	}

	gpu_upml_destroy(upml);
	gpu_free(d_volt);
	gpu_free(d_curr);
	gpu_free(d_volt_alt);
	gpu_free(d_curr_alt);
	gpu_free(d_vv);
	gpu_free(d_vi);
	gpu_free(d_ii);
	gpu_free(d_iv);
	for (int h = 0; h < 2; ++h)
	{
		gpu_free(d_idx[h]);
		gpu_free(d_tab[h]);
	}
	gpu_stream_destroy(st);
}

// gpu_upml_create must refuse slabs that overlap or leave the grid.
static void check_validation()
{
	gpu_core_grid g = {20, 20, 20, gpu_core_padded_nz(20, 32)};
	std::vector<float> a((size_t)3 * 9 * 20 * 20, 0.0f);
	gpu_upml_slab s[2];
	for (int n = 0; n < 2; ++n)
	{
		s[n].vv = s[n].vvfo = s[n].vvfn = s[n].ii = s[n].iifo = s[n].iifn = &a[0];
		s[n].start[1] = s[n].start[2] = 0;
		s[n].num[0] = 9;
		s[n].num[1] = s[n].num[2] = 20;
	}
	s[0].start[0] = 0;
	s[1].start[0] = 8;	// overlaps line 8
	gpu_upml* u = gpu_upml_create(g, 2, s, 0);
	CHECK(u == NULL && !gpu_status_ok(), "overlapping slabs are accepted");
	gpu_upml_destroy(u);
	gpu_status_clear();
	s[1].start[0] = 12;	// 12 + 9 > 20
	u = gpu_upml_create(g, 2, s, 0);
	CHECK(u == NULL && !gpu_status_ok(), "a slab leaving the grid is accepted");
	gpu_upml_destroy(u);
	gpu_status_clear();
	s[1].start[0] = 11;
	u = gpu_upml_create(g, 2, s, 0);
	CHECK(u != NULL, "two valid slabs are refused");
	gpu_upml_destroy(u);
	printf("slab validation: overlapping and out-of-grid slabs refused, valid ones accepted\n");

	// Fused step + sparse dirty-H patch-up with a voltage modification inside
	// a UPML slab must match split volt -> modify -> curr bit for bit (both
	// fields and UPML fluxes).
	Case cs = {"patch", {24, 22, 26}, {1, 1, 1, 1, 1, 1}, {4, 4, 4, 4, 4, 4}};
	gpu_core_grid gp = {cs.n[0], cs.n[1], cs.n[2], gpu_core_padded_nz(cs.n[2], 32)};
	const size_t cnt = gpu_core_array_size(gp);
	const size_t b = cnt * sizeof(float);
	Rng r(991122);
	std::vector<float> vv(cnt, 0.0f), vi(cnt, 0.0f), ii(cnt, 0.0f), iv(cnt, 0.0f);
	std::vector<float> v0(cnt, 0.0f), c0(cnt, 0.0f);
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < gp.nx; ++i)
			for (unsigned j = 0; j < gp.ny; ++j)
				for (unsigned k = 0; k < gp.nz; ++k)
				{
					size_t x = gpu_core_index(gp, n, i, j, k);
					vv[x] = rand_decay(r);
					vi[x] = rand_coupling(r);
					ii[x] = rand_decay(r);
					iv[x] = rand_coupling(r);
					v0[x] = rand_field(r);
					c0[x] = rand_field(r);
				}
	std::vector<ref_upml_slab> rslabs = cut_slabs(cs);
	CellKinds kinds = {0, 0, 0, 0};
	std::vector<gpu_upml_slab> dslabs(rslabs.size());
	for (size_t q = 0; q < rslabs.size(); ++q)
	{
		ref_upml_slab& sb = rslabs[q];
		size_t m = (size_t)3 * sb.num[0] * sb.num[1] * sb.num[2];
		sb.vv.resize(m); sb.vvfo.resize(m); sb.vvfn.resize(m);
		sb.ii.resize(m); sb.iifo.resize(m); sb.iifn.resize(m);
		for (unsigned li = 0; li < sb.num[0]; ++li)
			for (unsigned lj = 0; lj < sb.num[1]; ++lj)
				for (unsigned lk = 0; lk < sb.num[2]; ++lk)
				{
					Grading gv = rand_grading(r), gi = rand_grading(r);
					for (unsigned n = 0; n < 3; ++n)
					{
						size_t l = sb.at(n, li, lj, lk);
						size_t x = gpu_core_index(gp, n, li + sb.start[0], lj + sb.start[1], lk + sb.start[2]);
						slab_value(r, gv, n, vv[x], vi[x], sb.vv[l], sb.vvfo[l], sb.vvfn[l], kinds);
						slab_value(r, gi, n, ii[x], iv[x], sb.ii[l], sb.iifo[l], sb.iifn[l], kinds);
					}
				}
		for (int ax = 0; ax < 3; ++ax) { dslabs[q].start[ax] = sb.start[ax]; dslabs[q].num[ax] = sb.num[ax]; }
		dslabs[q].vv = &sb.vv[0]; dslabs[q].vvfo = &sb.vvfo[0]; dslabs[q].vvfn = &sb.vvfn[0];
		dslabs[q].ii = &sb.ii[0]; dslabs[q].iifo = &sb.iifo[0]; dslabs[q].iifn = &sb.iifn[0];
	}
	gpu_stream_t st = 0;
	float *sv = 0, *sc = 0, *fv0 = 0, *fv1 = 0, *fc0 = 0, *fc1 = 0, *dvv = 0, *dvi = 0, *dii = 0, *div = 0;
	bool ok = gpu_stream_create(&st)
			  && gpu_malloc((void**)&sv, b) && gpu_malloc((void**)&sc, b)
			  && gpu_malloc((void**)&fv0, b) && gpu_malloc((void**)&fv1, b)
			  && gpu_malloc((void**)&fc0, b) && gpu_malloc((void**)&fc1, b)
			  && gpu_malloc((void**)&dvv, b) && gpu_malloc((void**)&dvi, b)
			  && gpu_malloc((void**)&dii, b) && gpu_malloc((void**)&div, b)
			  && gpu_memcpy_h2d(sv, &v0[0], b, st) && gpu_memcpy_h2d(sc, &c0[0], b, st)
			  && gpu_memcpy_h2d(fv0, &v0[0], b, st) && gpu_memcpy_h2d(fc0, &c0[0], b, st)
			  && gpu_memset(fv1, 0, b, st) && gpu_memset(fc1, 0, b, st)
			  && gpu_memcpy_h2d(dvv, &vv[0], b, st) && gpu_memcpy_h2d(dvi, &vi[0], b, st)
			  && gpu_memcpy_h2d(dii, &ii[0], b, st) && gpu_memcpy_h2d(div, &iv[0], b, st) && gpu_stream_sync(st);
	gpu_upml* u_sp = ok ? gpu_upml_create(gp, (unsigned)dslabs.size(), dslabs.data(), st) : NULL;
	gpu_upml* u_fu = ok ? gpu_upml_create_ex(gp, (unsigned)dslabs.size(), dslabs.data(), true, true, st) : NULL;
	// Perturb Vz at (2, 10, 12) (inside x-min UPML slab) and Vx at (12, 10, 12) (interior).
	const unsigned dci[6] = {2, 1, 2, 12, 12, 12};
	const unsigned dcj[6] = {10, 10, 9, 10, 9, 10};
	const unsigned dck[6] = {12, 12, 12, 12, 12, 11};
	gpu_dirty_curr* dc = ok ? gpu_dirty_curr_create(6, dci, dcj, dck, st) : NULL;
	CHECK(ok && u_sp && u_fu && dc, "patch-up setup");
	gpu_core_coeff cf = gpu_core_coeff();
	cf.vv = dvv; cf.vi = dvi; cf.ii = dii; cf.iv = div;
	const size_t e1 = gpu_core_index(gp, 2, 2, 10, 12), e2 = gpu_core_index(gp, 0, 12, 10, 12);
	int vp = 0, cp = 0;
	for (unsigned step = 0; ok && step < 15; ++step)
	{
		float p1 = 1.25f + 0.1f * (float)step, p2 = -0.75f - 0.05f * (float)step;
		ok = gpu_core_update_volt(gp, sv, sc, cf, st, u_sp)
			 && gpu_memcpy_h2d(sv + e1, &p1, sizeof(float), st) && gpu_memcpy_h2d(sv + e2, &p2, sizeof(float), st)
			 && gpu_core_update_curr(gp, sc, sv, cf, st, u_sp)
			 && gpu_core_step_fused(gp, fv0, fv1, fc0, fc1, cf, st, u_fu, vp, cp);
		std::swap(fv0, fv1);
		vp ^= 1;
		ok = ok && gpu_memcpy_h2d(fv0 + e1, &p1, sizeof(float), st) && gpu_memcpy_h2d(fv0 + e2, &p2, sizeof(float), st)
			 && gpu_core_patch_curr(gp, dc, fc0, fc1, fv0, cf, st, u_fu, cp);
		std::swap(fc0, fc1);
		cp ^= 1;
	}
	std::vector<float> hsv(cnt), hsc(cnt), hfv(cnt), hfc(cnt);
	ok = ok && gpu_memcpy_d2h(&hsv[0], sv, b, st) && gpu_memcpy_d2h(&hsc[0], sc, b, st)
		 && gpu_memcpy_d2h(&hfv[0], fv0, b, st) && gpu_memcpy_d2h(&hfc[0], fc0, b, st) && gpu_stream_sync(st);
	CHECK(ok, "patch-up run");
	size_t first = 0;
	CHECK(count_diff(hsv, hfv, &first) == 0, "patch-up volt differs at %zu", first);
	CHECK(count_diff(hsc, hfc, &first) == 0, "patch-up curr differs at %zu", first);
	for (size_t q = 0; ok && q < rslabs.size(); ++q)
	{
		size_t m = (size_t)3 * rslabs[q].num[0] * rslabs[q].num[1] * rslabs[q].num[2];
		std::vector<float> svf(m), scf(m), fvf(m), fcf(m);
		ok = gpu_upml_download_flux(u_sp, (unsigned)q, &svf[0], &scf[0], st)
			 && gpu_upml_download_flux_phase(u_fu, (unsigned)q, vp, cp, &fvf[0], &fcf[0], st);
		CHECK(ok && count_diff(svf, fvf, &first) == 0 && count_diff(scf, fcf, &first) == 0,
			  "patch-up slab %zu flux differs", q);
	}
	printf("fused patch-up: bitwise identical to split with UPML curr double-buffering\n");
	gpu_dirty_curr_destroy(dc);
	gpu_upml_destroy(u_sp);
	gpu_upml_destroy(u_fu);
	gpu_free(sv); gpu_free(sc); gpu_free(fv0); gpu_free(fv1); gpu_free(fc0); gpu_free(fc1);
	gpu_free(dvv); gpu_free(dvi); gpu_free(dii); gpu_free(div);
	gpu_stream_destroy(st);
}

int main(int argc, char* argv[])
{
	std::string want = "auto";
	unsigned steps = 300;
	uint64_t seed = 20261003;
	for (int n = 1; n < argc; ++n)
	{
		if (!strcmp(argv[n], "--device") && n + 1 < argc)
			want = argv[++n];
		else if (!strcmp(argv[n], "--steps") && n + 1 < argc)
			steps = strtoul(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--seed") && n + 1 < argc)
			seed = strtoull(argv[++n], NULL, 10);
		else
		{
			fprintf(stderr, "usage: %s [--device N|pci:BB[:DD]|auto] [--steps N] [--seed S]\n", argv[0]);
			return 2;
		}
	}

	printf("backend:      %s\n", gpu_backend_info());
	printf("device flags: %s\n", gpu_device_flags());
	const bool ftz = gpu_built_with_ftz();
	if (!ref_set_denormal_mode(false))
	{
		printf("FAIL: cannot set the host denormal mode on this CPU\n");
		return 1;
	}
	printf("denormals:    flushed (FTZ|DAZ) %s, in the reference and the kernels\n", ftz ? "ON" : "OFF");

	int dev = gpu_test_select_device(want);
	if (dev < 0)
		return 1;

	gpu_fp_semantics fp;
	CHECK(gpu_probe_fp_semantics(&fp), "fp probe kernel");
	CHECK(fp.contract_off, "device code contracts a*b+c into an FMA");
	CHECK(fp.flush_to_zero == ftz, "device FTZ does not match the build setting");

	check_validation();

	std::vector<Case> cases;
	{
		// PML_8 on all six faces: corners in the x slabs, edges in the y slabs
		Case c = {"all6", {37, 29, 45}, {1, 1, 1, 1, 1, 1}, {8, 8, 8, 8, 8, 8}};
		cases.push_back(c);
	}
	{
		// a box barely larger than its PML: y and z slabs two lines wide
		Case c = {"all6_tight", {19, 20, 21}, {1, 1, 1, 1, 1, 1}, {8, 8, 8, 8, 8, 8}};
		cases.push_back(c);
	}
	{
		// uneven sizes, no x-max face (y and z slabs reach i = nx-1)
		Case c = {"uneven", {23, 31, 70}, {1, 0, 1, 1, 0, 1}, {4, 0, 2, 6, 0, 5}};
		cases.push_back(c);
	}
	{
		// z faces only, nz a multiple of the padding
		Case c = {"z_only", {17, 26, 64}, {0, 0, 0, 0, 1, 1}, {0, 0, 0, 0, 3, 7}};
		cases.push_back(c);
	}
	{
		// one face, the x-max one (the slab is all i = nx-1 .. nx-9)
		Case c = {"xmax_only", {30, 12, 33}, {0, 1, 0, 0, 0, 0}, {0, 8, 0, 0, 0, 0}};
		cases.push_back(c);
	}
	{
		// all six faces, each cell one of 5 coefficient sets: the device
		// table has repeated rows, as in a real graded PML
		Case c = {"all6_pooled", {37, 29, 45}, {1, 1, 1, 1, 1, 1}, {8, 8, 8, 8, 8, 8}, 5};
		cases.push_back(c);
	}
	{
		Case c = {"uneven_pooled", {23, 31, 70}, {1, 0, 1, 1, 0, 1}, {4, 0, 2, 6, 0, 5}, 3};
		cases.push_back(c);
	}
	// random faces and sizes
	Rng rc(seed ^ 0xC0FFEE);
	for (int t = 0; t < 4; ++t)
	{
		Case c = {"random", {0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}};
		for (int a = 0; a < 3; ++a)
			c.n[a] = 12 + rc.below(30);
		for (int f = 0; f < 6; ++f)
		{
			c.bc[f] = rc.uniform() < 0.6;
			c.size[f] = c.bc[f] ? 1 + rc.below(8) : 0;
		}
		// Create_UPML accepts size_lo + size_hi = lines - 1, where the two
		// slabs share a line and the slabs between them get a negative
		// width; that breaks the CPU engine too, and the GPU engine refuses
		// it, so it is not a case here
		bool overlap = false;
		for (int a = 0; a < 3; ++a)
			overlap = overlap || (c.bc[2 * a] && c.bc[2 * a + 1] && c.size[2 * a] + c.size[2 * a + 1] + 1 == c.n[a]);
		if (overlap)
		{
			--t;
			continue;
		}
		cases.push_back(c);
	}

	for (size_t n = 0; n < cases.size(); ++n)
		for (size_t v = 0; v < sizeof(VARIANTS) / sizeof(VARIANTS[0]); ++v)
			run_case(cases[n], steps, seed + 101 * n, ftz, VARIANTS[v]);

	CHECK(gpu_device_sync(), "final sync");
	printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
	return g_failures ? 1 : 0;
}
