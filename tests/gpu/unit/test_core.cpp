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

// Bitwise test of the core E/H kernels (kernels_core.cu) against the scalar
// reference ref_fdtd.h.
//
//   test_core [--device N|pci:BB[:DD]|auto] [--steps N] [--seed S]
//             [--grid NXxNYxNZ]...
//
// Every grid runs five times: with rows padded to 32 floats and in the
// engine's layout (gpu_core_padded_nz, unpadded rows), with coefficient
// arrays and compressed (gpu_core_coeff: per half step a table of the
// distinct sets and a 32-bit or 16-bit row index per cell), and with different launch shapes
// (gpu_core_set_launch). Fields and coefficients are random and include
// zeros, subnormals and tiny normals; the compressed runs with a pool draw
// each cell's set from a few thousand, so table rows repeat. The coefficient
// padding k >= nz is NaN (compressed: an all-NaN row), so a kernel that
// touched it would poison the fields. After every full step (voltages, then currents) both device
// arrays, padding included, must equal the reference byte for byte. The reference runs in the denormal mode the kernel library
// was built for (ENABLE_FLUSH_TO_ZERO: MXCSR FTZ|DAZ, as Denormal::Disable
// sets it; otherwise IEEE subnormals).
//
// Three deliberately wrong references run alongside -- the other denormal
// mode, the basic engine's lower-z rule (shift instead of 0), and the basic
// engine's upper-z bound for currents (k < nz-1 instead of engine_sse's
// every k) -- and must end up different from the device. That shows the
// inputs exercise the subnormal handling and both z boundaries, so the
// bitwise pass means something.

#include "gpu_backend.h"
#include "gpu_test_device.h"
#include "ref_fdtd.h"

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

// 2^e * [1,2) for e in [emin, emax]; e < -126 gives a subnormal (or 0 on
// rounding below 2^-149, avoided by emin >= -149).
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

// vv/ii: decay factors, mostly in [0.9,1), with 0, subnormal, exactly 1 and
// small negative entries.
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

// vi/iv: coupling, mostly in [0,0.3) (stable with the decay above), with 0,
// subnormal and tiny entries whose products land in the subnormal range.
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

struct Fields
{
	std::vector<float> volt, curr;
};

static void fill(std::vector<float>& a, const gpu_core_grid& g, Rng& r, float (*gen)(Rng&), float pad)
{
	a.assign(gpu_core_array_size(g), pad);
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < g.nx; ++i)
			for (unsigned j = 0; j < g.ny; ++j)
				for (unsigned k = 0; k < g.nz; ++k)
					a[gpu_core_index(g, n, i, j, k)] = gen(r);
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

// Returns the number of differing floats (bitwise); reports the first one.
static size_t compare(const char* what, const gpu_core_grid& g, const std::vector<float>& ref,
					  const std::vector<float>& dev, unsigned step, bool report)
{
	if (memcmp(&ref[0], &dev[0], ref.size() * sizeof(float)) == 0)
		return 0;
	size_t ndiff = 0, first = 0;
	for (size_t x = 0; x < ref.size(); ++x)
		if (to_bits(ref[x]) != to_bits(dev[x]))
		{
			if (ndiff == 0)
				first = x;
			++ndiff;
		}
	if (report)
	{
		unsigned n, i, j, k;
		decode(g, first, &n, &i, &j, &k);
		printf("  step %u: %s differs in %zu floats; first (n=%u,i=%u,j=%u,k=%u%s): ref %a, gpu %a\n", step, what,
			   ndiff, n, i, j, k, k >= g.nz ? ", padding" : "", ref[first], dev[first]);
	}
	return ndiff;
}

static bool equal_bits(const std::vector<float>& a, const std::vector<float>& b)
{
	return memcmp(&a[0], &b[0], a.size() * sizeof(float)) == 0;
}

static void ref_step(const gpu_core_grid& g, Fields& f, const std::vector<float>& vv, const std::vector<float>& vi,
					 const std::vector<float>& ii, const std::vector<float>& iv, bool ftz, ref_z_lower zrule,
					 ref_z_upper zurule = REF_Z_UPPER_ZERO)
{
	unsigned saved = ref_get_mxcsr();
	ref_set_denormal_mode(ftz);
	ref_update_volt(g, &f.volt[0], &f.curr[0], &vv[0], &vi[0], zrule);
	ref_update_curr(g, &f.curr[0], &f.volt[0], &ii[0], &iv[0], zurule);
#ifdef REF_HAVE_MXCSR
	_mm_setcsr(saved);
#else
	(void)saved;
#endif
}

struct Census
{
	size_t zero, subnormal, nonfinite, total;
	float maxabs;
};

static Census census(const gpu_core_grid& g, const std::vector<float>& a)
{
	Census c = {0, 0, 0, 0, 0};
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < g.nx; ++i)
			for (unsigned j = 0; j < g.ny; ++j)
				for (unsigned k = 0; k < g.nz; ++k)
				{
					float v = a[gpu_core_index(g, n, i, j, k)];
					++c.total;
					if (!std::isfinite(v))
						++c.nonfinite;
					else if (v == 0)
						++c.zero;
					else if (std::fabs(v) < std::numeric_limits<float>::min())
						++c.subnormal;
					if (std::isfinite(v) && std::fabs(v) > c.maxabs)
						c.maxabs = std::fabs(v);
				}
	return c;
}

enum CoeffForm { ARRAYS, IDX32, IDX16 };

// Every cell takes the coefficients of one of the first `pool` cells.
static void pool_coefficients(const gpu_core_grid& g, std::vector<float>* a[4], unsigned pool, Rng& r)
{
	const size_t comp = (size_t)g.nx * g.ny * g.nzp;
	std::vector<size_t> src;
	for (unsigned i = 0; i < g.nx && src.size() < pool; ++i)
		for (unsigned j = 0; j < g.ny && src.size() < pool; ++j)
			for (unsigned k = 0; k < g.nz && src.size() < pool; ++k)
				src.push_back(((size_t)i * g.ny + j) * g.nzp + k);
	std::vector<float> sets(12 * src.size());	// the pool, before cells are overwritten
	for (size_t p = 0; p < src.size(); ++p)
		for (int q = 0; q < 4; ++q)
			for (int n = 0; n < 3; ++n)
				sets[12 * p + 3 * q + n] = (*a[q])[n * comp + src[p]];
	for (unsigned i = 0; i < g.nx; ++i)
		for (unsigned j = 0; j < g.ny; ++j)
			for (unsigned k = 0; k < g.nz; ++k)
			{
				const size_t c = ((size_t)i * g.ny + j) * g.nzp + k;
				const size_t p = r.next() % src.size();
				for (int q = 0; q < 4; ++q)
					for (int n = 0; n < 3; ++n)
						(*a[q])[n * comp + c] = sets[12 * p + 3 * q + n];
			}
}

static void run_grid(unsigned nx, unsigned ny, unsigned nz, unsigned pad, unsigned steps, uint64_t seed, bool ftz,
					 CoeffForm form = ARRAYS, unsigned pool = 0, gpu_core_launch launch = gpu_core_launch(),
					 int fused_mode = 0)
{
	const bool fused = (fused_mode > 0);
	const bool fused2 = (fused_mode == 2);
	gpu_core_grid g;
	g.nx = nx;
	g.ny = ny;
	g.nz = nz;
	g.nzp = gpu_core_padded_nz(nz, pad);
	const size_t count = gpu_core_array_size(g);
	const size_t bytes = count * sizeof(float);
	if (launch.bx)
		CHECK(gpu_core_set_launch(launch), "launch shape %ux%u", launch.bx, launch.by);
	else
		gpu_core_reset_launch();
	const gpu_core_launch L = gpu_core_get_launch(NULL);
	static const char* form_name[3] = {"coefficient arrays", "compressed, 32-bit index", "compressed, 16-bit index"};
	printf("grid %ux%ux%u (nzp %u), %u steps, seed %llu, %s%s%s, launch %ux%u\n", nx, ny, nz, g.nzp, steps,
		   (unsigned long long)seed, form_name[form], pool ? ", pooled" : "",
		   fused2 ? ", fused2" : (fused ? ", fused" : ""), L.bx, L.by);

	size_t free_b = 0, total_b = 0;
	CHECK(gpu_mem_info(&free_b, &total_b), "memory info");
	if ((fused ? 8 : 6) * bytes + ((size_t)256 << 20) > free_b)
	{
		CHECK(false, "grid needs %zu MiB, only %zu MiB free", (fused ? 8 : 6) * bytes >> 20, free_b >> 20);
		return;
	}

	Rng r(seed);
	const float nan = std::numeric_limits<float>::quiet_NaN();
	std::vector<float> vv, vi, ii, iv;
	Fields init;
	fill(init.volt, g, r, rand_field, 0.0f);
	fill(init.curr, g, r, rand_field, 0.0f);
	fill(vv, g, r, rand_decay, nan);
	fill(vi, g, r, rand_coupling, nan);
	fill(ii, g, r, rand_decay, nan);
	fill(iv, g, r, rand_coupling, nan);
	std::vector<float>* arrs[4] = {&vv, &vi, &ii, &iv};
	if (pool)
		pool_coefficients(g, arrs, pool, r);
	float *d_volt = 0, *d_curr = 0, *d_volt_alt = 0, *d_curr_alt = 0, *d_vv = 0, *d_vi = 0, *d_ii = 0, *d_iv = 0;
	gpu_stream_t s = 0;
	bool ok = gpu_stream_create(&s) && gpu_malloc((void**)&d_volt, bytes) && gpu_malloc((void**)&d_curr, bytes)
			  && (!fused || (gpu_malloc((void**)&d_volt_alt, bytes) && gpu_malloc((void**)&d_curr_alt, bytes)))
			  && gpu_malloc((void**)&d_vv, bytes) && gpu_malloc((void**)&d_vi, bytes)
			  && gpu_malloc((void**)&d_ii, bytes) && gpu_malloc((void**)&d_iv, bytes)
			  && gpu_memcpy_h2d(d_volt, &init.volt[0], bytes, s) && gpu_memcpy_h2d(d_curr, &init.curr[0], bytes, s)
			  && (!fused || (gpu_memset(d_volt_alt, 0, bytes, s) && gpu_memset(d_curr_alt, 0, bytes, s)))
			  && gpu_memcpy_h2d(d_vv, &vv[0], bytes, s) && gpu_memcpy_h2d(d_vi, &vi[0], bytes, s)
			  && gpu_memcpy_h2d(d_ii, &ii[0], bytes, s) && gpu_memcpy_h2d(d_iv, &iv[0], bytes, s)
			  && gpu_stream_sync(s);
	CHECK(ok, "allocation/upload");
	gpu_core_coeff cf = gpu_core_coeff();
	void* d_idx[2] = {0, 0};
	float* d_tab[2] = {0, 0};
	if (ok && form != ARRAYS)
	{
		ok = ref_upload_compressed(g, &vv[0], &vi[0], &ii[0], &iv[0], form == IDX16, s, &cf, d_idx, d_tab);
		CHECK(ok, "table upload");
		printf("  tables: %u + %u rows (row 0 NaN, for the padding) for %zu cells\n", cf.rows[0], cf.rows[1],
			   (size_t)nx * ny * nz);
		// the arrays must not be read: hand the kernels none
		gpu_free(d_vv);
		gpu_free(d_vi);
		gpu_free(d_ii);
		gpu_free(d_iv);
		d_vv = d_vi = d_ii = d_iv = 0;
	}
	else
	{
		cf.vv = d_vv;
		cf.vi = d_vi;
		cf.ii = d_ii;
		cf.iv = d_iv;
	}

	Fields ref = init, wrong_ftz = init, wrong_z = init, wrong_zu = init, dev = init;
	unsigned first_bad = 0;
	size_t bad_volt = 0, bad_curr = 0;
	unsigned ftz_differs_at = 0, z_differs_at = 0, zu_differs_at = 0;
	size_t ref_subnormal_steps = 0;
	for (unsigned step = 1; ok && step <= steps; step += (fused2 ? 2 : 1))
	{
		if (fused2)
		{
			ok = gpu_core_step_fused2(g, d_volt, d_volt_alt, d_curr, d_curr_alt, cf, s);
			std::swap(d_volt, d_volt_alt);
			std::swap(d_curr, d_curr_alt);
		}
		else if (fused)
		{
			ok = gpu_core_step_fused(g, d_volt, d_volt_alt, d_curr, d_curr_alt, cf, s);
			std::swap(d_volt, d_volt_alt);
			std::swap(d_curr, d_curr_alt);
		}
		else
			ok = gpu_core_update_volt(g, d_volt, d_curr, cf, s) && gpu_core_update_curr(g, d_curr, d_volt, cf, s);
		ok = ok && gpu_memcpy_d2h(&dev.volt[0], d_volt, bytes, s) && gpu_memcpy_d2h(&dev.curr[0], d_curr, bytes, s)
			 && gpu_stream_sync(s);
		CHECK(ok, "step %u: kernels or read-back", step);
		if (!ok)
			break;

		const unsigned nsub = fused2 ? 2u : 1u;
		for (unsigned q = 0; q < nsub; ++q)
		{
			ref_step(g, ref, vv, vi, ii, iv, ftz, REF_Z_LOWER_ZERO);
			ref_step(g, wrong_ftz, vv, vi, ii, iv, !ftz, REF_Z_LOWER_ZERO);
			ref_step(g, wrong_z, vv, vi, ii, iv, ftz, REF_Z_LOWER_SHIFT);
			ref_step(g, wrong_zu, vv, vi, ii, iv, ftz, REF_Z_LOWER_ZERO, REF_Z_UPPER_SKIP);
		}

		bool report = (first_bad == 0);
		size_t dv = compare("volt", g, ref.volt, dev.volt, step, report);
		size_t dc = compare("curr", g, ref.curr, dev.curr, step, report);
		if ((dv || dc) && first_bad == 0)
			first_bad = step;
		bad_volt += dv;
		bad_curr += dc;

		if (!ftz_differs_at && !(equal_bits(wrong_ftz.volt, dev.volt) && equal_bits(wrong_ftz.curr, dev.curr)))
			ftz_differs_at = step;
		if (!z_differs_at && !(equal_bits(wrong_z.volt, dev.volt) && equal_bits(wrong_z.curr, dev.curr)))
			z_differs_at = step;
		if (!zu_differs_at && !(equal_bits(wrong_zu.volt, dev.volt) && equal_bits(wrong_zu.curr, dev.curr)))
			zu_differs_at = step;
		Census cn = census(g, ftz ? wrong_ftz.volt : ref.volt);
		if (cn.subnormal)
			++ref_subnormal_steps;
	}

	Census cv = census(g, ref.volt), cc = census(g, ref.curr);
	printf("  after %u steps: volt max|v| %.3g, %zu zero, %zu subnormal; curr max|i| %.3g, %zu zero, %zu subnormal "
		   "(of %zu each)\n", steps, cv.maxabs, cv.zero, cv.subnormal, cc.maxabs, cc.zero, cc.subnormal, cv.total);
	printf("  no-FTZ reference held subnormal voltages after %zu of %u steps\n", ref_subnormal_steps, steps);
	CHECK(cv.nonfinite == 0 && cc.nonfinite == 0, "the reference overflowed (%zu/%zu non-finite)", cv.nonfinite,
		  cc.nonfinite);
	CHECK(cv.zero < cv.total / 2 && cc.zero < cc.total / 2, "the fields decayed to mostly zero, a weak test");
	if (ok)
	{
		if (first_bad == 0)
			printf("  bitwise IDENTICAL to the reference at all %u steps (padding included)\n", steps);
		CHECK(first_bad == 0, "GPU differs from the reference from step %u on (%zu volt, %zu curr floats summed "
			  "over steps)", first_bad, bad_volt, bad_curr);
		printf("  sensitivity: reference with FTZ %s differs from step %u, with the lower-z shift rule from step %u, "
			   "with currents only to k < nz-1 from step %u\n", ftz ? "off" : "on", ftz_differs_at, z_differs_at,
			   zu_differs_at);
		CHECK(ftz_differs_at > 0, "the inputs do not exercise denormal handling");
		CHECK(z_differs_at > 0, "the inputs do not exercise the k=0 boundary rule");
		CHECK(zu_differs_at > 0, "the inputs do not exercise the k=nz-1 current rule");
	}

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
	gpu_stream_destroy(s);
}

int main(int argc, char* argv[])
{
	std::string want = "auto";
	unsigned steps = 200;
	uint64_t seed = 20261003;
	std::vector<unsigned> grids;
	for (int n = 1; n < argc; ++n)
	{
		unsigned a, b, c;
		if (!strcmp(argv[n], "--device") && n + 1 < argc)
			want = argv[++n];
		else if (!strcmp(argv[n], "--steps") && n + 1 < argc)
			steps = strtoul(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--seed") && n + 1 < argc)
			seed = strtoull(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--grid") && n + 1 < argc && sscanf(argv[n + 1], "%ux%ux%u", &a, &b, &c) == 3)
		{
			grids.push_back(a);
			grids.push_back(b);
			grids.push_back(c);
			++n;
		}
		else
		{
			fprintf(stderr, "usage: %s [--device N|pci:BB[:DD]|auto] [--steps N] [--seed S] [--grid NXxNYxNZ]...\n",
					argv[0]);
			return 2;
		}
	}
	if (grids.empty())
	{
		const unsigned def[] = {17, 13, 37, 31, 7, 190, 64, 64, 64};
		grids.assign(def, def + 9);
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

	for (size_t n = 0; n + 2 < grids.size(); n += 3)
	{
		const unsigned* gr = &grids[n];
		gpu_core_launch wide = {128, 2}, odd = {16, 4}, thin = {256, 1};
		run_grid(gr[0], gr[1], gr[2], 32, steps, seed + n, ftz);
		run_grid(gr[0], gr[1], gr[2], GPU_CORE_ZPAD, steps, seed + n, ftz);
		run_grid(gr[0], gr[1], gr[2], GPU_CORE_ZPAD, steps, seed + n, ftz, IDX32, 0, wide);
		run_grid(gr[0], gr[1], gr[2], GPU_CORE_ZPAD, steps, seed + n, ftz, IDX16, 3000, odd);
		run_grid(gr[0], gr[1], gr[2], 32, steps, seed + n, ftz, IDX32, 3000, thin);
		run_grid(gr[0], gr[1], gr[2], GPU_CORE_ZPAD, steps, seed + n, ftz, ARRAYS, 0, odd, 1);
		run_grid(gr[0], gr[1], gr[2], GPU_CORE_ZPAD, steps, seed + n, ftz, IDX16, 3000, odd, 1);
		run_grid(gr[0], gr[1], gr[2], 32, steps, seed + n, ftz, IDX32, 3000, thin, 1);
		run_grid(gr[0], gr[1], gr[2], GPU_CORE_ZPAD, steps, seed + n, ftz, ARRAYS, 0, odd, 2);
		run_grid(gr[0], gr[1], gr[2], GPU_CORE_ZPAD, steps, seed + n, ftz, IDX16, 3000, odd, 2);
		run_grid(gr[0], gr[1], gr[2], 32, steps, seed + n, ftz, IDX32, 3000, thin, 2);
	}

	CHECK(gpu_device_sync(), "final sync");
	printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
	return g_failures ? 1 : 0;
}
