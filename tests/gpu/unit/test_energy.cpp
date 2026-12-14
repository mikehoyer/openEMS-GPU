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

// Test of the energy reduction (kernels_reduce.cu, gpu_energy_*) against
// ref_energy (the basic engine's CalcFastEnergy loop, a sequential double
// sum of float squares) and ref_energy_long (the same squares in long
// double).
//
//   test_energy [--device N|pci:BB[:DD]|auto] [--seed S] [--max-rel R]
//               [--grid NXxNYxNZ]... [--bench NXxNYxNZ [--max-ms T] [--repeat N]]
//
// Pass, for each grid and fill:
//   - |gpu - ref| <= R*ref and |gpu - long| <= R*long, for E and H (R
//     defaults to 1e-12); a zero reference must give exactly zero;
//   - repeated reductions of the same fields return the same bits.
// Fields hold random values over 40 decades, both signs, zeros and
// subnormals; the cells the CPU loop skips (i=nx-1, j=ny-1, k=nz-1) hold
// 1e15, the padding NaN, so reading either breaks the sums. The 'tiny' fill
// has only values whose squares are subnormal: with ENABLE_FLUSH_TO_ZERO the
// CPU engines flush them, so both sums must be exactly 0.
//
// --bench times gpu_energy_sum (both passes, the copy back and the stream
// sync, i.e. what the engine pays per call) on one large grid and fails if
// the median exceeds --max-ms. It also checks the accuracy there.

#include "gpu_backend.h"
#include "gpu_test_device.h"
#include "ref_fdtd.h"

#include <algorithm>
#include <chrono>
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

static float subnormal(Rng& r, bool neg)
{
	uint32_t b = (uint32_t)(r.next() & 0x7FFFFF);
	if (b == 0)
		b = 1;
	if (neg)
		b |= 0x80000000u;
	float f;
	memcpy(&f, &b, 4);
	return f;
}

enum Fill
{
	FILL_WIDE,	// 10^[-25,15), zeros, subnormals: like a field after a long decay
	FILL_UNIT,	// uniform in (-1,1): the bulk of a running simulation
	FILL_TINY	// |v| in [1e-22, 1e-19.5): every square is subnormal or zero
};

static const char* fill_name(Fill f)
{
	return f == FILL_WIDE ? "wide" : f == FILL_UNIT ? "unit" : "tiny";
}

static float rand_value(Rng& r, Fill fill)
{
	bool neg = r.coin();
	double u = r.uniform();
	if (fill == FILL_UNIT)
		return (float)(neg ? -u : u);
	if (fill == FILL_TINY)
		return (float)((neg ? -1 : 1) * std::pow(10.0, -22.0 + 2.5 * u));
	if (u < 0.05)
		return neg ? -0.0f : 0.0f;
	if (u < 0.10)
		return subnormal(r, neg);
	return (float)((neg ? -1 : 1) * std::pow(10.0, -25.0 + 40.0 * r.uniform()));
}

// Real cells random; the cells the CPU loop skips 1e15; padding NaN.
static void fill_field(std::vector<float>& a, const gpu_core_grid& g, Rng& r, Fill fill)
{
	a.assign(gpu_core_array_size(g), std::numeric_limits<float>::quiet_NaN());
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < g.nx; ++i)
			for (unsigned j = 0; j < g.ny; ++j)
				for (unsigned k = 0; k < g.nz; ++k)
				{
					bool skipped = i + 1 == g.nx || j + 1 == g.ny || k + 1 == g.nz;
					a[gpu_core_index(g, n, i, j, k)] = skipped ? 1e15f : rand_value(r, fill);
				}
}

static uint64_t bits(double d)
{
	uint64_t u;
	memcpy(&u, &d, 8);
	return u;
}

static double rel(double x, long double ref)
{
	if (ref == 0)
		return x == 0 ? 0 : INFINITY;
	return (double)(std::fabs((long double)x - ref) / std::fabs(ref));
}

struct Device
{
	gpu_core_grid g;
	float* volt;
	float* curr;
	gpu_energy_ws* ws;
	gpu_stream_t stream;
	Device() : volt(NULL), curr(NULL), ws(NULL), stream(0) {}
	~Device()
	{
		gpu_energy_destroy(ws);
		gpu_free(volt);
		gpu_free(curr);
		if (stream)
			gpu_stream_destroy(stream);
	}
	bool init(const gpu_core_grid& grid, const std::vector<float>& v, const std::vector<float>& c)
	{
		g = grid;
		size_t bytes = gpu_core_array_size(g) * sizeof(float);
		ws = gpu_energy_create(g);
		return ws && gpu_stream_create(&stream) && gpu_malloc((void**)&volt, bytes)
			   && gpu_malloc((void**)&curr, bytes) && gpu_memcpy_h2d(volt, v.data(), bytes, stream)
			   && gpu_memcpy_h2d(curr, c.data(), bytes, stream) && gpu_stream_sync(stream);
	}
	bool sum(double* e, double* h) { return gpu_energy_sum(ws, volt, curr, e, h, stream); }
};

// Checks one grid and fill; returns the worst relative error seen.
static double check(const gpu_core_grid& g, Fill fill, uint64_t seed, bool ftz, double max_rel, unsigned repeats,
					bool print)
{
	Rng r(seed);
	std::vector<float> volt, curr;
	fill_field(volt, g, r, fill);
	fill_field(curr, g, r, fill);

	double ref_e, ref_h;
	long double long_e, long_h;
	unsigned saved = ref_get_mxcsr();
	ref_set_denormal_mode(ftz);
	ref_energy(g, volt.data(), curr.data(), &ref_e, &ref_h);
	ref_energy_long(g, volt.data(), curr.data(), &long_e, &long_h);
#ifdef REF_HAVE_MXCSR
	_mm_setcsr(saved);
#else
	(void)saved;
#endif

	Device d;
	char label[128];
	snprintf(label, sizeof(label), "%ux%ux%u %s", g.nx, g.ny, g.nz, fill_name(fill));
	if (!d.init(g, volt, curr))
	{
		CHECK(false, "%s: device setup", label);
		return INFINITY;
	}
	double e = 0, h = 0;
	if (!d.sum(&e, &h))
	{
		CHECK(false, "%s: gpu_energy_sum", label);
		return INFINITY;
	}
	unsigned same = 1;
	for (unsigned n = 1; n < repeats; ++n)
	{
		double e2 = -1, h2 = -1;
		bool ok = d.sum(&e2, &h2);
		CHECK(ok, "%s: repeat %u", label, n);
		if (ok && bits(e2) == bits(e) && bits(h2) == bits(h))
			++same;
	}
	CHECK(same == repeats, "%s: only %u of %u reductions returned the same bits", label, same, repeats);

	double r_ref = std::max(rel(e, ref_e), rel(h, ref_h));
	double r_long = std::max(rel(e, long_e), rel(h, long_h));
	double r_cpu = std::max(rel(ref_e, long_e), rel(ref_h, long_h));
	if (print)
		printf("%-22s blocks %4u  E %.17g H %.17g  rel.err vs CPU %.2e, vs long double %.2e (CPU's own %.2e)%s\n",
			   label, gpu_energy_blocks(d.ws), e, h, r_ref, r_long, r_cpu,
			   same == repeats ? ", repeatable" : "");
	CHECK(r_ref <= max_rel, "%s: relative error %.3e vs the CPU sum (E %.17g/%.17g, H %.17g/%.17g)", label, r_ref, e,
		  ref_e, h, ref_h);
	CHECK(r_long <= max_rel, "%s: relative error %.3e vs the long double sum", label, r_long);
	if (fill == FILL_TINY && ftz)
		CHECK(e == 0 && h == 0 && ref_e == 0 && ref_h == 0,
			  "%s: subnormal squares must flush to 0 (gpu %g %g, cpu %g %g)", label, e, h, ref_e, ref_h);
	const bool has_cells = g.nx > 1 && g.ny > 1 && g.nz > 1;
	if (fill == FILL_TINY && !ftz && has_cells)
		CHECK(e > 0 && h > 0, "%s: no-FTZ build, subnormal squares must count", label);
	if (fill != FILL_TINY && has_cells)
		CHECK(e > 0 && h > 0, "%s: zero energy from nonzero fields", label);
	if (!has_cells)
		CHECK(bits(e) == 0 && bits(h) == 0, "%s: a grid without cells must give +0", label);
	return std::max(r_ref, r_long);
}

static double now()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void bench(const gpu_core_grid& g, uint64_t seed, bool ftz, double max_rel, double max_ms, unsigned repeat)
{
	double cells = (double)g.nx * g.ny * g.nz;
	printf("bench %ux%ux%u: %.2f M cells, %.1f MB of fields read per call\n", g.nx, g.ny, g.nz, cells * 1e-6,
		   2.0 * 3 * (g.nx - 1.0) * (g.ny - 1.0) * (g.nz - 1.0) * 4 / 1e6);
	Rng r(seed);
	std::vector<float> volt, curr;
	fill_field(volt, g, r, FILL_UNIT);
	fill_field(curr, g, r, FILL_UNIT);
	double ref_e, ref_h;
	long double long_e, long_h;
	unsigned saved = ref_get_mxcsr();
	ref_set_denormal_mode(ftz);
	ref_energy(g, volt.data(), curr.data(), &ref_e, &ref_h);
	ref_energy_long(g, volt.data(), curr.data(), &long_e, &long_h);
#ifdef REF_HAVE_MXCSR
	_mm_setcsr(saved);
#else
	(void)saved;
#endif

	Device d;
	if (!d.init(g, volt, curr))
	{
		CHECK(false, "bench: device setup (%.0f MB)", 2.0 * gpu_core_array_size(g) * 4 / 1e6);
		return;
	}
	double e0 = 0, h0 = 0;
	for (int w = 0; w < 10; ++w)
		CHECK(d.sum(&e0, &h0), "bench: warm-up");
	std::vector<double> ms;
	unsigned same = 0;
	for (unsigned n = 0; n < repeat; ++n)
	{
		double e, h, t0 = now();
		bool ok = d.sum(&e, &h);
		ms.push_back((now() - t0) * 1e3);
		CHECK(ok, "bench: call %u", n);
		same += ok && bits(e) == bits(e0) && bits(h) == bits(h0);
	}
	std::sort(ms.begin(), ms.end());
	double med = ms[ms.size() / 2];
	double r_ref = std::max(rel(e0, ref_e), rel(h0, ref_h));
	double r_long = std::max(rel(e0, long_e), rel(h0, long_h));
	double r_cpu = std::max(rel(ref_e, long_e), rel(ref_h, long_h));
	printf("bench: %u calls, min %.3f ms, median %.3f ms, max %.3f ms (%.0f GB/s at the median); "
		   "%u of %u bit-identical\n", repeat, ms.front(), med, ms.back(),
		   2.0 * 3 * (g.nx - 1.0) * (g.ny - 1.0) * (g.nz - 1.0) * 4 / (med * 1e-3) / 1e9, same, repeat);
	printf("bench: rel.err vs CPU sum %.2e, vs long double %.2e (CPU's own %.2e)\n", r_ref, r_long, r_cpu);
	CHECK(same == repeat, "bench: results not bit-identical across calls");
	CHECK(r_long <= max_rel, "bench: relative error %.3e vs the long double sum", r_long);
	CHECK(r_ref <= max_rel, "bench: relative error %.3e vs the CPU sum", r_ref);
	if (max_ms > 0)
		CHECK(med <= max_ms, "bench: median %.3f ms > %.3f ms", med, max_ms);
}

static bool parse_grid(const char* s, gpu_core_grid* g)
{
	unsigned a, b, c;
	if (sscanf(s, "%ux%ux%u", &a, &b, &c) != 3 || !a || !b || !c)
		return false;
	g->nx = a;
	g->ny = b;
	g->nz = c;
	g->nzp = gpu_core_padded_nz(c, 32);
	return true;
}

int main(int argc, char* argv[])
{
	std::string want = "auto";
	uint64_t seed = 20261003;
	double max_rel = 1e-12, max_ms = 0;
	unsigned repeat = 100;
	std::vector<gpu_core_grid> grids;
	gpu_core_grid bench_grid;
	bool do_bench = false;
	for (int n = 1; n < argc; ++n)
	{
		gpu_core_grid g;
		if (!strcmp(argv[n], "--device") && n + 1 < argc)
			want = argv[++n];
		else if (!strcmp(argv[n], "--seed") && n + 1 < argc)
			seed = strtoull(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--max-rel") && n + 1 < argc)
			max_rel = atof(argv[++n]);
		else if (!strcmp(argv[n], "--max-ms") && n + 1 < argc)
			max_ms = atof(argv[++n]);
		else if (!strcmp(argv[n], "--repeat") && n + 1 < argc)
			repeat = std::max(1, atoi(argv[++n]));
		else if (!strcmp(argv[n], "--grid") && n + 1 < argc && parse_grid(argv[n + 1], &g))
		{
			grids.push_back(g);
			++n;
		}
		else if (!strcmp(argv[n], "--bench") && n + 1 < argc && parse_grid(argv[n + 1], &bench_grid))
		{
			do_bench = true;
			++n;
		}
		else
		{
			fprintf(stderr, "usage: %s [--device D] [--seed S] [--max-rel R] [--grid NXxNYxNZ]... "
					"[--bench NXxNYxNZ [--max-ms T] [--repeat N]]\n", argv[0]);
			return 2;
		}
	}
	if (grids.empty() && !do_bench)
	{
		// odd sizes, nz below/at/above the 32-float padding, degenerate
		// grids without a cell, and one with more rows than pass-1 threads
		const unsigned def[][3] = {{1, 1, 1}, {2, 2, 2}, {1, 9, 9}, {9, 1, 9}, {9, 9, 1}, {3, 2, 2}, {5, 7, 33},
								   {13, 9, 31}, {17, 23, 32}, {40, 37, 95}, {3, 50, 2}, {130, 70, 6}, {61, 47, 129}};
		for (size_t n = 0; n < sizeof(def) / sizeof(def[0]); ++n)
		{
			gpu_core_grid g;
			g.nx = def[n][0];
			g.ny = def[n][1];
			g.nz = def[n][2];
			g.nzp = gpu_core_padded_nz(g.nz, 32);
			grids.push_back(g);
		}
	}

	printf("backend:      %s\n", gpu_backend_info());
	printf("device flags: %s\n", gpu_device_flags());
	const bool ftz = gpu_built_with_ftz();
	if (!ref_set_denormal_mode(ftz))
	{
		printf("FAIL: cannot set the host denormal mode on this CPU\n");
		return 1;
	}
	ref_set_denormal_mode(false);
	printf("reference: sequential double sum of float squares, MXCSR %s\n", ftz ? "FTZ|DAZ" : "IEEE");
	if (gpu_test_select_device(want) < 0)
		return 1;

	double worst = 0;
	const Fill fills[] = {FILL_WIDE, FILL_UNIT, FILL_TINY};
	for (size_t n = 0; n < grids.size(); ++n)
		for (int f = 0; f < 3; ++f)
			worst = std::max(worst, check(grids[n], fills[f], seed + 7919 * n + f, ftz, max_rel, 5, true));
	if (!grids.empty())
		printf("worst relative error %.2e (limit %.0e)\n", worst, max_rel);

	if (do_bench)
		bench(bench_grid, seed, ftz, max_rel, max_ms, repeat);

	if (g_failures)
	{
		printf("test_energy: %d failure(s)\n", g_failures);
		return 1;
	}
	printf("test_energy: PASS\n");
	return 0;
}
