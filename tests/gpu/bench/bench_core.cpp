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

// Throughput of the core E/H kernels (kernels_core.cu) alone, no extensions.
//
//   bench_core [--device N|pci:BB[:DD]|auto] [--grid NXxNYxNZ] [--steps N]
//              [--repeat N] [--min-gbps X] [--pml N [--pml-axes xyz]]
//              [--launch BXxBY | --sweep] [--table ROWS [--order linear|random]]
//              [--stream]
//
// Reports cell updates per second (cells = nx*ny*nz per full step) and the
// effective bandwidth at the compulsory 120 bytes per cell-step: per half
// step, 3 field components read and written, 2x3 coefficients and 3
// components of the other field read, all float. Neighbour reads are assumed
// to hit the cache. Exit code 1 if the best run is below --min-gbps.
//
// --pml N adds a PML_N on all six faces, cut into slabs as
// Operator_Ext_UPML::Create_UPML cuts them (N+1 lines each), with graded
// coefficients that depend on the depth into the PML along each axis, so
// the compressed table has about as many rows as a real model's. The fused
// UPML adds, per slab cell and step, the flux read and write (2 x 24 B) and
// the row index (2 x 4 B): 56 B, counted in the effective bandwidth.
// --pml-axes limits the PML to some axes.
//
// --launch sets the core kernels' launch shape (gpu_core_launch: blocks of
// BX x BY threads). --sweep times the full step for a list of shapes first,
// prints them, and measures with the fastest; run it with --pml 8 and
// --table on a 12 M-cell grid to choose a table entry.
//
// --table ROWS runs the compressed coefficients (gpu_core_coeff) with
// tables of ROWS random sets per half step, 16-bit indices up to 65536
// rows: a cell-step then moves 2 x (36 + 2 or 4) bytes in the core. --order says which row
// a cell takes: linear (cell number mod ROWS, neighbours on neighbouring
// rows, the best case for the cache) or random (the worst case).
//
// --stream also times a plain stream kernel with the core's traffic and no
// neighbours (gpu_bench_stream: v = v*a + b*c over 3 components, both half
// steps): the bandwidth this device sustains for that access mix, the
// roofline to hold the core against.

#include "gpu_backend.h"
#include "../unit/gpu_test_device.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <stdint.h>

static double now()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint64_t splitmix64(uint64_t& x)
{
	uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
	return z ^ (z >> 31);
}

// Uniform in [lo, hi) over the real cells, 0 in the padding.
static void fill(std::vector<float>& a, const gpu_core_grid& g, uint64_t seed, float lo, float hi)
{
	a.assign(gpu_core_array_size(g), 0.0f);
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < g.nx; ++i)
			for (unsigned j = 0; j < g.ny; ++j)
				for (unsigned k = 0; k < g.nz; ++k)
					a[gpu_core_index(g, n, i, j, k)] = lo + (hi - lo) * (float)((splitmix64(seed) >> 40) * (1.0 / 16777216.0));
}

// Depth of line p into a PML of n lines on the lower and upper face, 0
// outside: 1..N+1 towards the boundary.
static unsigned pml_depth(unsigned p, unsigned n, unsigned N)
{
	if (p <= N)
		return N + 1 - p;
	if (p >= n - 1 - N)
		return p - (n - 2 - N);
	return 0;
}

// Uniform in [0, 1) from a key.
static float hash01(uint64_t key)
{
	return (float)((splitmix64(key) >> 40) * (1.0 / 16777216.0));
}

// The slabs of a PML_N on the faces of the given axes, in Create_UPML's
// order and boxes: x slabs over the whole y-z plane, y slabs between them,
// z slabs in the rest. Coefficients per cell from (depth x, depth y, depth
// z, component), so cells at the same depths share a table row. store keeps
// the arrays.
static std::vector<gpu_upml_slab> pml_slabs(const gpu_core_grid& g, unsigned N, const std::string& axes,
											std::vector<std::vector<float> >& store)
{
	const unsigned n[3] = {g.nx, g.ny, g.nz};
	unsigned lo[3] = {0, 0, 0}, hi[3] = {g.nx - 1, g.ny - 1, g.nz - 1};
	std::vector<gpu_upml_slab> slabs;
	store.clear();
	store.reserve(6 * 6);
	for (int a = 0; a < 3; ++a)
	{
		if (axes.find("xyz"[a]) == std::string::npos)
			continue;
		for (int side = 0; side < 2; ++side)
		{
			unsigned s0[3] = {lo[0], lo[1], lo[2]}, s1[3] = {hi[0], hi[1], hi[2]};
			s0[a] = side ? n[a] - 1 - N : 0;
			s1[a] = side ? n[a] - 1 : N;
			gpu_upml_slab sl;
			for (int b = 0; b < 3; ++b)
			{
				sl.start[b] = s0[b];
				sl.num[b] = s1[b] - s0[b] + 1;
			}
			const size_t cells = (size_t)sl.num[0] * sl.num[1] * sl.num[2];
			const float* p[6];
			for (int q = 0; q < 6; ++q)	// vv vvfo vvfn ii iifo iifn
			{
				store.push_back(std::vector<float>(3 * cells));
				std::vector<float>& v = store.back();
				size_t l = 0;
				for (unsigned i = 0; i < sl.num[0]; ++i)
					for (unsigned j = 0; j < sl.num[1]; ++j)
						for (unsigned k = 0; k < sl.num[2]; ++k, ++l)
						{
							const uint64_t d = pml_depth(s0[0] + i, g.nx, N) | (uint64_t)pml_depth(s0[1] + j, g.ny, N) << 16
											   | (uint64_t)pml_depth(s0[2] + k, g.nz, N) << 32;
							for (unsigned c = 0; c < 3; ++c)
							{
								const float u = hash01(d * 31 + c * 7 + q + 1);
								// c in [0.5, 0.9]; fo, fn in [0, 0.1]
								v[c * cells + l] = (q % 3 == 0) ? 0.5f + 0.4f * u : 0.1f * u;
							}
						}
				p[q] = &v[0];
			}
			sl.vv = p[0];
			sl.vvfo = p[1];
			sl.vvfn = p[2];
			sl.ii = p[3];
			sl.iifo = p[4];
			sl.iifn = p[5];
			slabs.push_back(sl);
		}
		lo[a] = N + 1;
		hi[a] = n[a] - 2 - N;
	}
	return slabs;
}

int main(int argc, char* argv[])
{
	std::string want = "auto";
	unsigned nx = 256, ny = 256, nz = 192, steps = 500, repeat = 5, pml = 0;
	bool use_pml = false;
	std::string axes = "xyz";
	bool sweep = false, stream = false, fused = false, fused2 = false;
	gpu_core_launch launch = {0, 0};
	unsigned long table = 0;
	std::string order = "linear";
	double min_gbps = 0;
	for (int n = 1; n < argc; ++n)
	{
		if (!strcmp(argv[n], "--device") && n + 1 < argc)
			want = argv[++n];
		else if (!strcmp(argv[n], "--grid") && n + 1 < argc && sscanf(argv[n + 1], "%ux%ux%u", &nx, &ny, &nz) == 3)
			++n;
		else if (!strcmp(argv[n], "--steps") && n + 1 < argc)
			steps = strtoul(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--repeat") && n + 1 < argc)
			repeat = strtoul(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--min-gbps") && n + 1 < argc)
			min_gbps = strtod(argv[++n], NULL);
		else if (!strcmp(argv[n], "--pml") && n + 1 < argc)
		{
			pml = strtoul(argv[++n], NULL, 10);
			use_pml = true;
		}
		else if (!strcmp(argv[n], "--launch") && n + 1 < argc
				 && sscanf(argv[n + 1], "%ux%u", &launch.bx, &launch.by) == 2 && gpu_core_launch_valid(launch))
			++n;
		else if (!strcmp(argv[n], "--sweep"))
			sweep = true;
		else if (!strcmp(argv[n], "--stream"))
			stream = true;
		else if (!strcmp(argv[n], "--fused"))
			fused = true;
		else if (!strcmp(argv[n], "--fused2"))
			fused2 = true;
		else if (!strcmp(argv[n], "--table") && n + 1 < argc)
			table = strtoul(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--order") && n + 1 < argc
				 && (!strcmp(argv[n + 1], "linear") || !strcmp(argv[n + 1], "random")))
			order = argv[++n];
		else if (!strcmp(argv[n], "--pml-axes") && n + 1 < argc)
			axes = argv[++n];
		else
		{
			fprintf(stderr, "usage: %s [--device N|pci:BB[:DD]|auto] [--grid NXxNYxNZ] [--steps N] [--repeat N] "
					"[--min-gbps X] [--pml N [--pml-axes xyz]] [--launch BXxBY | --sweep] "
					"[--table ROWS [--order linear|random]] [--stream]\n", argv[0]);
			return 2;
		}
	}
	if (steps < 1 || repeat < 1)
		return 2;

	printf("backend:      %s\n", gpu_backend_info());
	printf("device flags: %s\n", gpu_device_flags());
	if (gpu_test_select_device(want) < 0)
		return 1;

	gpu_core_grid g;
	g.nx = nx;
	g.ny = ny;
	g.nz = nz;
	g.nzp = gpu_core_padded_nz(nz);
	const size_t bytes = gpu_core_array_size(g) * sizeof(float);
	const double cells = (double)nx * ny * nz;
	printf("grid %ux%ux%u (nzp %u): %.2f Mcells, 6 arrays of %.1f MiB\n", nx, ny, nz, g.nzp, cells / 1e6,
		   bytes / 1048576.0);

	size_t free_b = 0, total_b = 0;
	if (!gpu_mem_info(&free_b, &total_b) || 6 * bytes + ((size_t)512 << 20) > free_b)
	{
		printf("FAIL: needs %zu MiB, %zu MiB free\n", 6 * bytes >> 20, free_b >> 20);
		return 1;
	}

	gpu_upml* upml = NULL;
	double pml_cells = 0;
	std::vector<std::vector<float> > store;
	if (use_pml)
	{
		if (2 * (pml + 1) >= nx || 2 * (pml + 1) >= ny || 2 * (pml + 1) >= nz)
		{
			printf("FAIL: --pml %u does not fit the grid\n", pml);
			return 2;
		}
		std::vector<gpu_upml_slab> slabs = pml_slabs(g, pml, axes, store);
		for (size_t s = 0; s < slabs.size(); ++s)
			pml_cells += (double)slabs[s].num[0] * slabs[s].num[1] * slabs[s].num[2];
		const size_t ub = gpu_upml_bytes_needed_ex((unsigned)slabs.size(), slabs.data(), fused || fused2, fused2);
		if (6 * bytes + ub + ((size_t)512 << 20) > free_b)
		{
			printf("FAIL: needs %zu MiB, %zu MiB free\n", (6 * bytes + ub) >> 20, free_b >> 20);
			return 1;
		}
		upml = gpu_upml_create_ex(g, (unsigned)slabs.size(), slabs.data(), fused || fused2, fused2, 0);
		if (!upml)
		{
			printf("FAIL: gpu_upml_create: %s\n", gpu_status_message());
			return 1;
		}
		store.clear();
		printf("PML_%u: %zu slabs, %.2f Mcells (%.1f%%), table rows %u + %u, %.1f MiB on the device\n", pml,
			   slabs.size(), pml_cells / 1e6, 100 * pml_cells / cells, gpu_upml_rows(upml, 0), gpu_upml_rows(upml, 1),
			   gpu_upml_device_bytes(upml) / 1048576.0);
	}

	// A stable lossy system, so the fields stay finite over any run length.
	std::vector<float> h;
	float* d[6] = {0, 0, 0, 0, 0, 0};	// volt, curr, vv, vi, ii, iv
	const float lo[6] = {-1, -1, 0.95f, 0, 0.95f, 0};
	const float hi[6] = {1, 1, 1, 0.3f, 1, 0.3f};
	gpu_stream_t s = 0;
	bool ok = gpu_stream_create(&s);
	for (int a = 0; ok && a < 6; ++a)
	{
		fill(h, g, 1000 + a, lo[a], hi[a]);
		ok = gpu_malloc((void**)&d[a], bytes) && gpu_memcpy_h2d(d[a], &h[0], bytes, s) && gpu_stream_sync(s);
	}
	gpu_core_coeff cf = gpu_core_coeff();
	cf.vv = d[2];
	cf.vi = d[3];
	cf.ii = d[4];
	cf.iv = d[5];
	void* d_idx[2] = {0, 0};
	float* d_tab[2] = {0, 0};
	const bool idx16 = table > 0 && table <= 65536;
	if (ok && table)
	{
		for (int a = 2; a < 6; ++a)
		{
			gpu_free(d[a]);
			d[a] = 0;
		}
		cf = gpu_core_coeff();
		uint64_t seed = 77;
		const size_t ncell = gpu_core_array_size(g) / 3;
		for (int hs = 0; ok && hs < 2; ++hs)
		{
			std::vector<float> rows(6 * table);
			for (size_t r = 0; r < table; ++r)
				for (int q = 0; q < 2; ++q)
					for (int n = 0; n < 3; ++n)
					{
						const float u = (float)((splitmix64(seed) >> 40) * (1.0 / 16777216.0));
						const int a = 2 + 2 * hs + q;	// vv vi ii iv
						rows[6 * r + 3 * q + n] = lo[a] + (hi[a] - lo[a]) * u;
					}
			std::vector<unsigned> idx(ncell);
			for (size_t c = 0; c < ncell; ++c)
				idx[c] = (unsigned)(order == "random" ? splitmix64(seed) % table : c % table);
			std::vector<unsigned short> i16(idx16 ? ncell : 0);
			for (size_t c = 0; c < i16.size(); ++c)
				i16[c] = (unsigned short)idx[c];
			const size_t ib = idx16 ? ncell * sizeof(unsigned short) : ncell * sizeof(unsigned);
			ok = gpu_malloc(&d_idx[hs], ib) && gpu_malloc((void**)&d_tab[hs], rows.size() * sizeof(float))
				 && gpu_memcpy_h2d(d_idx[hs], idx16 ? (const void*)&i16[0] : (const void*)&idx[0], ib, s)
				 && gpu_memcpy_h2d(d_tab[hs], &rows[0], rows.size() * sizeof(float), s) && gpu_stream_sync(s);
			cf.idx[hs] = d_idx[hs];
			cf.idx16[hs] = idx16;
			cf.tab[hs] = d_tab[hs];
			cf.rows[hs] = (unsigned)table;
		}
		printf("compressed coefficients: %lu rows per half step (%.1f MiB each), %s order, %d-bit indices\n", table,
			   table * 24 / 1048576.0, order.c_str(), idx16 ? 16 : 32);
	}
	if (!ok)
	{
		printf("FAIL: allocation/upload: %s\n", gpu_status_message());
		return 1;
	}

	if (stream)
	{
		// v = v*a + b*c on 3 components of whole arrays, twice per step:
		// 4 reads and 1 write of 12 bytes per cell and half step
		float* w[4] = {0, 0, 0, 0};
		for (int a = 0; ok && a < 4; ++a)
			ok = gpu_malloc((void**)&w[a], bytes) && gpu_memset(w[a], 0, bytes, s);
		double bs = 1e30;
		for (unsigned r = 0; ok && r <= repeat; ++r)
		{
			double t0 = now();
			for (unsigned n = 0; ok && n < steps; ++n)
				ok = gpu_bench_stream(gpu_core_array_size(g), w[0], w[1], w[2], w[3], s)
					 && gpu_bench_stream(gpu_core_array_size(g), w[3], w[2], w[1], w[0], s);
			ok = ok && gpu_stream_sync(s);
			if (r > 0)
				bs = std::min(bs, (now() - t0) / steps);
		}
		for (int a = 0; a < 4; ++a)
			gpu_free(w[a]);
		if (ok)
			printf("stream     best %8.3f ms  %6.2f Gcell/s-equivalent  %6.1f GB/s (120 B per cell-step, no "
				   "neighbours)\n", bs * 1e3, cells / bs / 1e9, cells * 120 / bs / 1e9);
	}

	if (ok && (fused || fused2))
	{
		float* d_v_alt = 0;
		float* d_c_alt = 0;
		ok = gpu_malloc((void**)&d_v_alt, bytes) && gpu_malloc((void**)&d_c_alt, bytes)
			 && gpu_memcpy_d2d(d_v_alt, d[0], bytes, s) && gpu_memcpy_d2d(d_c_alt, d[1], bytes, s)
			 && gpu_stream_sync(s);
		double best_f = 1e30;
		std::vector<double> fruns;
		int vp = 0, cp = 0;
		const unsigned calls = fused2 ? (steps + 1) / 2 : steps;
		const unsigned eff_steps = fused2 ? calls * 2 : steps;
		for (unsigned r = 0; ok && r <= repeat; ++r)
		{
			double t0 = now();
			for (unsigned n = 0; ok && n < calls; ++n)
			{
				ok = fused2 ? gpu_core_step_fused2(g, d[0], d_v_alt, d[1], d_c_alt, cf, s, upml, vp, cp)
							: gpu_core_step_fused(g, d[0], d_v_alt, d[1], d_c_alt, cf, s, upml, vp, 0);
				std::swap(d[0], d_v_alt);
				std::swap(d[1], d_c_alt);
				vp ^= 1;
				if (fused2)
					cp ^= 1;
			}
			ok = ok && gpu_stream_sync(s);
			double t = (now() - t0) / eff_steps;
			if (r > 0)
			{
				best_f = std::min(best_f, t);
				fruns.push_back(t);
			}
		}
		gpu_free(d_v_alt);
		gpu_free(d_c_alt);
		if (!ok)
		{
			printf("FAIL: %s: %s\n", fused2 ? "fused2" : "fused", gpu_status_message());
			return 1;
		}
		std::sort(fruns.begin(), fruns.end());
		const double med = fruns[fruns.size() / 2];
		const double up = 26 * pml_cells / cells;
		const double core_b = (table ? (48 + 2 * (idx16 ? 2 : 4)) : 96) / (fused2 ? 2.0 : 1.0);
		const double bpc = core_b + (fused2 ? up : 2 * up);
		printf("%s best %8.3f ms  %6.2f Gcell/s  %6.1f GB/s effective (%.1f B per cell-step)\n",
			   fused2 ? "fused2 step" : "fused step ",
			   best_f * 1e3, cells / best_f / 1e9, cells * bpc / best_f / 1e9, bpc);
		printf("%s median of %u runs x %u steps: %.3f ms, %.2f Gcell/s, %.1f GB/s\n",
			   fused2 ? "fused2 step" : "fused step ",
			   repeat, eff_steps, med * 1e3, cells / med / 1e9, cells * bpc / med / 1e9);
		for (int a = 0; a < 6; ++a)
			gpu_free(d[a]);
		gpu_upml_destroy(upml);
		for (int hs = 0; hs < 2; ++hs)
		{
			gpu_free(d_idx[hs]);
			gpu_free(d_tab[hs]);
		}
		gpu_stream_destroy(s);
		return 0;
	}

	if (launch.bx && !gpu_core_set_launch(launch))
		ok = false;
	// Seconds per full step, the best of repeat runs after a warm-up.
	auto time_full = [&](unsigned nsteps, unsigned nrep) {
		double b = 1e30;
		for (unsigned r = 0; ok && r <= nrep; ++r)
		{
			double t0 = now();
			for (unsigned n = 0; ok && n < nsteps; ++n)
				ok = gpu_core_update_volt(g, d[0], d[1], cf, s, upml) && gpu_core_update_curr(g, d[1], d[0], cf, s, upml);
			ok = ok && gpu_stream_sync(s);
			if (r > 0)
				b = std::min(b, (now() - t0) / nsteps);
		}
		return b;
	};
	if (ok && sweep)
	{
		const unsigned box[][2] = {{16, 4}, {16, 8}, {16, 16}, {32, 2}, {32, 4}, {32, 8}, {64, 1}, {64, 2},
								   {64, 4}, {128, 1}, {128, 2}, {256, 1}};
		const unsigned sw_steps = std::max(20u, steps / 5);
		gpu_core_launch bestl = {32, 8};
		double bt = 1e30;
		printf("sweep: %u steps x %u runs per shape, ms per full step\n", sw_steps, repeat);
		for (unsigned c = 0; ok && c < sizeof(box) / sizeof(box[0]); ++c)
		{
			gpu_core_launch l = {box[c][0], box[c][1]};
			ok = gpu_core_set_launch(l);
			const double t = time_full(sw_steps, repeat);
			printf("  %3ux%-3u  %.4f ms  %.3f Gcell/s\n", l.bx, l.by, t * 1e3, cells / t / 1e9);
			if (t < bt)
			{
				bt = t;
				bestl = l;
			}
		}
		printf("sweep best: %ux%u\n", bestl.bx, bestl.by);
		ok = ok && gpu_core_set_launch(bestl);
	}
	const char* src = "";
	const gpu_core_launch used = gpu_core_get_launch(&src);
	printf("launch shape: %ux%u (%s)\n", used.bx, used.by, src);

	enum { FULL, VOLT, CURR };
	const char* label[3] = {"full step", "volt only", "curr only"};
	double best[3] = {1e30, 1e30, 1e30};
	std::vector<double> runs;
	for (int mode = FULL; ok && mode <= CURR; ++mode)
	{
		for (unsigned r = 0; ok && r <= repeat; ++r)	// r == 0 is the warm-up
		{
			double t0 = now();
			for (unsigned n = 0; ok && n < steps; ++n)
			{
				if (mode != CURR)
					ok = gpu_core_update_volt(g, d[0], d[1], cf, s, upml);
				if (ok && mode != VOLT)
					ok = gpu_core_update_curr(g, d[1], d[0], cf, s, upml);
			}
			ok = ok && gpu_stream_sync(s);
			double t = (now() - t0) / steps;
			if (r > 0)
			{
				best[mode] = std::min(best[mode], t);
				if (mode == FULL)
					runs.push_back(t);
			}
		}
	}
	if (!ok)
	{
		printf("FAIL: %s\n", gpu_status_message());
		return 1;
	}

	std::sort(runs.begin(), runs.end());
	const double median = runs[runs.size() / 2];
	// compulsory bytes per cell-step, the fused UPML's averaged over the grid
	const double up = 28 * pml_cells / cells;
	const double half = table ? 36 + (idx16 ? 2 : 4) : 60;
	const double bytes_per_cell[3] = {2 * half + 2 * up, half + up, half + up};
	for (int mode = FULL; mode <= CURR; ++mode)
		printf("%-10s best %8.3f ms  %6.2f Gcell/s  %6.1f GB/s effective\n", label[mode], best[mode] * 1e3,
			   cells / best[mode] / 1e9, cells * bytes_per_cell[mode] / best[mode] / 1e9);
	const double gbps = cells * bytes_per_cell[FULL] / best[FULL] / 1e9;
	printf("full step median of %u runs x %u steps: %.3f ms, %.2f Gcell/s, %.1f GB/s (%.1f B per cell-step)\n", repeat,
		   steps, median * 1e3, cells / median / 1e9, cells * bytes_per_cell[FULL] / median / 1e9, bytes_per_cell[FULL]);

	for (int a = 0; a < 6; ++a)
		gpu_free(d[a]);
	gpu_upml_destroy(upml);
	for (int hs = 0; hs < 2; ++hs)
	{
		gpu_free(d_idx[hs]);
		gpu_free(d_tab[hs]);
	}
	gpu_stream_destroy(s);

	if (min_gbps > 0)
	{
		printf("%s: best %.1f GB/s %s %.1f GB/s\n", gbps >= min_gbps ? "PASSED" : "FAILED", gbps,
			   gbps >= min_gbps ? ">=" : "<", min_gbps);
		return gbps >= min_gbps ? 0 : 1;
	}
	return 0;
}
