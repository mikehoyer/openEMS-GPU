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

// Test of the host mirror's footprint gather (kernels_gather.cu,
// gpu_gather_*): every gathered value must be the device value bit for bit.
//
//   test_gather [--device N|pci:BB[:DD]|auto] [--seed S]
//               [--bench NXxNYxNZ [--count N] [--max-ms T] [--repeat R]]
//
// The fields hold random bit patterns: normal values of both signs, -0,
// subnormals (which a flush-to-zero build must still copy unchanged, as no
// arithmetic touches them) and NaNs with payloads; the padding holds a
// marker no index may reach. Index lists: sorted subsets (what the engine
// uploads), unsorted ones with repeats, the first and last value of each
// array, only one field, empty lists, lists that grow and shrink the
// buffers, and indices at or past the limit (refused). After the device
// fields change, a new gather must see the new values.
//
// --bench times what a chunk end pays for the footprint: gpu_gather_launch,
// the stream sync and the scatter into a host array, for --count values
// (default 64, port probes) on one large grid, and fails if the median
// exceeds --max-ms.

#include "gpu_backend.h"
#include "gpu_test_device.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <stdint.h>

static int g_failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { ++g_failures; printf("FAIL: " __VA_ARGS__); printf("\n"); \
	if (!gpu_status_ok()) { printf("      %s\n", gpu_status_message()); gpu_status_clear(); } } } while (0)

static const uint32_t PAD_MARK = 0x7fbadbadu;	// a NaN no gather may return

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

static float rand_value(Rng& r)
{
	uint32_t b = (uint32_t)r.next();
	switch (r.below(8))
	{
	case 0:
		return from_bits(b & 0x807fffffu);					// subnormal (or +-0)
	case 1:
		return from_bits(0x80000000u);						// -0
	case 2:
		return from_bits(0x7f800001u | (b & 0x803fffffu));	// NaN with a payload
	default:
		return from_bits((b & 0x80000000u) | ((0x30u + r.below(0x60)) << 23) | (b & 0x7fffffu));
	}
}

static void fill_field(std::vector<float>& a, const gpu_core_grid& g, Rng& r)
{
	a.assign(gpu_core_array_size(g), from_bits(PAD_MARK));
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < g.nx; ++i)
			for (unsigned j = 0; j < g.ny; ++j)
				for (unsigned k = 0; k < g.nz; ++k)
					a[gpu_core_index(g, n, i, j, k)] = rand_value(r);
}

static unsigned rand_index(const gpu_core_grid& g, Rng& r)
{
	return (unsigned)gpu_core_index(g, r.below(3), r.below(g.nx), r.below(g.ny), r.below(g.nz));
}

struct Device
{
	gpu_core_grid g;
	float* f[2];
	gpu_gather* gather;
	gpu_stream_t stream;
	Device() : gather(NULL), stream(0) { f[0] = f[1] = NULL; }
	~Device()
	{
		gpu_gather_destroy(gather);
		gpu_free(f[0]);
		gpu_free(f[1]);
		if (stream)
			gpu_stream_destroy(stream);
	}
	bool init(const gpu_core_grid& grid)
	{
		g = grid;
		size_t bytes = gpu_core_array_size(g) * sizeof(float);
		gather = gpu_gather_create();
		return gather && gpu_stream_create(&stream) && gpu_malloc((void**)&f[0], bytes)
			   && gpu_malloc((void**)&f[1], bytes);
	}
	bool upload(const std::vector<float>* h)
	{
		size_t bytes = gpu_core_array_size(g) * sizeof(float);
		return gpu_memcpy_h2d(f[0], h[0].data(), bytes, stream) && gpu_memcpy_h2d(f[1], h[1].data(), bytes, stream)
			   && gpu_stream_sync(stream);
	}
};

// Sets the list, gathers, and compares every value with the host fields.
static void gather_and_check(Device& d, const std::vector<float>* h, const std::vector<unsigned>& idx, size_t count0,
							 const char* what)
{
	size_t count1 = idx.size() - count0;
	bool ok = gpu_gather_set(d.gather, idx.data(), count0, count1, gpu_core_array_size(d.g), d.stream);
	CHECK(ok, "%s: gpu_gather_set (%zu + %zu)", what, count0, count1);
	if (!ok)
		return;
	CHECK(gpu_gather_count(d.gather, 0) == count0 && gpu_gather_count(d.gather, 1) == count1,
		  "%s: counts %zu/%zu, expected %zu/%zu", what, gpu_gather_count(d.gather, 0), gpu_gather_count(d.gather, 1),
		  count0, count1);
	ok = gpu_gather_launch(d.gather, d.f[0], d.f[1], d.stream) && gpu_stream_sync(d.stream);
	CHECK(ok, "%s: gpu_gather_launch", what);
	if (!ok || idx.empty())
		return;
	const float* out = gpu_gather_result(d.gather);
	size_t bad = 0, first = 0;
	for (size_t t = 0; t < idx.size(); ++t)
	{
		uint32_t want = to_bits(h[t < count0 ? 0 : 1][idx[t]]);
		if (to_bits(out[t]) != want && bad++ == 0)
			first = t;
	}
	CHECK(bad == 0, "%s: %zu of %zu values differ, first at %zu: 0x%08x != 0x%08x", what, bad, idx.size(), first,
		  to_bits(out[first]), to_bits(h[first < count0 ? 0 : 1][idx[first]]));
}

static void check_grid(const gpu_core_grid& g, uint64_t seed)
{
	char label[64];
	snprintf(label, sizeof(label), "%ux%ux%u", g.nx, g.ny, g.nz);
	Rng r(seed);
	std::vector<float> h[2];
	fill_field(h[0], g, r);
	fill_field(h[1], g, r);
	Device d;
	if (!d.init(g) || !d.upload(h))
	{
		CHECK(false, "%s: device setup", label);
		return;
	}
	const size_t values = (size_t)3 * g.nx * g.ny * g.nz;
	char what[160];

	// the corners of both arrays: first and last real value, k = 0 and nz-1
	std::vector<unsigned> idx;
	for (int f = 0; f < 2; ++f)
	{
		idx.push_back((unsigned)gpu_core_index(g, 0, 0, 0, 0));
		idx.push_back((unsigned)gpu_core_index(g, 0, 0, 0, g.nz - 1));
		idx.push_back((unsigned)gpu_core_index(g, 2, g.nx - 1, g.ny - 1, 0));
		idx.push_back((unsigned)gpu_core_index(g, 2, g.nx - 1, g.ny - 1, g.nz - 1));
	}
	snprintf(what, sizeof(what), "%s corners", label);
	gather_and_check(d, h, idx, 4, what);

	// sorted subsets of growing size, as the engine uploads them
	const size_t sizes[] = {1, 13, 300, 5000, values / 3 + 1};
	size_t last = 0;
	for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s)
	{
		size_t n = std::min(sizes[s], values);
		if (n == last)
			continue;
		last = n;
		for (size_t count0 = 0; count0 <= n; count0 += std::max(n / 2, (size_t)1))
		{
			std::vector<unsigned> a, b;
			for (size_t t = 0; t < count0; ++t)
				a.push_back(rand_index(g, r));
			for (size_t t = count0; t < n; ++t)
				b.push_back(rand_index(g, r));
			std::sort(a.begin(), a.end());
			std::sort(b.begin(), b.end());
			a.insert(a.end(), b.begin(), b.end());
			snprintf(what, sizeof(what), "%s sorted %zu (%zu volt)", label, n, count0);
			gather_and_check(d, h, a, count0, what);
		}
	}

	// unsorted with repeats, then a list that shrinks the use of the buffers
	idx.clear();
	for (int t = 0; t < 777; ++t)
		idx.push_back(rand_index(g, r));
	for (int t = 0; t < 100; ++t)
	{
		unsigned repeat = idx[r.below(777)];
		idx.push_back(repeat);
	}
	snprintf(what, sizeof(what), "%s unsorted with repeats", label);
	gather_and_check(d, h, idx, 400, what);
	idx.resize(3);
	snprintf(what, sizeof(what), "%s shrunk to 3", label);
	gather_and_check(d, h, idx, 3, what);
	snprintf(what, sizeof(what), "%s only curr", label);
	gather_and_check(d, h, idx, 0, what);

	// empty: nothing launched, nothing fails
	idx.clear();
	snprintf(what, sizeof(what), "%s empty", label);
	gather_and_check(d, h, idx, 0, what);

	// new device values must be seen by the next gather
	for (int t = 0; t < 500; ++t)
		idx.push_back(rand_index(g, r));
	std::vector<float> h2[2];
	fill_field(h2[0], g, r);
	fill_field(h2[1], g, r);
	CHECK(d.upload(h2), "%s: second upload", label);
	snprintf(what, sizeof(what), "%s after the fields changed", label);
	gather_and_check(d, h2, idx, 250, what);

	// indices at or past the limit are refused
	unsigned limit = (unsigned)gpu_core_array_size(g);
	unsigned badidx[2] = {0, limit};
	bool ok = gpu_gather_set(d.gather, badidx, 1, 1, limit, d.stream);
	CHECK(!ok && !gpu_status_ok(), "%s: an index at the limit was accepted", label);
	gpu_status_clear();
	CHECK(!gpu_gather_set(d.gather, NULL, 1, 0, limit, d.stream), "%s: a NULL list was accepted", label);
	gpu_status_clear();
	printf("%-14s ok (%zu values per field, gather buffers %zu bytes on the device)\n", label, values,
		   gpu_gather_device_bytes(d.gather));
}

static double now()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void bench(const gpu_core_grid& g, size_t count, double max_ms, unsigned repeat, uint64_t seed)
{
	printf("bench %ux%ux%u (%.2f M cells): gather %zu values, launch + sync + scatter\n", g.nx, g.ny, g.nz,
		   (double)g.nx * g.ny * g.nz * 1e-6, count);
	Rng r(seed);
	Device d;
	if (!d.init(g))
	{
		CHECK(false, "bench: device setup");
		return;
	}
	size_t bytes = gpu_core_array_size(g) * sizeof(float);
	CHECK(gpu_memset(d.f[0], 0, bytes, d.stream) && gpu_memset(d.f[1], 0, bytes, d.stream)
		  && gpu_stream_sync(d.stream), "bench: clear");
	// mirror indices (dense nz rows) and their device indices, sorted
	const size_t values = (size_t)3 * g.nx * g.ny * g.nz;
	std::vector<unsigned> host(count), dev(count);
	for (size_t t = 0; t < count; ++t)
		host[t] = (unsigned)((r.next() % values));
	std::sort(host.begin(), host.end());
	for (size_t t = 0; t < count; ++t)
		dev[t] = (host[t] / g.nz) * g.nzp + host[t] % g.nz;
	CHECK(gpu_gather_set(d.gather, dev.data(), count / 2, count - count / 2, gpu_core_array_size(g), d.stream),
		  "bench: set");
	std::vector<float> mirror(2 * values);
	std::vector<double> ms;
	for (unsigned n = 0; n < repeat + 10; ++n)
	{
		double t0 = now();
		bool ok = gpu_gather_launch(d.gather, d.f[0], d.f[1], d.stream) && gpu_stream_sync(d.stream);
		const float* src = gpu_gather_result(d.gather);
		for (size_t t = 0; t < count; ++t)
			mirror[(t < count / 2 ? 0 : values) + host[t]] = src[t];
		if (n >= 10)	// warm-up
			ms.push_back((now() - t0) * 1e3);
		CHECK(ok, "bench: call %u", n);
	}
	std::sort(ms.begin(), ms.end());
	double med = ms[ms.size() / 2];
	printf("bench: %u calls, min %.3f ms, median %.3f ms, p90 %.3f ms, max %.3f ms\n", repeat, ms.front(), med,
		   ms[ms.size() * 9 / 10], ms.back());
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
	double max_ms = 0;
	unsigned repeat = 200;
	size_t count = 64;
	gpu_core_grid bench_grid = gpu_core_grid();
	bool do_bench = false;
	for (int n = 1; n < argc; ++n)
	{
		if (!strcmp(argv[n], "--device") && n + 1 < argc)
			want = argv[++n];
		else if (!strcmp(argv[n], "--seed") && n + 1 < argc)
			seed = strtoull(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--max-ms") && n + 1 < argc)
			max_ms = atof(argv[++n]);
		else if (!strcmp(argv[n], "--repeat") && n + 1 < argc)
			repeat = std::max(1, atoi(argv[++n]));
		else if (!strcmp(argv[n], "--count") && n + 1 < argc)
			count = std::max(1, atoi(argv[++n]));
		else if (!strcmp(argv[n], "--bench") && n + 1 < argc && parse_grid(argv[n + 1], &bench_grid))
		{
			do_bench = true;
			++n;
		}
		else
		{
			fprintf(stderr, "usage: %s [--device D] [--seed S] [--bench NXxNYxNZ [--count N] [--max-ms T] "
					"[--repeat R]]\n", argv[0]);
			return 2;
		}
	}

	printf("backend:      %s\n", gpu_backend_info());
	printf("device flags: %s\n", gpu_device_flags());
	if (gpu_test_select_device(want) < 0)
		return 1;

	if (!do_bench)
	{
		// odd sizes, nz below/at/above the 32-float padding, a single cell
		const unsigned def[][3] = {{1, 1, 1}, {2, 3, 5}, {9, 7, 31}, {11, 13, 32}, {17, 6, 33}, {40, 37, 95}};
		for (size_t n = 0; n < sizeof(def) / sizeof(def[0]); ++n)
		{
			gpu_core_grid g;
			g.nx = def[n][0];
			g.ny = def[n][1];
			g.nz = def[n][2];
			g.nzp = gpu_core_padded_nz(g.nz, 32);
			check_grid(g, seed + 104729 * n);
		}
	}
	else
		bench(bench_grid, count, max_ms, repeat, seed);

	if (g_failures)
	{
		printf("test_gather: %d failure(s)\n", g_failures);
		return 1;
	}
	printf("test_gather: PASS\n");
	return 0;
}
