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

// Backend smoke test: lists the devices, checks the floating-point semantics
// of the compiled device code, and round-trips a large buffer host -> device
// -> host through pageable and page-locked memory.
//
//   test_backend [--device N|pci:BB[:DD]|auto] [--mib N]
//
// auto (the default, or OPENEMS_GPU_TEST_DEVICE) picks the first device that
// drives no display, so that the 1 GiB of traffic stays off the desktop GPU.

#include "gpu_backend.h"
#include "gpu_test_device.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <stdint.h>

static int g_failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { ++g_failures; printf("FAIL: " __VA_ARGS__); printf("\n"); \
	if (!gpu_status_ok()) printf("      %s\n", gpu_status_message()); } } while (0)

static uint64_t splitmix64(uint64_t& x)
{
	uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
	return z ^ (z >> 31);
}

static void fill(void* buf, size_t bytes, uint64_t seed)
{
	uint64_t* p = static_cast<uint64_t*>(buf);
	for (size_t n = 0; n < bytes / 8; ++n)
		p[n] = splitmix64(seed);
}

static double now()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// H2D then D2H through dev; returns true if dst == src byte for byte.
static bool round_trip(const char* label, const void* src, void* dst, void* dev, size_t bytes, gpu_stream_t s)
{
	memset(dst, 0, bytes);
	double t0 = now();
	bool ok = gpu_memcpy_h2d(dev, src, bytes, s) && gpu_stream_sync(s);
	double t1 = now();
	ok = ok && gpu_memcpy_d2h(dst, dev, bytes, s) && gpu_stream_sync(s);
	double t2 = now();
	CHECK(ok, "%s: transfer failed", label);
	if (!ok)
		return false;
	bool equal = memcmp(src, dst, bytes) == 0;
	printf("  %-9s %.0f MiB  H2D %5.1f GB/s  D2H %5.1f GB/s  memcmp %s\n", label, bytes / 1048576.0,
		   bytes / (t1 - t0) / 1e9, bytes / (t2 - t1) / 1e9, equal ? "equal" : "DIFFERENT");
	CHECK(equal, "%s: data differs after the round trip", label);
	return equal;
}

int main(int argc, char* argv[])
{
	std::string want = "auto";
	size_t mib = 1024;
	for (int n = 1; n < argc; ++n)
	{
		if (!strcmp(argv[n], "--device") && n + 1 < argc)
			want = argv[++n];
		else if (!strcmp(argv[n], "--mib") && n + 1 < argc)
			mib = strtoul(argv[++n], NULL, 10);
		else
		{
			fprintf(stderr, "usage: %s [--device N|pci:BB[:DD]|auto] [--mib N]\n", argv[0]);
			return 2;
		}
	}
	printf("backend:      %s\n", gpu_backend_info());
	printf("device flags: %s\n", gpu_device_flags());
	int rt = 0, drv = 0;
	CHECK(gpu_runtime_version(&rt, &drv), "runtime version");
	printf("runtime %d, driver %d\n", rt, drv);

	int dev = gpu_test_select_device(want);
	if (dev < 0)
		return 1;

	// A failed call must come back as false plus a message, never throw, and
	// must not leak into the next check.
	void* huge = NULL;
	bool got = gpu_malloc(&huge, (size_t)1 << 50);
	CHECK(!got && !gpu_status_ok() && *gpu_status_message(), "a 1 PiB allocation did not fail cleanly");
	printf("expected error: %s\n", gpu_status_message());
	gpu_status_clear();
	CHECK(gpu_status_ok() && !*gpu_status_message(), "status did not clear");

	// Floating-point semantics of the device code.
	gpu_fp_semantics fp;
	CHECK(gpu_probe_fp_semantics(&fp), "fp probe kernel");
	printf("contraction:   a*b+c = %a (separate %a, fma %a) -> %s\n", fp.mad_result, fp.mad_separate,
		   fp.fma_result, fp.contract_off ? "off" : "ON");
	printf("flush-to-zero: 2^-140*1 = %a -> %s (built with FTZ %s)\n", fp.subnormal_result,
		   fp.flush_to_zero ? "on" : "off", gpu_built_with_ftz() ? "on" : "off");
	CHECK(fp.contract_off, "device code contracts a*b+c into an FMA");
	CHECK(fp.flush_to_zero == gpu_built_with_ftz(), "device FTZ does not match the build setting");
	std::string flags = gpu_device_flags();
	bool hip = std::string(gpu_backend_name()) == "HIP";
	const char* contract_flag = hip ? "-ffp-contract=off" : "--fmad=false";
	const char* ftz_flag = hip ? (gpu_built_with_ftz() ? "-fgpu-flush-denormals-to-zero" : "-fno-gpu-flush-denormals-to-zero")
					   : (gpu_built_with_ftz() ? "-ftz=true" : "-ftz=false");
	CHECK(flags.find(contract_flag) != std::string::npos, "device flags lack %s", contract_flag);
	CHECK(flags.find(ftz_flag) != std::string::npos, "device flags lack %s", ftz_flag);

	// Round trip.
	size_t bytes = mib << 20;
	size_t free_b = 0, total_b = 0;
	CHECK(gpu_mem_info(&free_b, &total_b), "memory info");
	if (bytes + ((size_t)256 << 20) > free_b)
	{
		printf("FAIL: %zu MiB round trip needs more than the %zu MiB free on device %d\n", mib, free_b >> 20, dev);
		return 1;
	}
	void* d_buf = NULL;
	gpu_stream_t s = 0;
	CHECK(gpu_malloc(&d_buf, bytes) && gpu_stream_create(&s), "device buffer and stream");
	if (g_failures == 0)
	{
		{
			std::vector<char> src(bytes), dst(bytes);
			fill(&src[0], bytes, 1);
			round_trip("pageable", &src[0], &dst[0], d_buf, bytes, s);
		}
		void *src = NULL, *dst = NULL;
		if (gpu_malloc_host(&src, bytes) && gpu_malloc_host(&dst, bytes))
		{
			fill(src, bytes, 2);
			round_trip("pinned", src, dst, d_buf, bytes, s);
		}
		else
			CHECK(false, "page-locked host buffers");
		gpu_free_host(src);
		gpu_free_host(dst);
	}
	CHECK(gpu_stream_destroy(s) && gpu_free(d_buf) && gpu_device_sync(), "cleanup");

	printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
	return g_failures ? 1 : 0;
}
