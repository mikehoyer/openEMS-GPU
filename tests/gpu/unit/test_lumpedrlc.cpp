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

// Bitwise test of the lumped RLC kernels (kernels_ext.cu, gpu_rlc_*) against
// ref_rlc in ref_fdtd.h, the transliterated Engine_Ext_LumpedRLC.
//
//   test_lumpedrlc [--device N|pci:BB[:DD]|auto] [--steps N] [--seed S]
//
// Each timestep stands in for the core update by giving the field new random
// values (zeros, subnormals, both signs), then runs the extension's two
// hooks, pre (the Il update) and apply (Vd, J and the field), on the device
// and in the reference. Entries share field values (as overlapping lumped
// elements do), sit on every face of the grid including k = nz-1, and carry
// random coefficients in the ranges of real elements (Il and the J filter
// stay bounded), with zeros and subnormals mixed in. The field padding is
// NaN, so a stray write would show. After every timestep the device field
// and the whole state (Il and the three Vd and J slots) must equal the
// reference byte for byte. Three sensitivity checks fail the test if the
// inputs stop exercising what they are meant to: the field of a reference
// whose first entry wins a shared field value, and of one that never
// rotates its pointers, and the field or state of one run with the other
// denormal mode must each differ from the device at some step.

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
	unsigned below(unsigned n) { return (unsigned)(next() % n); }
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

// +-0, subnormals, tiny normals and values of magnitude < scale.
static float rand_value(Rng& r, double scale, bool allow_neg = true)
{
	double u = r.uniform();
	bool neg = allow_neg && r.coin();
	if (u < 0.05)
		return neg ? -0.0f : 0.0f;
	if (u < 0.12)
		return subnormal(r, neg);
	if (u < 0.17)
		return (float)std::ldexp(neg ? -1.0 - r.uniform() : 1.0 + r.uniform(), -125);
	return (float)(scale * (neg ? -r.uniform() : r.uniform()));
}

static void fill_field(std::vector<float>& a, const gpu_core_grid& g, Rng& r)
{
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < g.nx; ++i)
			for (unsigned j = 0; j < g.ny; ++j)
				for (unsigned k = 0; k < g.nz; ++k)
					a[gpu_core_index(g, n, i, j, k)] = rand_value(r, 1.0);
}

static size_t count_diff(const float* a, const float* b, size_t n, size_t* first)
{
	size_t nd = 0;
	for (size_t x = 0; x < n; ++x)
		if (memcmp(&a[x], &b[x], 4))
		{
			if (nd++ == 0)
				*first = x;
		}
	return nd;
}

static bool same_state(const ref_rlc& a, const std::vector<float>& il, const std::vector<float>& vd,
					   const std::vector<float>& j, std::string* what)
{
	size_t n = a.count, f = 0, d;
	if ((d = count_diff(a.il.data(), il.data(), n, &f)))
	{
		*what = "Il differs in " + std::to_string(d) + " entries, first " + std::to_string(f);
		return false;
	}
	for (int s = 0; s < 3; ++s)
	{
		if ((d = count_diff(a.vd_buf[s].data(), vd.data() + s * n, n, &f)))
		{
			*what = "Vd slot " + std::to_string(s) + " differs in " + std::to_string(d) + " entries, first "
					+ std::to_string(f);
			return false;
		}
		if ((d = count_diff(a.j_buf[s].data(), j.data() + s * n, n, &f)))
		{
			*what = "J slot " + std::to_string(s) + " differs in " + std::to_string(d) + " entries, first "
					+ std::to_string(f);
			return false;
		}
	}
	return true;
}

static void run(unsigned steps, uint64_t seed, bool ftz)
{
	gpu_core_grid g;
	g.nx = 17;
	g.ny = 13;
	g.nz = 37;
	g.nzp = gpu_core_padded_nz(g.nz, 32);
	Rng r(seed);

	// Entries: 60 % on a small pool of edges (overlapping elements), the
	// rest anywhere, with every face of the grid in the pool.
	const unsigned count = 3000, pool_size = 50;
	std::vector<unsigned long long> pool(pool_size);
	for (unsigned n = 0; n < pool_size; ++n)
	{
		unsigned i = r.below(g.nx), j = r.below(g.ny), k = r.below(g.nz);
		switch (n % 7)
		{
		case 0: i = 0; break;
		case 1: i = g.nx - 1; break;
		case 2: j = 0; break;
		case 3: j = g.ny - 1; break;
		case 4: k = 0; break;
		case 5: k = g.nz - 1; break;
		default: break;
		}
		pool[n] = gpu_core_index(g, r.below(3), i, j, k);
	}
	std::vector<unsigned long long> target(count);
	for (unsigned n = 0; n < count; ++n)
		target[n] = r.uniform() < 0.6 ? pool[r.below(pool_size)]
									  : gpu_core_index(g, r.below(3), r.below(g.nx), r.below(g.ny), r.below(g.nz));

	// Coefficients in the ranges of real elements: ilv, i2v >= 0 (dT/dL and
	// the capacitor's dT/C), vvd in [0,1], |b1*ib0| + |b2*ib0| < 1 (a stable
	// J filter); half the entries are parallel-like (series terms 0, vvd 1),
	// half series-like (parallel terms 0), as the operator writes them.
	std::vector<float> c[GPU_RLC_NCOEFF];
	for (int k = 0; k < GPU_RLC_NCOEFF; ++k)
		c[k].resize(count);
	for (unsigned n = 0; n < count; ++n)
	{
		bool parallel = r.coin();
		c[GPU_RLC_ILV][n] = parallel ? rand_value(r, 0.5, false) : 0.0f;
		c[GPU_RLC_I2V][n] = parallel ? rand_value(r, 0.5, false) : 0.0f;
		c[GPU_RLC_VV2][n] = parallel ? 0.0f : rand_value(r, 0.3);
		c[GPU_RLC_VJ1][n] = parallel ? 0.0f : rand_value(r, 0.3);
		c[GPU_RLC_VJ2][n] = parallel ? 0.0f : rand_value(r, 0.3);
		c[GPU_RLC_VVD][n] = parallel ? 1.0f : rand_value(r, 1.0, false);
		c[GPU_RLC_IB0][n] = parallel ? 0.0f : rand_value(r, 1.0, false);
		c[GPU_RLC_B1][n] = parallel ? 0.0f : rand_value(r, 0.45);
		c[GPU_RLC_B2][n] = parallel ? 0.0f : rand_value(r, 0.45);
	}
	const float* coeff[GPU_RLC_NCOEFF];
	for (int k = 0; k < GPU_RLC_NCOEFF; ++k)
		coeff[k] = c[k].data();

	std::vector<float> volt(gpu_core_array_size(g), std::numeric_limits<float>::quiet_NaN());
	const size_t bytes = volt.size() * sizeof(float);

	gpu_stream_t s = 0;
	float* d_volt = NULL;
	bool ok = gpu_stream_create(&s) && gpu_malloc((void**)&d_volt, bytes);
	gpu_rlc* rlc = ok ? gpu_rlc_create(count, target.data(), coeff, s) : NULL;
	ok = ok && rlc;
	CHECK(ok, "allocation/upload");
	if (!ok)
		return;
	printf("%u entries on %u field values (up to %u per value), grid %ux%ux%u, %u steps\n", gpu_rlc_count(rlc),
		   gpu_rlc_targets(rlc), gpu_rlc_max_run(rlc), g.nx, g.ny, g.nz, steps);
	CHECK(gpu_rlc_max_run(rlc) > 1, "the entries share no field value");
	CHECK(gpu_rlc_device_bytes(rlc) == gpu_rlc_bytes_needed(count, gpu_rlc_targets(rlc))
		  && gpu_rlc_bytes_needed(count, gpu_rlc_targets(rlc)) <= gpu_rlc_bytes_needed(count, count),
		  "device bytes %zu, bytes needed %zu", gpu_rlc_device_bytes(rlc),
		  gpu_rlc_bytes_needed(count, gpu_rlc_targets(rlc)));

	ref_rlc ref(count, target.data(), coeff);
	ref_rlc rev(ref), norot(ref), other(ref);
	rev.reverse_write = true;
	norot.no_rotate = true;
	std::vector<float> ref_v = volt, rev_v = volt, norot_v = volt, other_v = volt, dev_v(volt.size());
	std::vector<float> il(count), vd(3 * count), jj(3 * count);
	unsigned first_bad = 0, rev_at = 0, norot_at = 0, other_at = 0;
	double max_abs = 0;
	size_t nonzero_j = 0;
	for (unsigned ts = 0; ts < steps; ++ts)
	{
		// the "core update": new field values everywhere (padding stays NaN)
		fill_field(volt, g, r);
		ok = gpu_memcpy_h2d(d_volt, volt.data(), bytes, s) && gpu_rlc_pre(rlc, (ts + 1) % 3, s)
			 && gpu_rlc_apply(rlc, d_volt, (ts + 1) % 3, (ts + 1) % 3, s)
			 && gpu_memcpy_d2h(dev_v.data(), d_volt, bytes, s) && gpu_stream_sync(s)
			 && gpu_rlc_download_state(rlc, il.data(), vd.data(), jj.data(), s);
		CHECK(ok, "timestep %u: kernel or read-back", ts);
		if (!ok)
			break;

		unsigned saved = ref_get_mxcsr();
		ref_set_denormal_mode(ftz);
		ref_v = volt;
		ref.pre();
		ref.apply(ref_v.data());
		rev_v = volt;
		rev.pre();
		rev.apply(rev_v.data());
		norot_v = volt;
		norot.pre();
		norot.apply(norot_v.data());
		ref_set_denormal_mode(!ftz);
		other_v = volt;
		other.pre();
		other.apply(other_v.data());
#ifdef REF_HAVE_MXCSR
		_mm_setcsr(saved);
#else
		(void)saved;
#endif

		size_t f = 0;
		size_t dv = count_diff(ref_v.data(), dev_v.data(), volt.size(), &f);
		std::string what;
		bool state_ok = same_state(ref, il, vd, jj, &what);
		if ((dv || !state_ok) && !first_bad)
		{
			first_bad = ts + 1;
			if (dv)
				printf("  timestep %u: volt differs in %zu floats, first at index %zu: ref %a, gpu %a\n", ts, dv, f,
					   ref_v[f], dev_v[f]);
			if (!state_ok)
				printf("  timestep %u: %s\n", ts, what.c_str());
		}
		std::string dummy;
		// the field only: the mutants keep the state in other slots
		if (!rev_at && memcmp(rev_v.data(), dev_v.data(), bytes))
			rev_at = ts + 1;
		if (!norot_at && memcmp(norot_v.data(), dev_v.data(), bytes))
			norot_at = ts + 1;
		if (!other_at && (memcmp(other_v.data(), dev_v.data(), bytes) || !same_state(other, il, vd, jj, &dummy)))
			other_at = ts + 1;
		for (unsigned n = 0; n < count; ++n)
		{
			max_abs = std::max(max_abs, (double)std::fabs(il[n]));
			for (int k = 0; k < 3; ++k)
			{
				max_abs = std::max(max_abs, (double)std::fabs(vd[k * count + n]));
				max_abs = std::max(max_abs, (double)std::fabs(jj[k * count + n]));
			}
		}
		if (ts + 1 == steps)
			for (size_t n = 0; n < jj.size(); ++n)
				nonzero_j += jj[n] != 0.0f;
	}
	if (ok)
	{
		if (!first_bad)
			printf("  bitwise IDENTICAL to the reference at all %u timesteps (field with padding, Il, Vd, J)\n",
				   steps);
		CHECK(!first_bad, "GPU differs from the reference from timestep %u on", first_bad - 1);
		printf("  state stays finite and bounded: max |Il|, |Vd|, |J| = %g; %zu of %u J values nonzero at the end\n",
			   max_abs, nonzero_j, 3 * count);
		CHECK(std::isfinite(max_abs) && max_abs < 1e6, "the state grew to %g", max_abs);
		CHECK(nonzero_j > count / 2, "the J state is mostly zero");
		printf("  sensitivity: first entry wins a shared value: differs from timestep %d\n", (int)rev_at - 1);
		printf("  sensitivity: pointers never rotated: differs from timestep %d\n", (int)norot_at - 1);
		printf("  sensitivity: other denormal mode (FTZ|DAZ %s): differs from timestep %d\n", ftz ? "OFF" : "ON",
			   (int)other_at - 1);
		CHECK(rev_at > 0, "the entries do not exercise the order of shared field values");
		CHECK(norot_at > 0, "the steps do not exercise the Vd/J rotation");
		CHECK(other_at > 0, "the inputs do not exercise the denormal mode");
	}
	gpu_rlc_destroy(rlc);
	gpu_free(d_volt);
	gpu_stream_destroy(s);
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
	const bool ftz = gpu_built_with_ftz();
	if (!ref_set_denormal_mode(false))
	{
		printf("FAIL: cannot set the host denormal mode on this CPU\n");
		return 1;
	}
	printf("denormals:    flushed (FTZ|DAZ) %s, in the reference and the kernels\n", ftz ? "ON" : "OFF");
	if (gpu_test_select_device(want) < 0)
		return 1;

	run(steps, seed, ftz);

	// No entries, and bad arguments.
	const float* none[GPU_RLC_NCOEFF] = {NULL};
	gpu_rlc* empty = gpu_rlc_create(0, NULL, none, 0);
	CHECK(empty && gpu_rlc_count(empty) == 0 && gpu_rlc_targets(empty) == 0 && gpu_rlc_device_bytes(empty) == 0
		  && gpu_rlc_pre(empty, 1, 0) && gpu_rlc_apply(empty, NULL, 1, 1, 0)
		  && gpu_rlc_download_state(empty, NULL, NULL, NULL, 0),
		  "an empty list is a no-op");
	gpu_rlc_destroy(empty);
	unsigned long long t0 = 0;
	CHECK(!gpu_rlc_create(1, &t0, none, 0), "missing coefficients are rejected");
	CHECK(!gpu_rlc_pre(NULL, 0, 0) && !gpu_rlc_apply(NULL, NULL, 0, 0, 0), "a NULL list is rejected");
	gpu_status_clear();

	CHECK(gpu_device_sync(), "final sync");
	printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
	return g_failures ? 1 : 0;
}
