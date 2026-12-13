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

// Bitwise test of the excitation kernel (kernels_ext.cu, gpu_exc_*) against
// ref_excitation in ref_fdtd.h, the transliterated Engine_Ext_Excitation.
//
//   test_excitation [--device N|pci:BB[:DD]|auto] [--steps N] [--seed S]
//
// The entry lists hit many field values more than once (as an excitation
// curve running over the same edges twice does), so the device must apply
// the entries of a shared target one after another, in list order. Delays,
// amplitudes (zeros, subnormals, both signs) and signals are random; one
// signal has signal[0] != 0 like a step excitation, so entries past the end
// of the signal keep adding; one case uses a periodic index modulus. The
// field padding is NaN, so a stray write would show. After every timestep
// the device field must equal the reference byte for byte, and a reference
// that applies the entries in reverse order must differ from it at some
// step: that shows the duplicates really test the ordering.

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

// +-0, subnormals, tiny normals and O(1) values of both signs.
static float rand_value(Rng& r)
{
	double u = r.uniform();
	bool neg = r.coin();
	if (u < 0.05)
		return neg ? -0.0f : 0.0f;
	if (u < 0.12)
		return subnormal(r, neg);
	if (u < 0.17)
		return (float)std::ldexp(neg ? -1.0 - r.uniform() : 1.0 + r.uniform(), -125);
	return (float)(neg ? -r.uniform() : r.uniform());
}

struct ExcList
{
	std::vector<unsigned long long> target;
	std::vector<unsigned> delay;
	std::vector<float> amp;
};

// count entries; about 'shared' of them land on a small pool of targets.
static ExcList make_list(const gpu_core_grid& g, Rng& r, unsigned count, double shared, unsigned pool_size,
						 unsigned max_delay)
{
	std::vector<unsigned long long> pool(pool_size);
	for (unsigned n = 0; n < pool_size; ++n)
		pool[n] = gpu_core_index(g, r.below(3), r.below(g.nx), r.below(g.ny), r.below(g.nz));
	ExcList l;
	for (unsigned n = 0; n < count; ++n)
	{
		if (r.uniform() < shared)
			l.target.push_back(pool[r.below(pool_size)]);
		else
			l.target.push_back(gpu_core_index(g, r.below(3), r.below(g.nx), r.below(g.ny), r.below(g.nz)));
		l.delay.push_back(r.below(max_delay + 1));
		l.amp.push_back(rand_value(r));
	}
	return l;
}

static void fill_field(std::vector<float>& a, const gpu_core_grid& g, Rng& r)
{
	a.assign(gpu_core_array_size(g), std::numeric_limits<float>::quiet_NaN());
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < g.nx; ++i)
			for (unsigned j = 0; j < g.ny; ++j)
				for (unsigned k = 0; k < g.nz; ++k)
					a[gpu_core_index(g, n, i, j, k)] = rand_value(r);
}

static size_t count_diff(const std::vector<float>& a, const std::vector<float>& b, size_t* first)
{
	size_t nd = 0;
	for (size_t x = 0; x < a.size(); ++x)
		if (memcmp(&a[x], &b[x], 4))
		{
			if (nd++ == 0)
				*first = x;
		}
	return nd;
}

struct Case
{
	const char* name;
	bool step_like;		// signal[0] != 0
	int period;			// 0: p = numTS+1
};

static void run_case(const Case& c, unsigned steps, uint64_t seed, bool ftz)
{
	gpu_core_grid g;
	g.nx = 17;
	g.ny = 13;
	g.nz = 37;
	g.nzp = gpu_core_padded_nz(g.nz, 32);
	Rng r(seed);

	// E: heavy sharing (curve-like sources over the same edges); H: some.
	ExcList le = make_list(g, r, 4000, 0.6, 40, 80);
	ExcList lh = make_list(g, r, 600, 0.3, 25, 120);
	const unsigned length = 57;
	std::vector<float> sig_v(length), sig_c(length);
	for (unsigned n = 0; n < length; ++n)
	{
		sig_v[n] = rand_value(r);
		sig_c[n] = rand_value(r);
	}
	sig_v[0] = c.step_like ? 1.0f : 0.0f;
	sig_c[0] = c.step_like ? 1.0f : 0.0f;

	std::vector<float> volt, curr;
	fill_field(volt, g, r);
	fill_field(curr, g, r);
	const size_t bytes = volt.size() * sizeof(float);

	gpu_stream_t s = 0;
	float *d_volt = NULL, *d_curr = NULL;
	bool ok = gpu_stream_create(&s) && gpu_malloc((void**)&d_volt, bytes) && gpu_malloc((void**)&d_curr, bytes)
			  && gpu_memcpy_h2d(d_volt, volt.data(), bytes, s) && gpu_memcpy_h2d(d_curr, curr.data(), bytes, s)
			  && gpu_stream_sync(s);
	gpu_exc_list* ev = ok ? gpu_exc_create((unsigned)le.target.size(), le.target.data(), le.delay.data(),
										   le.amp.data(), sig_v.data(), length, s) : NULL;
	gpu_exc_list* eh = ev ? gpu_exc_create((unsigned)lh.target.size(), lh.target.data(), lh.delay.data(),
										   lh.amp.data(), sig_c.data(), length, s) : NULL;
	ok = ok && ev && eh;
	CHECK(ok, "%s: allocation/upload", c.name);
	printf("case %s: E %u entries on %u targets (up to %u per target), H %u entries on %u targets (up to %u), "
		   "%u steps, p %s\n", c.name, gpu_exc_count(ev), gpu_exc_targets(ev), gpu_exc_max_run(ev),
		   gpu_exc_count(eh), gpu_exc_targets(eh), gpu_exc_max_run(eh), steps,
		   c.period ? std::to_string(c.period).c_str() : "numTS+1");
	CHECK(ok && gpu_exc_max_run(ev) > 1 && gpu_exc_max_run(eh) > 1, "%s: the lists have no shared targets", c.name);

	std::vector<float> ref_v = volt, ref_c = curr, rev_v = volt, rev_c = curr, dev_v(volt.size()),
					   dev_c(curr.size());
	unsigned first_bad = 0, reverse_differs_at = 0;
	for (unsigned ts = 0; ok && ts < steps; ++ts)
	{
		int p = c.period ? c.period : (int)ts + 1;
		ok = gpu_exc_apply(ev, d_volt, (int)ts, p, s) && gpu_exc_apply(eh, d_curr, (int)ts, p, s)
			 && gpu_memcpy_d2h(dev_v.data(), d_volt, bytes, s) && gpu_memcpy_d2h(dev_c.data(), d_curr, bytes, s)
			 && gpu_stream_sync(s);
		CHECK(ok, "%s: timestep %u: kernel or read-back", c.name, ts);
		if (!ok)
			break;

		unsigned saved = ref_get_mxcsr();
		ref_set_denormal_mode(ftz);
		ref_excitation(ref_v.data(), (unsigned)le.target.size(), le.target.data(), le.delay.data(), le.amp.data(),
					   sig_v.data(), length, (int)ts, p);
		ref_excitation(ref_c.data(), (unsigned)lh.target.size(), lh.target.data(), lh.delay.data(), lh.amp.data(),
					   sig_c.data(), length, (int)ts, p);
		ref_excitation(rev_v.data(), (unsigned)le.target.size(), le.target.data(), le.delay.data(), le.amp.data(),
					   sig_v.data(), length, (int)ts, p, true);
		ref_excitation(rev_c.data(), (unsigned)lh.target.size(), lh.target.data(), lh.delay.data(), lh.amp.data(),
					   sig_c.data(), length, (int)ts, p, true);
#ifdef REF_HAVE_MXCSR
		_mm_setcsr(saved);
#else
		(void)saved;
#endif

		size_t fv = 0, fc = 0;
		size_t dv = count_diff(ref_v, dev_v, &fv), dc = count_diff(ref_c, dev_c, &fc);
		if ((dv || dc) && !first_bad)
		{
			first_bad = ts + 1;
			if (dv)
				printf("  timestep %u: volt differs in %zu floats, first at index %zu: ref %a, gpu %a\n", ts, dv, fv,
					   ref_v[fv], dev_v[fv]);
			if (dc)
				printf("  timestep %u: curr differs in %zu floats, first at index %zu: ref %a, gpu %a\n", ts, dc, fc,
					   ref_c[fc], dev_c[fc]);
		}
		if (!reverse_differs_at && (memcmp(rev_v.data(), dev_v.data(), bytes) || memcmp(rev_c.data(), dev_c.data(), bytes)))
			reverse_differs_at = ts + 1;
	}
	if (ok)
	{
		if (!first_bad)
			printf("  bitwise IDENTICAL to the reference at all %u timesteps (padding included)\n", steps);
		CHECK(!first_bad, "%s: GPU differs from the reference from timestep %u on", c.name, first_bad - 1);
		printf("  sensitivity: entries applied in reverse order differ from timestep %d\n", (int)reverse_differs_at - 1);
		CHECK(reverse_differs_at > 0, "%s: the lists do not exercise the order of shared targets", c.name);
	}
	gpu_exc_destroy(ev);
	gpu_exc_destroy(eh);
	gpu_free(d_volt);
	gpu_free(d_curr);
	gpu_stream_destroy(s);
}

static void run_tfsf(unsigned steps, uint64_t seed, bool ftz)
{
	gpu_core_grid g;
	g.nx = 17;
	g.ny = 13;
	g.nz = 37;
	g.nzp = gpu_core_padded_nz(g.nz, 32);
	Rng r(seed + 77);

	const unsigned length = 60;
	const unsigned count = 400;
	const unsigned pool = 150;	// force shared corner targets
	std::vector<unsigned long long> pool_idx(pool);
	for (unsigned p = 0; p < pool; ++p)
		pool_idx[p] = gpu_core_index(g, r.below(3), r.below(g.nx), r.below(g.ny), r.below(g.nz));

	std::vector<unsigned long long> target(count);
	std::vector<unsigned> delay(count);
	std::vector<float> delta(count), amp(count), sig(length);
	for (unsigned k = 0; k < length; ++k)
		sig[k] = k == 0 ? 0.0f : (float)(std::sin(0.27 * k) * std::exp(-0.002 * (double)k * k));
	for (unsigned e = 0; e < count; ++e)
	{
		target[e] = pool_idx[r.below(pool)];
		delay[e] = r.below(25);
		delta[e] = (float)r.uniform();
		amp[e] = (e % 17 == 0) ? 0.0f : (float)(2.0 * r.uniform() - 1.0);
	}

	const int periods[2] = {0, 23};
	const char* names[2] = {"tfsf-gauss", "tfsf-periodic"};
	const size_t nfloats = gpu_core_array_size(g);
	const size_t bytes = nfloats * sizeof(float);
	gpu_stream_t s = 0;
	float* d_f = NULL;
	bool ok = gpu_stream_create(&s) && gpu_malloc((void**)&d_f, bytes);
	gpu_tfsf_list* dev = ok ? gpu_tfsf_create(count, target.data(), delay.data(), delta.data(), amp.data(),
											  sig.data(), length, s) : NULL;
	CHECK(ok && dev && gpu_tfsf_max_run(dev) > 1
			  && gpu_tfsf_device_bytes(dev) == gpu_tfsf_bytes_needed(count, gpu_tfsf_targets(dev), length),
		  "TFSF allocation/upload");
	if (!ok || !dev)
		return;

	const unsigned nsteps = steps < 120 ? steps : 120;
	for (int mode = 0; mode < 2; ++mode)
	{
		const int p = periods[mode];
		std::vector<float> ref(nfloats, std::numeric_limits<float>::quiet_NaN());
		for (unsigned n = 0; n < 3; ++n)
			for (unsigned i = 0; i < g.nx; ++i)
				for (unsigned j = 0; j < g.ny; ++j)
					for (unsigned k = 0; k < g.nz; ++k)
						ref[gpu_core_index(g, n, i, j, k)] = (i + j + k) % 7 == 0 ? -0.0f : (float)(r.uniform() - 0.5);
		std::vector<float> dev_h = ref, flt_ref = ref;
		ok = gpu_memcpy_h2d(d_f, dev_h.data(), bytes, s);
		unsigned first_bad = 0, flt_at = 0;
		for (unsigned ts = 0; ok && ts < nsteps; ++ts)
		{
			ok = gpu_tfsf_apply(dev, d_f, ts, p, s) && gpu_memcpy_d2h(dev_h.data(), d_f, bytes, s)
				 && gpu_stream_sync(s);
			unsigned saved = ref_get_mxcsr();
			ref_set_denormal_mode(ftz);
			for (unsigned e = 0; e < count; ++e)
			{
				const unsigned d0 = delay[e], d1 = d0 + 1;
				unsigned i0 = ts < d0 ? 0u : ((ts - d0 >= length && p == 0) ? 0u : ts - d0);
				unsigned i1 = ts < d1 ? 0u : ((ts - d1 >= length && p == 0) ? 0u : ts - d1);
				if (p > 0)
				{
					i0 %= (unsigned)p;
					i1 %= (unsigned)p;
				}
				const unsigned long long idx = target[e];
				ref[idx] = (float)(ref[idx] + (1.0 - delta[e]) * amp[e] * sig[i0]
								   + delta[e] * amp[e] * sig[i1]);
				flt_ref[idx] = flt_ref[idx] + (1.0f - delta[e]) * amp[e] * sig[i0]
							   + delta[e] * amp[e] * sig[i1];
			}
#ifdef REF_HAVE_MXCSR
			_mm_setcsr(saved);
#else
			(void)saved;
#endif
			size_t f0 = 0;
			size_t df = count_diff(ref, dev_h, &f0);
			if (df && !first_bad)
			{
				first_bad = ts + 1;
				printf("  %s timestep %u: differs in %zu floats, first %zu: ref %a gpu %a\n", names[mode], ts, df, f0,
					   ref[f0], dev_h[f0]);
			}
			if (!flt_at && memcmp(flt_ref.data(), dev_h.data(), bytes))
				flt_at = ts + 1;
			flt_ref = ref;
		}
		if (!first_bad)
			printf("  %s (%u entries on %u targets, max_run %u): bitwise IDENTICAL at all %u timesteps\n",
				   names[mode], count, gpu_tfsf_targets(dev), gpu_tfsf_max_run(dev), nsteps);
		CHECK(!first_bad, "%s: GPU differs from reference at timestep %u", names[mode], first_bad - 1);
		printf("  sensitivity (%s): float (1.0f-dd) instead of double (1.0-dd): differs from timestep %d\n",
			   names[mode], (int)flt_at - 1);
		CHECK(flt_at > 0, "%s: inputs did not exercise double promotion", names[mode]);
	}
	gpu_tfsf_destroy(dev);
	gpu_free(d_f);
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

	const Case cases[] = {
		{"gauss", false, 0},		// signal[0] = 0
		{"step", true, 0},			// signal[0] = 1, keeps adding after the end
		{"periodic", false, 23},	// p = period in timesteps
	};
	for (size_t n = 0; n < sizeof(cases) / sizeof(cases[0]); ++n)
		run_case(cases[n], steps, seed + n, ftz);
	run_tfsf(steps, seed, ftz);

	// Empty lists and bad arguments.
	gpu_exc_list* empty = gpu_exc_create(0, NULL, NULL, NULL, NULL, 0, 0);
	CHECK(empty && gpu_exc_targets(empty) == 0 && gpu_exc_apply(empty, NULL, 5, 6, 0), "an empty list is a no-op");
	CHECK(!gpu_exc_apply(empty, NULL, 5, 0, 0), "p = 0 is rejected");
	gpu_status_clear();
	gpu_exc_destroy(empty);

	CHECK(gpu_device_sync(), "final sync");
	printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
	return g_failures ? 1 : 0;
}
