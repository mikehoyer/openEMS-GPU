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

// Bitwise test of the Mur ABC kernels (kernels_ext.cu, gpu_mur_*) against
// ref_mur in ref_fdtd.h, the transliterated Engine_Ext_Mur_ABC.
//
//   test_mur [--device N|pci:BB[:DD]|auto] [--steps N] [--seed S]
//
// All six faces of a grid whose nz is not a multiple of the padding are
// active, so faces share edges (x-min and y-min both write Vz on the line
// i = j = 0, and so on) and the z faces sit on k = 0 and k = nz-1. Each
// timestep runs the engine's sequence: pre hooks in reverse list order,
// a stand-in for the core update (about half the field values get new
// random values, the rest keep what the faces wrote), post hooks and apply
// hooks in list order. Values include zeros, subnormals and both signs;
// coefficients are in (-1, 1) like real Mur coefficients, with zeros and
// subnormals mixed in. The field padding is NaN, so a stray write would
// show. After every timestep the device field and the state of every face
// must equal the reference byte for byte. Three sensitivity checks fail the
// test if the inputs stop exercising what they are meant to: the field of a
// reference that applies the faces in reverse order (the shared edges), of
// one with the pre update contracted into an FMA, and of one run with the
// other denormal mode must each differ from the device at some step.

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
static float rand_value(Rng& r, double scale)
{
	double u = r.uniform();
	bool neg = r.coin();
	if (u < 0.05)
		return neg ? -0.0f : 0.0f;
	if (u < 0.12)
		return subnormal(r, neg);
	if (u < 0.17)
		return (float)std::ldexp(neg ? -1.0 - r.uniform() : 1.0 + r.uniform(), -125);
	return (float)(scale * (neg ? -r.uniform() : r.uniform()));
}

// New random values at about half the field values (never the padding).
static void stir_field(std::vector<float>& a, const gpu_core_grid& g, Rng& r)
{
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < g.nx; ++i)
			for (unsigned j = 0; j < g.ny; ++j)
				for (unsigned k = 0; k < g.nz; ++k)
					if (r.coin())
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

// One reference engine: the faces in list order.
struct RefSet
{
	std::vector<ref_mur> faces;
	bool reverse_apply;
	RefSet() : reverse_apply(false) {}
	void pre(const float* v)
	{
		for (size_t n = faces.size(); n-- > 0;)
			faces[n].pre(v);
	}
	void post(const float* v)
	{
		for (size_t n = 0; n < faces.size(); ++n)
			faces[n].post(v);
	}
	void apply(float* v)
	{
		for (size_t m = 0; m < faces.size(); ++m)
			faces[reverse_apply ? faces.size() - 1 - m : m].apply(v);
	}
};

static void run(unsigned steps, uint64_t seed, bool ftz)
{
	gpu_core_grid g;
	g.nx = 17;
	g.ny = 13;
	g.nz = 37;
	g.nzp = gpu_core_padded_nz(g.nz, 32);
	const unsigned lines[3] = {g.nx, g.ny, g.nz};
	Rng r(seed);

	// Six faces, in the order x-min, x-max, y-min, ... (the operator's
	// order of the boundary conditions).
	std::vector<gpu_mur_face> face(6);
	std::vector<std::vector<float> > coeff(12);
	for (unsigned f = 0; f < 6; ++f)
	{
		gpu_mur_face& m = face[f];
		m.ny = f / 2;
		bool top = f % 2;
		m.line = top ? lines[m.ny] - 1 : 0;
		m.shift = top ? lines[m.ny] - 2 : 1;
		m.num[0] = lines[(m.ny + 1) % 3];
		m.num[1] = lines[(m.ny + 2) % 3];
		for (int c = 0; c < 2; ++c)
		{
			std::vector<float>& a = coeff[2 * f + c];
			a.resize((size_t)m.num[0] * m.num[1]);
			for (size_t x = 0; x < a.size(); ++x)
			{
				double u = r.uniform();
				// mostly negative, like (c0*dT - delta)/(c0*dT + delta)
				a[x] = u < 0.08 ? rand_value(r, 1e-3) : (float)(-0.95 + 1.9 * r.uniform() * r.uniform());
			}
		}
		m.coeff_nyP = coeff[2 * f].data();
		m.coeff_nyPP = coeff[2 * f + 1].data();
	}

	std::vector<float> volt(gpu_core_array_size(g), std::numeric_limits<float>::quiet_NaN());
	const size_t bytes = volt.size() * sizeof(float);
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < g.nx; ++i)
			for (unsigned j = 0; j < g.ny; ++j)
				for (unsigned k = 0; k < g.nz; ++k)
					volt[gpu_core_index(g, n, i, j, k)] = rand_value(r, 1.0);

	gpu_stream_t s = 0;
	float* d_volt = NULL;
	bool ok = gpu_stream_create(&s) && gpu_malloc((void**)&d_volt, bytes);
	std::vector<gpu_mur*> dev(6, (gpu_mur*)NULL);
	for (unsigned f = 0; ok && f < 6; ++f)
	{
		dev[f] = gpu_mur_create(g, face[f], s);
		ok = dev[f] != NULL;
		ok = ok && gpu_mur_device_bytes(dev[f]) == gpu_mur_bytes_needed(face[f].num[0], face[f].num[1]);
	}
	CHECK(ok, "allocation/upload, or device bytes != gpu_mur_bytes_needed");
	if (!ok)
		return;
	printf("6 Mur faces on a %ux%ux%u grid (padded nz %u), %u steps\n", g.nx, g.ny, g.nz, g.nzp, steps);

	RefSet ref, rev, fused, other;
	for (unsigned f = 0; f < 6; ++f)
		ref.faces.push_back(ref_mur(g, face[f]));
	rev = fused = other = ref;
	rev.reverse_apply = true;
	for (unsigned f = 0; f < 6; ++f)
		fused.faces[f].fused = true;

	std::vector<float> ref_v = volt, rev_v = volt, fused_v = volt, other_v = volt, dev_v(volt.size());
	std::vector<float> sP, sPP;
	unsigned first_bad = 0, rev_at = 0, fused_at = 0, other_at = 0;
	double max_abs = 0;
	for (unsigned ts = 0; ts < steps; ++ts)
	{
		// The field before the voltage update: what the faces wrote last
		// step, partly replaced (as if other updates had run since).
		volt = ref_v;
		stir_field(volt, g, r);
		std::vector<float> core = volt;
		stir_field(core, g, r);	// the "core update"

		ok = gpu_memcpy_h2d(d_volt, volt.data(), bytes, s);
		for (int f = 5; ok && f >= 0; --f)
			ok = gpu_mur_pre(dev[f], d_volt, s);
		ok = ok && gpu_memcpy_h2d(d_volt, core.data(), bytes, s);
		for (int f = 0; ok && f < 6; ++f)
			ok = gpu_mur_post(dev[f], d_volt, s);
		for (int f = 0; ok && f < 6; ++f)
			ok = gpu_mur_apply(dev[f], d_volt, s);
		ok = ok && gpu_memcpy_d2h(dev_v.data(), d_volt, bytes, s) && gpu_stream_sync(s);
		CHECK(ok, "timestep %u: kernel or read-back", ts);
		if (!ok)
			break;

		unsigned saved = ref_get_mxcsr();
		ref_set_denormal_mode(ftz);
		ref.pre(volt.data());
		ref_v = core;
		ref.post(ref_v.data());
		ref.apply(ref_v.data());
		rev.pre(volt.data());
		rev_v = core;
		rev.post(rev_v.data());
		rev.apply(rev_v.data());
		fused.pre(volt.data());
		fused_v = core;
		fused.post(fused_v.data());
		fused.apply(fused_v.data());
		ref_set_denormal_mode(!ftz);
		other.pre(volt.data());
		other_v = core;
		other.post(other_v.data());
		other.apply(other_v.data());
#ifdef REF_HAVE_MXCSR
		_mm_setcsr(saved);
#else
		(void)saved;
#endif

		size_t f0 = 0;
		size_t dv = count_diff(ref_v.data(), dev_v.data(), volt.size(), &f0);
		std::string what;
		for (unsigned f = 0; f < 6; ++f)
		{
			const size_t n = ref.faces[f].sP.size();
			sP.resize(n);
			sPP.resize(n);
			if (!gpu_mur_download_state(dev[f], sP.data(), sPP.data(), s))
			{
				CHECK(false, "timestep %u: state read-back of face %u", ts, f);
				break;
			}
			size_t ff = 0, d;
			if (what.empty() && (d = count_diff(ref.faces[f].sP.data(), sP.data(), n, &ff)))
				what = "face " + std::to_string(f) + " state nyP differs in " + std::to_string(d)
					   + " values, first " + std::to_string(ff);
			if (what.empty() && (d = count_diff(ref.faces[f].sPP.data(), sPP.data(), n, &ff)))
				what = "face " + std::to_string(f) + " state nyPP differs in " + std::to_string(d)
					   + " values, first " + std::to_string(ff);
			for (size_t x = 0; x < n; ++x)
				max_abs = std::max(max_abs, (double)std::max(std::fabs(sP[x]), std::fabs(sPP[x])));
		}
		if ((dv || !what.empty()) && !first_bad)
		{
			first_bad = ts + 1;
			if (dv)
				printf("  timestep %u: volt differs in %zu floats, first at index %zu: ref %a, gpu %a\n", ts, dv, f0,
					   ref_v[f0], dev_v[f0]);
			if (!what.empty())
				printf("  timestep %u: %s\n", ts, what.c_str());
		}
		if (!rev_at && memcmp(rev_v.data(), dev_v.data(), bytes))
			rev_at = ts + 1;
		if (!fused_at && memcmp(fused_v.data(), dev_v.data(), bytes))
			fused_at = ts + 1;
		if (!other_at && memcmp(other_v.data(), dev_v.data(), bytes))
			other_at = ts + 1;
		// keep the mutants on the device's trajectory, so each step tests
		// the mutation alone
		rev_v = fused_v = other_v = ref_v;
	}
	if (ok)
	{
		if (!first_bad)
			printf("  bitwise IDENTICAL to the reference at all %u timesteps (field with padding, both states of "
				   "all 6 faces)\n", steps);
		CHECK(!first_bad, "GPU differs from the reference from timestep %u on", first_bad - 1);
		printf("  state stays finite: max |S| = %g\n", max_abs);
		CHECK(std::isfinite(max_abs) && max_abs > 0, "the state is %g", max_abs);
		printf("  sensitivity: faces applied in reverse order: differs from timestep %d\n", (int)rev_at - 1);
		printf("  sensitivity: pre update contracted into an FMA: differs from timestep %d\n", (int)fused_at - 1);
		printf("  sensitivity: other denormal mode (FTZ|DAZ %s): differs from timestep %d\n", ftz ? "OFF" : "ON",
			   (int)other_at - 1);
		CHECK(rev_at > 0, "the faces do not exercise the order on shared edges");
		CHECK(fused_at > 0, "the inputs do not exercise the rounding of the pre update");
		CHECK(other_at > 0, "the inputs do not exercise the denormal mode");
	}
	for (unsigned f = 0; f < 6; ++f)
		gpu_mur_destroy(dev[f]);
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

	// Bad faces are rejected, and so are NULL objects.
	gpu_core_grid g;
	g.nx = 4;
	g.ny = 5;
	g.nz = 6;
	g.nzp = gpu_core_padded_nz(g.nz, 32);
	std::vector<float> c(64, 0.0f);
	gpu_mur_face f;
	f.ny = 0;
	f.line = 0;
	f.shift = 1;
	f.num[0] = 5;
	f.num[1] = 6;
	f.coeff_nyP = f.coeff_nyPP = c.data();
	gpu_mur* ok_face = gpu_mur_create(g, f, 0);
	CHECK(ok_face && gpu_mur_device_bytes(ok_face) == gpu_mur_bytes_needed(5, 6), "a valid small face");
	gpu_mur_destroy(ok_face);
	gpu_mur_face bad = f;
	bad.ny = 3;
	CHECK(!gpu_mur_create(g, bad, 0), "axis 3 is rejected");
	bad = f;
	bad.num[1] = 5;
	CHECK(!gpu_mur_create(g, bad, 0), "a face that does not span the grid is rejected");
	bad = f;
	bad.line = 4;
	CHECK(!gpu_mur_create(g, bad, 0), "a line outside the grid is rejected");
	bad = f;
	bad.coeff_nyPP = NULL;
	CHECK(!gpu_mur_create(g, bad, 0), "missing coefficients are rejected");
	CHECK(!gpu_mur_pre(NULL, NULL, 0) && !gpu_mur_post(NULL, NULL, 0) && !gpu_mur_apply(NULL, NULL, 0),
		  "a NULL face is rejected");
	gpu_status_clear();

	CHECK(gpu_device_sync(), "final sync");
	printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
	return g_failures ? 1 : 0;
}
