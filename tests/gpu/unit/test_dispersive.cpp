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

// Bitwise test of the Lorentz/Drude voltage ADE kernels (kernels_ext.cu,
// gpu_disp_*) against ref_disp in ref_fdtd.h, the transliterated
// Engine_Ext_LorentzMaterial / Engine_Ext_Dispersive.
//
//   test_dispersive [--device N|pci:BB[:DD]|auto] [--steps N] [--seed S]
//
// Four dispersion orders on a grid whose nz is not a multiple of the
// padding: order 0 with the Lorentz pole term, order 1 without it, order 2
// with the voltage ADE off (skipped by both hooks, so it has no elements on
// the device) and order 3 with the pole term again. Their cell lists
// overlap, so many field values get two or three subtractions, whose order
// matters; the lists are in random order and include the grid faces. Some
// components carry the CPU's "inactive" coefficients (v_int 1, v_ext 0).
// The device elements are built as Engine_GPU_Ext_Dispersive::Upload builds
// them: order-major, then component, then cell.
//
// Each timestep runs the engine's sequence for this extension: the pre
// update on the field before the core update, a stand-in for the core
// update (about half the field values get new random values), then the
// apply. Values include zeros, subnormals and both signs. The field padding
// is NaN, so a stray write would show. After every timestep the device
// field and both states of every element must equal the reference byte for
// byte. Three sensitivity checks fail the test if the inputs stop
// exercising what they are meant to: the field of a reference that
// subtracts the orders last to first, of one with the pre update
// contracted into an FMA, and of one run with the other denormal mode must
// each differ from the device at some step.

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

// A random cell list of about frac of the grid's cells, each cell at most
// once (the CPU's lists come from a loop over the grid), in random order.
static void pick_cells(ref_disp::order& od, const gpu_core_grid& g, double frac, Rng& r)
{
	std::vector<unsigned> cells;
	const unsigned total = g.nx * g.ny * g.nz;
	for (unsigned c = 0; c < total; ++c)
		if (r.uniform() < frac)
			cells.push_back(c);
	for (size_t a = cells.size(); a > 1; --a)
		std::swap(cells[a - 1], cells[r.below((unsigned)a)]);
	for (int n = 0; n < 3; ++n)
		od.pos[n].clear();
	for (size_t c = 0; c < cells.size(); ++c)
	{
		const unsigned x = cells[c] / (g.ny * g.nz), y = cells[c] / g.nz % g.ny, z = cells[c] % g.nz;
		od.pos[0].push_back(x);
		od.pos[1].push_back(y);
		od.pos[2].push_back(z);
	}
}

static void fill_coeff(ref_disp::order& od, Rng& r)
{
	const size_t count = od.pos[0].size();
	for (int n = 0; n < 3; ++n)
	{
		od.v_int[n].resize(count);
		od.v_ext[n].resize(count);
		od.v_lor[n].assign(count, 0.0f);
		od.volt_ADE[n].assign(count, 0.0f);
		od.volt_Lor_ADE[n].assign(count, 0.0f);
		for (size_t i = 0; i < count; ++i)
		{
			const double u = r.uniform();
			if (u < 0.1)
			{
				// a component without the material: the CPU's v_int 1, v_ext 0
				od.v_int[n][i] = 1.0f;
				od.v_ext[n][i] = 0.0f;
			}
			else
			{
				// (2L - dT R)/(2L + dT R): mostly just below 1; decaying
				od.v_int[n][i] = u < 0.15 ? rand_value(r, 1e-3) : (float)(0.95 - 0.9 * r.uniform() * r.uniform());
				// dT/(L + dT R/2) * VI: positive (a few tiny ones of either sign)
				od.v_ext[n][i] = u < 0.2 ? rand_value(r, 1e-3) : (float)(0.4 * r.uniform());
			}
			// dT/C_L/VI: positive; with v_ext > 0 the pair is a damped oscillator
			if (od.lor_on)
				od.v_lor[n][i] = r.uniform() < 0.1 ? rand_value(r, 1e-3) : (float)(0.05 * r.uniform());
		}
	}
}

static void run(unsigned steps, uint64_t seed, bool ftz)
{
	gpu_core_grid g;
	g.nx = 17;
	g.ny = 13;
	g.nz = 37;
	g.nzp = gpu_core_padded_nz(g.nz, 32);
	Rng r(seed);

	ref_disp ref(g);
	ref.orders.resize(4);
	const bool volt_on[4] = {true, true, false, true};
	const bool lor_on[4] = {true, false, true, true};
	const double frac[4] = {0.45, 0.35, 0.3, 0.25};
	for (int o = 0; o < 4; ++o)
	{
		ref.orders[o].volt_on = volt_on[o];
		ref.orders[o].lor_on = lor_on[o];
		pick_cells(ref.orders[o], g, frac[o], r);
		fill_coeff(ref.orders[o], r);
	}

	// The device elements, as Engine_GPU_Ext_Dispersive::Upload makes them;
	// elem[e] remembers (order, component, cell) for the state comparison.
	struct elem_ref { int o, n; unsigned i; };
	std::vector<elem_ref> elem;
	std::vector<unsigned long long> target;
	std::vector<float> v_int, v_ext, v_lor;
	std::vector<unsigned char> lor;
	for (int o = 0; o < 4; ++o)
	{
		const ref_disp::order& od = ref.orders[o];
		if (!od.volt_on)
			continue;
		for (int n = 0; n < 3; ++n)
			for (unsigned i = 0; i < od.pos[0].size(); ++i)
			{
				elem.push_back(elem_ref{o, n, i});
				target.push_back(ref.at(n, od, i));
				v_int.push_back(od.v_int[n][i]);
				v_ext.push_back(od.v_ext[n][i]);
				v_lor.push_back(od.lor_on ? od.v_lor[n][i] : 0.0f);
				lor.push_back(od.lor_on ? 1 : 0);
			}
	}
	const unsigned count = (unsigned)elem.size();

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
	gpu_disp* dev = ok ? gpu_disp_create(count, target.data(), v_int.data(), v_ext.data(), v_lor.data(), lor.data(), s)
					   : NULL;
	ok = ok && dev;
	CHECK(ok, "allocation/upload");
	if (!ok)
		return;
	CHECK(gpu_disp_device_bytes(dev) <= gpu_disp_bytes_needed(count, count, true)
			  && gpu_disp_device_bytes(dev) == gpu_disp_bytes_needed(count, gpu_disp_targets(dev), true),
		  "device bytes %zu vs gpu_disp_bytes_needed", gpu_disp_device_bytes(dev));
	printf("%u elements in 3 active orders (2 with the pole term) on %u field values of a %ux%ux%u grid "
		   "(padded nz %u), up to %u per value, %u steps\n", count, gpu_disp_targets(dev), g.nx, g.ny, g.nz, g.nzp,
		   gpu_disp_max_run(dev), steps);
	CHECK(gpu_disp_count(dev) == count, "element count");
	CHECK(gpu_disp_max_run(dev) == 3, "the lists overlap so that some value has 3 elements (max run %u)",
		  gpu_disp_max_run(dev));
	unsigned nlor = 0;
	for (size_t e = 0; e < lor.size(); ++e)
		nlor += lor[e];
	CHECK(gpu_disp_lor_count(dev) == nlor && nlor > 0, "pole-term elements %u, expected %u", gpu_disp_lor_count(dev),
		  nlor);

	ref_disp rev = ref, fused = ref, other = ref;
	rev.reverse_apply = true;
	fused.fused = true;

	std::vector<float> ref_v = volt, rev_v = volt, fused_v = volt, other_v = volt, dev_v(volt.size());
	std::vector<float> a(count), l(count);
	unsigned first_bad = 0, rev_at = 0, fused_at = 0, other_at = 0;
	double max_a = 0, max_l = 0;
	for (unsigned ts = 0; ts < steps; ++ts)
	{
		// The field before the voltage update: what the apply wrote last
		// step, partly replaced (as if other updates had run since).
		volt = ref_v;
		stir_field(volt, g, r);
		std::vector<float> core = volt;
		stir_field(core, g, r);	// the "core update"

		ok = gpu_memcpy_h2d(d_volt, volt.data(), bytes, s) && gpu_disp_pre(dev, d_volt, s)
			 && gpu_memcpy_h2d(d_volt, core.data(), bytes, s) && gpu_disp_apply(dev, d_volt, s)
			 && gpu_memcpy_d2h(dev_v.data(), d_volt, bytes, s) && gpu_stream_sync(s)
			 && gpu_disp_download_state(dev, a.data(), l.data(), s);
		CHECK(ok, "timestep %u: kernel or read-back", ts);
		if (!ok)
			break;

		unsigned saved = ref_get_mxcsr();
		ref_set_denormal_mode(ftz);
		ref.pre(volt.data());
		ref_v = core;
		ref.apply(ref_v.data());
		rev.pre(volt.data());
		rev_v = core;
		rev.apply(rev_v.data());
		fused.pre(volt.data());
		fused_v = core;
		fused.apply(fused_v.data());
		ref_set_denormal_mode(!ftz);
		other.pre(volt.data());
		other_v = core;
		other.apply(other_v.data());
#ifdef REF_HAVE_MXCSR
		_mm_setcsr(saved);
#else
		(void)saved;
#endif

		size_t f0 = 0;
		size_t dv = count_diff(ref_v.data(), dev_v.data(), volt.size(), &f0);
		size_t da = 0, dl = 0, fa = 0, fl = 0;
		for (unsigned e = 0; e < count; ++e)
		{
			const ref_disp::order& od = ref.orders[elem[e].o];
			const float ra = od.volt_ADE[elem[e].n][elem[e].i];
			const float rl = od.lor_on ? od.volt_Lor_ADE[elem[e].n][elem[e].i] : 0.0f;
			if (memcmp(&ra, &a[e], 4) && da++ == 0)
				fa = e;
			if (memcmp(&rl, &l[e], 4) && dl++ == 0)
				fl = e;
			max_a = std::max(max_a, (double)std::fabs(a[e]));
			max_l = std::max(max_l, (double)std::fabs(l[e]));
		}
		if ((dv || da || dl) && !first_bad)
		{
			first_bad = ts + 1;
			if (dv)
				printf("  timestep %u: volt differs in %zu floats, first at index %zu: ref %a, gpu %a\n", ts, dv, f0,
					   ref_v[f0], dev_v[f0]);
			if (da)
				printf("  timestep %u: volt_ADE differs in %zu elements, first %zu (order %d)\n", ts, da, fa,
					   elem[fa].o);
			if (dl)
				printf("  timestep %u: volt_Lor_ADE differs in %zu elements, first %zu (order %d)\n", ts, dl, fl,
					   elem[fl].o);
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
			printf("  bitwise IDENTICAL to the reference at all %u timesteps (field with padding, volt_ADE and "
				   "volt_Lor_ADE of all %u elements)\n", steps, count);
		CHECK(!first_bad, "GPU differs from the reference from timestep %u on", first_bad - 1);
		printf("  state stays finite: max |volt_ADE| = %g, max |volt_Lor_ADE| = %g\n", max_a, max_l);
		CHECK(std::isfinite(max_a) && max_a > 0 && std::isfinite(max_l) && max_l > 0, "the state is %g / %g", max_a,
			  max_l);
		printf("  sensitivity: orders subtracted last to first: differs from timestep %d\n", (int)rev_at - 1);
		printf("  sensitivity: pre update contracted into an FMA: differs from timestep %d\n", (int)fused_at - 1);
		printf("  sensitivity: other denormal mode (FTZ|DAZ %s): differs from timestep %d\n", ftz ? "OFF" : "ON",
			   (int)other_at - 1);
		CHECK(rev_at > 0, "the lists do not exercise the order of the subtractions");
		CHECK(fused_at > 0, "the inputs do not exercise the rounding of the pre update");
		CHECK(other_at > 0, "the inputs do not exercise the denormal mode");
	}
	gpu_disp_destroy(dev);
	gpu_free(d_volt);
	gpu_stream_destroy(s);
}

// Without any pole term the device keeps no volt_Lor_ADE and runs the
// other kernel variant; a short run of a single order must match too.
static void run_no_pole(unsigned steps, uint64_t seed, bool ftz)
{
	gpu_core_grid g;
	g.nx = 9;
	g.ny = 11;
	g.nz = 33;
	g.nzp = gpu_core_padded_nz(g.nz, 32);
	Rng r(seed ^ 0x5555);
	ref_disp ref(g);
	ref.orders.resize(2);
	for (int o = 0; o < 2; ++o)
	{
		ref.orders[o].volt_on = true;
		ref.orders[o].lor_on = false;
		pick_cells(ref.orders[o], g, 0.5, r);
		fill_coeff(ref.orders[o], r);
	}
	// the conducting sheet's shape: both orders on the same cells
	ref.orders[1].pos[0] = ref.orders[0].pos[0];
	ref.orders[1].pos[1] = ref.orders[0].pos[1];
	ref.orders[1].pos[2] = ref.orders[0].pos[2];
	fill_coeff(ref.orders[1], r);
	std::vector<unsigned long long> target;
	std::vector<float> v_int, v_ext;
	for (int o = 0; o < 2; ++o)
		for (int n = 0; n < 3; ++n)
			for (unsigned i = 0; i < ref.orders[o].pos[0].size(); ++i)
			{
				target.push_back(ref.at(n, ref.orders[o], i));
				v_int.push_back(ref.orders[o].v_int[n][i]);
				v_ext.push_back(ref.orders[o].v_ext[n][i]);
			}
	const unsigned count = (unsigned)target.size();
	std::vector<float> volt(gpu_core_array_size(g), std::numeric_limits<float>::quiet_NaN());
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < g.nx; ++i)
			for (unsigned j = 0; j < g.ny; ++j)
				for (unsigned k = 0; k < g.nz; ++k)
					volt[gpu_core_index(g, n, i, j, k)] = rand_value(r, 1.0);
	const size_t bytes = volt.size() * sizeof(float);
	gpu_stream_t s = 0;
	float* d_volt = NULL;
	bool ok = gpu_stream_create(&s) && gpu_malloc((void**)&d_volt, bytes);
	gpu_disp* dev = ok ? gpu_disp_create(count, target.data(), v_int.data(), v_ext.data(), NULL, NULL, s) : NULL;
	ok = ok && dev;
	CHECK(ok && gpu_disp_device_bytes(dev) == gpu_disp_bytes_needed(count, count / 2, false)
			  && gpu_disp_targets(dev) == count / 2 && gpu_disp_max_run(dev) == 2 && gpu_disp_lor_count(dev) == 0,
		  "no pole term: upload, bytes, targets");
	std::vector<float> ref_v = volt, dev_v(volt.size()), a(count), l(count);
	unsigned bad = 0;
	for (unsigned ts = 0; ok && ts < steps; ++ts)
	{
		volt = ref_v;
		stir_field(volt, g, r);
		std::vector<float> core = volt;
		stir_field(core, g, r);
		ok = gpu_memcpy_h2d(d_volt, volt.data(), bytes, s) && gpu_disp_pre(dev, d_volt, s)
			 && gpu_memcpy_h2d(d_volt, core.data(), bytes, s) && gpu_disp_apply(dev, d_volt, s)
			 && gpu_memcpy_d2h(dev_v.data(), d_volt, bytes, s) && gpu_stream_sync(s)
			 && gpu_disp_download_state(dev, a.data(), l.data(), s);
		unsigned saved = ref_get_mxcsr();
		ref_set_denormal_mode(ftz);
		ref.pre(volt.data());
		ref_v = core;
		ref.apply(ref_v.data());
#ifdef REF_HAVE_MXCSR
		_mm_setcsr(saved);
#else
		(void)saved;
#endif
		unsigned e = 0;
		bool same = !memcmp(ref_v.data(), dev_v.data(), bytes);
		for (int o = 0; o < 2; ++o)
			for (int n = 0; n < 3; ++n)
				for (unsigned i = 0; i < ref.orders[o].pos[0].size(); ++i, ++e)
					same = same && !memcmp(&ref.orders[o].volt_ADE[n][i], &a[e], 4) && l[e] == 0.0f;
		if (!same && !bad)
			bad = ts + 1;
	}
	CHECK(ok, "no pole term: kernels or read-back");
	if (ok)
		printf("  without the pole term (two orders on the same %zu cells, the conducting sheet's shape): %s at all "
			   "%u timesteps\n", ref.orders[0].pos[0].size(), bad ? "DIFFERENT" : "bitwise IDENTICAL", steps);
	CHECK(!bad, "no pole term: GPU differs from the reference from timestep %u on", bad - 1);
	gpu_disp_destroy(dev);
	gpu_free(d_volt);
	gpu_stream_destroy(s);
}

static void run_debye(unsigned steps, uint64_t seed, bool ftz)
{
	Rng r(seed ^ 0x4445425945ULL);
	gpu_core_grid g = {11, 13, 17, gpu_core_padded_nz(17)};
	const unsigned poles = 3;
	const unsigned cells = 120;
	std::vector<unsigned> px(cells), py(cells), pz(cells);
	std::vector<unsigned char> used((size_t)g.nx * g.ny * g.nz, 0);
	for (unsigned i = 0; i < cells; ++i)
	{
		unsigned x, y, z;
		do
		{
			x = r.below(g.nx);
			y = r.below(g.ny);
			z = r.below(g.nz);
		} while (used[(x * g.ny + y) * g.nz + z]);
		used[(x * g.ny + y) * g.nz + z] = 1;
		px[i] = x;
		py[i] = y;
		pz[i] = z;
	}
	const unsigned count = 3 * cells;
	std::vector<unsigned long long> target(count);
	std::vector<float> solve(count), relax((size_t)poles * count), drive((size_t)poles * count);
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < cells; ++i)
		{
			const unsigned e = n * cells + i;
			target[e] = gpu_core_index(g, n, px[i], py[i], pz[i]);
			float ssum = 0.0f;
			for (unsigned o = 0; o < poles; ++o)
			{
				const float rel = (float)(-0.5 + 1.45 * r.uniform());
				const float drv = (float)(0.05 + 0.8 * r.uniform());
				relax[(size_t)o * count + e] = rel;
				drive[(size_t)o * count + e] = drv;
				ssum += drv;
			}
			solve[e] = 1.0f / (1.0f + ssum);
		}
	gpu_stream_t s = 0;
	CHECK(gpu_stream_create(&s), "debye: stream create");
	gpu_debye* dev = gpu_debye_create(count, poles, target.data(), solve.data(), relax.data(), drive.data(), s);
	CHECK(dev != NULL && gpu_debye_count(dev) == count && gpu_debye_poles(dev) == poles, "debye: upload");
	if (!dev)
	{
		gpu_stream_destroy(s);
		return;
	}
	const size_t bytes = gpu_core_array_size(g) * sizeof(float);
	float* d_volt = NULL;
	CHECK(gpu_malloc((void**)&d_volt, bytes), "debye: volt alloc");
	std::vector<float> volt(gpu_core_array_size(g), std::numeric_limits<float>::quiet_NaN());
	for (unsigned n = 0; n < 3; ++n)
		for (unsigned i = 0; i < g.nx; ++i)
			for (unsigned j = 0; j < g.ny; ++j)
				for (unsigned k = 0; k < g.nz; ++k)
					volt[gpu_core_index(g, n, i, j, k)] = rand_value(r, 1.0);
	std::vector<float> ref_v = volt, dev_v(volt.size());
	std::vector<float> ref_pole((size_t)poles * count, 0.0f), ref_pre(count, 0.0f), ref_ade(count, 0.0f);
	std::vector<float> dev_pole((size_t)poles * count), dev_pre(count), dev_ade(count);
	unsigned bad = 0;
	bool ok = true;
	for (unsigned ts = 0; ok && ts < steps; ++ts)
	{
		volt = ref_v;
		stir_field(volt, g, r);
		std::vector<float> core = volt;
		stir_field(core, g, r);
		ok = gpu_memcpy_h2d(d_volt, volt.data(), bytes, s) && gpu_debye_pre(dev, d_volt, s)
			 && gpu_memcpy_h2d(d_volt, core.data(), bytes, s) && gpu_debye_post(dev, d_volt, s)
			 && gpu_debye_apply(dev, d_volt, s) && gpu_memcpy_d2h(dev_v.data(), d_volt, bytes, s)
			 && gpu_stream_sync(s) && gpu_debye_download_state(dev, dev_pole.data(), dev_pre.data(), dev_ade.data(), s);
		unsigned saved = ref_get_mxcsr();
		ref_set_denormal_mode(ftz);
		for (unsigned e = 0; e < count; ++e)
		{
			float v = volt[target[e]], pre = 0.0f;
			for (unsigned o = 0; o < poles; ++o)
			{
				const size_t idx = (size_t)o * count + e;
				float w = relax[idx] * ref_pole[idx] + drive[idx] * v;
				pre += w - ref_pole[idx];
				ref_pole[idx] = w;
			}
			ref_pre[e] = pre;
		}
		ref_v = core;
		for (unsigned e = 0; e < count; ++e)
		{
			float v_raw = ref_v[target[e]];
			float v = (v_raw - ref_pre[e]) * solve[e];
			ref_ade[e] = v_raw - v;
			for (unsigned o = 0; o < poles; ++o)
			{
				const size_t idx = (size_t)o * count + e;
				ref_pole[idx] += drive[idx] * v;
			}
		}
		for (unsigned e = 0; e < count; ++e)
			ref_v[target[e]] = ref_v[target[e]] - ref_ade[e];
#ifdef REF_HAVE_MXCSR
		_mm_setcsr(saved);
#else
		(void)saved;
#endif
		bool same = !memcmp(ref_v.data(), dev_v.data(), bytes)
					&& !memcmp(ref_pole.data(), dev_pole.data(), ref_pole.size() * sizeof(float))
					&& !memcmp(ref_pre.data(), dev_pre.data(), ref_pre.size() * sizeof(float))
					&& !memcmp(ref_ade.data(), dev_ade.data(), ref_ade.size() * sizeof(float));
		if (!same && !bad)
			bad = ts + 1;
	}
	CHECK(ok, "debye: kernels or read-back");
	if (ok)
		printf("  Debye (%u poles, %u cells): %s at all %u timesteps\n", poles, cells,
			   bad ? "DIFFERENT" : "bitwise IDENTICAL", steps);
	CHECK(!bad, "debye: GPU differs from the reference from timestep %u on", bad - 1);
	gpu_debye_destroy(dev);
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
	run_no_pole(steps < 100 ? steps : 100, seed, ftz);
	run_debye(steps < 100 ? steps : 100, seed, ftz);

	// An empty list is fine; inconsistent arguments and NULL objects are not.
	gpu_disp* empty = gpu_disp_create(0, NULL, NULL, NULL, NULL, NULL, 0);
	float dummy = 0;
	CHECK(empty && gpu_disp_count(empty) == 0 && gpu_disp_device_bytes(empty) == 0
			  && gpu_disp_pre(empty, &dummy, 0) && gpu_disp_apply(empty, &dummy, 0),
		  "an empty list is accepted and does nothing");
	gpu_disp_destroy(empty);
	unsigned long long t1 = 0;
	float c1 = 0.5f;
	unsigned char f1 = 1;
	CHECK(!gpu_disp_create(1, &t1, &c1, &c1, &c1, NULL, 0), "v_lor without lor is rejected");
	CHECK(!gpu_disp_create(1, &t1, &c1, &c1, NULL, &f1, 0), "lor without v_lor is rejected");
	CHECK(!gpu_disp_create(1, NULL, &c1, &c1, NULL, NULL, 0), "missing targets are rejected");
	CHECK(!gpu_disp_pre(NULL, &dummy, 0) && !gpu_disp_apply(NULL, &dummy, 0), "a NULL object is rejected");
	gpu_status_clear();

	CHECK(gpu_device_sync(), "final sync");
	printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
	return g_failures ? 1 : 0;
}
