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

// Bitwise test of the frequency-domain dump kernels (kernels_fd.cu,
// gpu_fd_*) against ref_fd_* in ref_fdtd.h, the transliterated
// Engine_Interface_FDTD interpolation and ProcessFieldsFD accumulation.
//
//   test_fd [--device N|pci:BB[:DD]|auto] [--samples N] [--seed S]
//   test_fd [--device ...] --bench NXxNYxNZ [--freqs F] [--pml P] [--repeat R] [--max-ms M]
//
// Test mode: on a grid whose nz is not a multiple of the padding, with
// random non-uniform edge lengths (some of them 0) for the primary and the
// dual mesh, E and H dumps with each interpolation (none, node, cell), each
// as the whole grid (every boundary branch), a one-line face and a scattered
// list of lines, record --samples samples of random fields (zeros, both
// signs, subnormals, tiny normals; the padding is NaN, so a stray read
// would show) with random phasors at 5 frequencies. Midway, one dump is
// read back (a flush with a part-filled batch). The accumulators of every
// dump and frequency must equal the reference byte for byte (NaN equals
// NaN), and a reference that sums the samples of a batch before adding them
// must differ (the order of the accumulation is exercised).
//
// A td probe then records one sample with the phasor 1 for each field and
// interpolation, so the accumulator is the interpolated field itself, and
// compares it byte for byte. Its sensitivity checks fail the test if the
// inputs stop exercising what they are meant to: references with the
// two-tap programs contracted into an FMA, with value * (1/delta) instead
// of value / delta (both made visible after the rounding to float by
// crafted edge lengths and values), and run with the other denormal mode
// must each differ from the device somewhere.
//
// Bench mode: an NF2FF box (the six faces of the grid, P lines in from each
// boundary, E and H, node interpolation, F frequencies) on an NX x NY x NZ
// grid; prints the device time of one FD sample of all twelve dumps (the
// accumulation of a batch spread over its samples) and fails above --max-ms.

#include "gpu_backend.h"
#include "gpu_test_device.h"
#include "ref_fdtd.h"

#include <chrono>
#include <cmath>
#include <complex>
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
	if (u < 0.10)
		return subnormal(r, neg);
	if (u < 0.15)
		return (float)std::ldexp(neg ? -1.0 - r.uniform() : 1.0 + r.uniform(), -126 + (int)r.below(6));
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

// Edge lengths of a non-uniform mesh in metres, a few of them 0 (never two
// in a row: the CPU's two-tap weights would be 0/0).
static std::vector<double> rand_lengths(unsigned lines, Rng& r)
{
	std::vector<double> l(lines);
	for (unsigned p = 0; p < lines; ++p)
	{
		bool zero = r.uniform() < 0.1 && (p == 0 || l[p - 1] != 0);
		l[p] = zero ? 0.0 : 1e-4 * (1.0 + 30.0 * r.uniform() * r.uniform());
	}
	return l;
}

static bool same_float(float a, float b)
{
	return !memcmp(&a, &b, 4) || (std::isnan(a) && std::isnan(b));
}

// values (re and im) of a that differ from b
static size_t count_diff(const float* a, const float* b, size_t n, size_t* first)
{
	size_t nd = 0;
	for (size_t x = 0; x < n; ++x)
		if (!same_float(a[x], b[x]))
		{
			if (nd++ == 0)
				*first = x;
		}
	return nd;
}

struct Dump
{
	std::string name;
	int field, interp;
	unsigned num[3];
	std::vector<unsigned> pos[3];
	gpu_fd* dev;
	size_t count;
	// reference accumulators, [nf][count]
	std::vector<std::vector<std::complex<float> > > ref, fma, recip, other, batched;
	std::vector<std::complex<float> > batch_sum;	// the batched variant's pending sums, [nf][count]
	Dump() : field(0), interp(0), dev(NULL), count(0) {}
};

static const char* INTERP_NAME[3] = {"none", "node", "cell"};

static void add_dump(std::vector<Dump>& dumps, int field, int interp, const char* what, const unsigned* lines,
					 const std::vector<unsigned>* pos)
{
	Dump d;
	d.name = std::string(field ? "H " : "E ") + INTERP_NAME[interp] + " " + what;
	d.field = field;
	d.interp = interp;
	for (int n = 0; n < 3; ++n)
	{
		d.pos[n] = pos[n];
		d.num[n] = (unsigned)pos[n].size();
		for (size_t k = 0; k < pos[n].size(); ++k)
			if (pos[n][k] >= lines[n])
				printf("bad test setup\n");
	}
	d.count = (size_t)3 * d.num[0] * d.num[1] * d.num[2];
	dumps.push_back(d);
}

static void run(unsigned samples, uint64_t seed, bool ftz)
{
	gpu_core_grid g;
	g.nx = 13;
	g.ny = 11;
	g.nz = 37;
	g.nzp = gpu_core_padded_nz(g.nz, 32);
	const unsigned lines[3] = {g.nx, g.ny, g.nz};
	const unsigned nf = 5;
	Rng r(seed);

	std::vector<double> len[3], dlen[3], wa[2][3], wb[2][3];
	for (int n = 0; n < 3; ++n)
	{
		len[n] = rand_lengths(lines[n], r);
		dlen[n] = rand_lengths(lines[n], r);
		for (int f = 0; f < 2; ++f)
		{
			wa[f][n].resize(lines[n]);
			wb[f][n].resize(lines[n]);
			gpu_fd_weights(f, lines[n], (f ? dlen : len)[n].data(), wa[f][n].data(), wb[f][n].data());
		}
	}

	// dumps: the whole grid, a one-line face, scattered lines incl. boundaries
	std::vector<Dump> dumps;
	for (int field = 0; field < 2; ++field)
		for (int interp = 0; interp < 3; ++interp)
		{
			std::vector<unsigned> pos[3];
			for (int n = 0; n < 3; ++n)
				for (unsigned p = 0; p < lines[n]; ++p)
					pos[n].push_back(p);
			add_dump(dumps, field, interp, "whole grid", lines, pos);
			pos[0].assign(1, interp == 1 ? lines[0] - 1 : 3);
			add_dump(dumps, field, interp, "x face", lines, pos);
			for (int n = 0; n < 3; ++n)
			{
				pos[n].clear();
				pos[n].push_back(lines[n] - 1);
				for (unsigned p = 0; p < lines[n]; p += 1 + r.below(4))
					pos[n].push_back(p);
			}
			add_dump(dumps, field, interp, "scattered lines", lines, pos);
		}

	gpu_stream_t s = 0;
	float *d_volt = NULL, *d_curr = NULL;
	const size_t bytes = gpu_core_array_size(g) * sizeof(float);
	bool ok = gpu_stream_create(&s) && gpu_malloc((void**)&d_volt, bytes) && gpu_malloc((void**)&d_curr, bytes);
	for (size_t t = 0; ok && t < dumps.size(); ++t)
	{
		Dump& d = dumps[t];
		gpu_fd_dump desc;
		desc.field = d.field;
		desc.interp = d.interp;
		desc.freqs = nf;
		for (int n = 0; n < 3; ++n)
		{
			desc.num[n] = d.num[n];
			desc.pos[n] = d.pos[n].data();
			desc.len[n] = (d.field ? dlen : len)[n].data();
			desc.wa[n] = wa[d.field][n].data();
			desc.wb[n] = wb[d.field][n].data();
		}
		d.dev = gpu_fd_create(g, desc, s);
		ok = d.dev && gpu_fd_device_bytes(d.dev) == gpu_fd_bytes_needed(g, desc) && gpu_fd_values(d.dev) == d.count;
		std::vector<std::complex<float> > zero(d.count);
		d.ref.assign(nf, zero);
		d.fma = d.recip = d.other = d.batched = d.ref;
		d.batch_sum.assign((size_t)nf * d.count, std::complex<float>());
	}
	CHECK(ok, "allocation/upload, or device bytes != gpu_fd_bytes_needed");
	if (!ok)
		return;
	printf("%zu dumps (E and H x none, node, cell x whole grid, face, scattered lines) on a %ux%ux%u grid "
		   "(padded nz %u), %u frequencies, %u samples\n", dumps.size(), g.nx, g.ny, g.nz, g.nzp, nf, samples);

	ref_fd_mesh mesh, mesh_fma, mesh_recip;
	mesh.g = g;
	for (int n = 0; n < 3; ++n)
	{
		mesh.len[n] = len[n].data();
		mesh.dlen[n] = dlen[n].data();
	}
	mesh.variant = REF_FD_EXACT;
	mesh_fma = mesh_recip = mesh;
	mesh_fma.variant = REF_FD_FMA;
	mesh_recip.variant = REF_FD_RECIP;

	std::vector<float> volt(gpu_core_array_size(g), std::numeric_limits<float>::quiet_NaN()), curr = volt;
	std::vector<float> ph(2 * nf), td, td_fma, td_recip, td_other, dl;
	std::vector<std::complex<float> > phc(nf);
	unsigned batch_fill = 0, pending1 = 0;
	bool mid_checked = false;
	for (unsigned smp = 0; smp < samples && ok; ++smp)
	{
		fill_field(volt, g, r);
		fill_field(curr, g, r);
		for (unsigned f = 0; f < nf; ++f)
		{
			// like exp(-2j pi f T) * 2 * dT * interval: magnitude ~1e-10,
			// with tiny and zero components mixed in
			double ang = 2 * M_PI * r.uniform(), mag = 1e-10 * (0.5 + r.uniform());
			float re = (float)(mag * std::cos(ang)), im = (float)(mag * std::sin(ang));
			double u = r.uniform();
			if (u < 0.1)
				re = (float)std::ldexp(1.0 + r.uniform(), -110 - (int)r.below(15));
			else if (u < 0.15)
				im = r.coin() ? 0.0f : -0.0f;
			else if (u < 0.2)
				re = subnormal(r, r.coin());
			ph[2 * f] = re;
			ph[2 * f + 1] = im;
			phc[f] = std::complex<float>(re, im);
		}
		ok = gpu_memcpy_h2d(d_volt, volt.data(), bytes, s) && gpu_memcpy_h2d(d_curr, curr.data(), bytes, s);
		for (size_t t = 0; ok && t < dumps.size(); ++t)
			ok = gpu_fd_sample(dumps[t].dev, dumps[t].field ? d_curr : d_volt, ph.data(), s);
		// the field buffers are rewritten next sample: wait for the kernels
		ok = ok && gpu_stream_sync(s);
		CHECK(ok, "sample %u: kernels", smp);
		if (!ok)
			break;
		++batch_fill;
		pending1 = (pending1 + 1) % GPU_FD_BATCH;
		CHECK(gpu_fd_pending(dumps[1].dev) == pending1, "sample %u: %u samples pending, expected %u", smp,
			  gpu_fd_pending(dumps[1].dev), pending1);

		unsigned saved = ref_get_mxcsr();
		for (size_t t = 0; t < dumps.size(); ++t)
		{
			Dump& d = dumps[t];
			const float* src = d.field ? curr.data() : volt.data();
			const unsigned* pos[3] = {d.pos[0].data(), d.pos[1].data(), d.pos[2].data()};
			td.resize(d.count);
			td_fma.resize(d.count);
			td_recip.resize(d.count);
			td_other.resize(d.count);
			ref_set_denormal_mode(ftz);
			ref_fd_calc_field(mesh, src, d.field, d.interp, d.num, pos, td.data());
			ref_fd_calc_field(mesh_fma, src, d.field, d.interp, d.num, pos, td_fma.data());
			ref_fd_calc_field(mesh_recip, src, d.field, d.interp, d.num, pos, td_recip.data());
			for (unsigned f = 0; f < nf; ++f)
			{
				ref_fd_accumulate(d.ref[f].data(), td.data(), d.count, phc[f]);
				ref_fd_accumulate(d.fma[f].data(), td_fma.data(), d.count, phc[f]);
				ref_fd_accumulate(d.recip[f].data(), td_recip.data(), d.count, phc[f]);
				// batched variant: the products of a batch summed first
				std::complex<float>* bs = d.batch_sum.data() + (size_t)f * d.count;
				if (batch_fill == 1)
					for (size_t x = 0; x < d.count; ++x)
						bs[x] = td[x] * phc[f];
				else
					ref_fd_accumulate(bs, td.data(), d.count, phc[f]);
			}
			ref_set_denormal_mode(!ftz);
			ref_fd_calc_field(mesh, src, d.field, d.interp, d.num, pos, td_other.data());
			for (unsigned f = 0; f < nf; ++f)
				ref_fd_accumulate(d.other[f].data(), td_other.data(), d.count, phc[f]);
		}
		ref_set_denormal_mode(ftz);
		if (batch_fill == GPU_FD_BATCH || smp + 1 == samples)
		{
			for (size_t t = 0; t < dumps.size(); ++t)
				for (unsigned f = 0; f < nf; ++f)
					for (size_t x = 0; x < dumps[t].count; ++x)
						dumps[t].batched[f][x] += dumps[t].batch_sum[(size_t)f * dumps[t].count + x];
			batch_fill = 0;
		}
#ifdef REF_HAVE_MXCSR
		_mm_setcsr(saved);
#else
		(void)saved;
#endif

		// Midway: read one dump back with a part-filled batch (it flushes),
		// then keep sampling.
		if (smp + 1 == samples / 2 && !mid_checked)
		{
			mid_checked = true;
			Dump& d = dumps[1];
			const unsigned was = pending1;
			for (unsigned f = 0; ok && f < nf; ++f)
			{
				dl.resize(2 * d.count);
				ok = gpu_fd_download(d.dev, f, dl.data(), s);
				size_t first = 0;
				size_t nd = count_diff(reinterpret_cast<const float*>(d.ref[f].data()), dl.data(), 2 * d.count, &first);
				CHECK(ok && nd == 0, "midway read-back of '%s', frequency %u: %zu floats differ", d.name.c_str(), f, nd);
			}
			CHECK(gpu_fd_pending(d.dev) == 0, "the read-back flushed the batch");
			pending1 = 0;
			if (ok)
				printf("  midway read-back of '%s' after %u samples (%u in a part-filled batch): identical\n",
					   d.name.c_str(), smp + 1, was);
		}
	}
	if (!ok)
		return;

	unsigned bad = 0;
	bool fma_at = false, recip_at = false, other_at = false, batched_at = false;
	double max_abs = 0;
	size_t nonzero = 0, total = 0;
	for (size_t t = 0; t < dumps.size(); ++t)
	{
		Dump& d = dumps[t];
		size_t nd_all = 0;
		for (unsigned f = 0; f < nf; ++f)
		{
			dl.resize(2 * d.count);
			if (!gpu_fd_download(d.dev, f, dl.data(), s))
			{
				CHECK(false, "read-back of '%s'", d.name.c_str());
				return;
			}
			size_t first = 0;
			size_t nd = count_diff(reinterpret_cast<const float*>(d.ref[f].data()), dl.data(), 2 * d.count, &first);
			if (nd && !nd_all)
			{
				const float* rf = reinterpret_cast<const float*>(d.ref[f].data());
				printf("  '%s' frequency %u: %zu floats differ, first at %zu: ref %a, gpu %a\n", d.name.c_str(), f, nd,
					   first, rf[first], dl[first]);
			}
			nd_all += nd;
			size_t x0 = 0;
			fma_at |= count_diff(reinterpret_cast<const float*>(d.fma[f].data()), dl.data(), 2 * d.count, &x0) > 0;
			recip_at |= count_diff(reinterpret_cast<const float*>(d.recip[f].data()), dl.data(), 2 * d.count, &x0) > 0;
			other_at |= count_diff(reinterpret_cast<const float*>(d.other[f].data()), dl.data(), 2 * d.count, &x0) > 0;
			// (dump 1 was flushed midway, so its batches are not the others')
			if (t != 1)
				batched_at |= count_diff(reinterpret_cast<const float*>(d.batched[f].data()), dl.data(), 2 * d.count,
										 &x0) > 0;
			for (size_t x = 0; x < dl.size(); ++x)
			{
				++total;
				if (dl[x] != 0)
					++nonzero;
				if (std::isfinite(dl[x]))
					max_abs = std::max(max_abs, (double)std::fabs(dl[x]));
			}
		}
		if (nd_all)
			++bad;
		printf("  %-26s %5zu values x %u frequencies: %s\n", d.name.c_str(), d.count, nf,
			   nd_all ? "DIFFERENT" : "bitwise identical");
	}
	CHECK(bad == 0, "%u of %zu dumps differ from the reference", bad, dumps.size());
	printf("  %zu of %zu accumulated floats nonzero, max |acc| = %g\n", nonzero, total, max_abs);
	CHECK(nonzero > total / 2 && std::isfinite(max_abs), "the accumulators are mostly zero or not finite");
	// The double-precision variants rarely survive the rounding of td to
	// float and the small phasors; td_probe checks them on crafted inputs.
	printf("  (informational) two-tap FMA %s, value * (1/delta) %s, other denormal mode %s\n",
		   fma_at ? "differs" : "same", recip_at ? "differs" : "same", other_at ? "differs" : "same");
	printf("  sensitivity: the samples of a batch summed before they are added: %s\n", batched_at ? "differs" : "SAME");
	CHECK(batched_at, "the inputs do not exercise the order of the accumulation");

	for (size_t t = 0; t < dumps.size(); ++t)
		gpu_fd_destroy(dumps[t].dev);
	gpu_free(d_volt);
	gpu_free(d_curr);
	gpu_stream_destroy(s);
}

// Float rounding of a double, as the kernels and the CPU do it.
static float to_float(double x)
{
	return (float)x;
}

// A delta for which v/delta and v*(1/delta) round to different floats: aim
// v/delta at a float rounding tie and walk delta by ulps across it.
static bool craft_recip(Rng& r, float* v, double* delta)
{
	for (int attempt = 0; attempt < 1000; ++attempt)
	{
		*v = (float)(0.5 + 0.5 * r.uniform());
		float f = (float)(300.0 + 3000.0 * r.uniform());
		double tie = 0.5 * ((double)f + (double)std::nextafter(f, 1e30f));
		double d0 = *v / tie;
		for (int k = -200; k <= 200; ++k)
		{
			double d = d0;
			for (int m = 0; m < (k < 0 ? -k : k); ++m)
				d = std::nextafter(d, k < 0 ? 0.0 : 1.0);
			if (to_float(*v / d) != to_float(*v * (1.0 / d)))
			{
				*delta = d;
				return true;
			}
		}
	}
	return false;
}

// E node, x component on line p: raw(p)*wa + raw(p-1)*wb with
// raw = v/len. Lengths len[p] (= *delta, searched) and len[p-1] (= down,
// given) and values v1 (line p), v2 (line p-1) for which the products
// summed and the FMA round to different floats: aim the sum at the nearest
// float rounding tie with one Newton step, then walk delta by ulps across it.
static double two_tap(float v1, float v2, double d, double down, bool fused)
{
	double rel = d / (d + down), a = v1 / d, b = v2 / down;
	return fused ? std::fma(b, rel, a * (1.0 - rel)) : a * (1.0 - rel) + b * rel;
}

static bool craft_fma(Rng& r, double down, float* v1, float* v2, double* delta)
{
	for (int attempt = 0; attempt < 1000; ++attempt)
	{
		*v1 = (float)(0.5 + 0.5 * r.uniform());
		*v2 = (float)(0.5 + 0.5 * r.uniform());
		double d = down * (0.5 + r.uniform());
		double s0 = two_tap(*v1, *v2, d, down, false);
		float f = to_float(s0);
		double up = 0.5 * ((double)f + (double)std::nextafter(f, 1e30f));
		double lo = 0.5 * ((double)f + (double)std::nextafter(f, -1e30f));
		double tie = std::fabs(up - s0) < std::fabs(lo - s0) ? up : lo;
		double h = d * 1e-7;
		double slope = (two_tap(*v1, *v2, d + h, down, false) - two_tap(*v1, *v2, d - h, down, false)) / (2 * h);
		if (!(slope != 0))
			continue;
		d += (tie - s0) / slope;
		for (int k = 0; k < 300; ++k)
			d = std::nextafter(d, 0.0);
		for (int k = 0; k < 600; ++k)
		{
			if (to_float(two_tap(*v1, *v2, d, down, false)) != to_float(two_tap(*v1, *v2, d, down, true)))
			{
				*delta = d;
				return true;
			}
			d = std::nextafter(d, 1.0);
		}
	}
	return false;
}

// One sample with the phasor 1 at a single frequency: the accumulator is
// then td itself (0 + td*1), so the device's interpolated field is compared
// directly. Crafted edge lengths and values make the double-precision
// variants (FMA, reciprocal) visible after the rounding to float, and the
// random fields with subnormals make the denormal mode visible.
static void td_probe(uint64_t seed, bool ftz)
{
	gpu_core_grid g;
	g.nx = 13;
	g.ny = 11;
	g.nz = 37;
	g.nzp = gpu_core_padded_nz(g.nz, 32);
	const unsigned lines[3] = {g.nx, g.ny, g.nz};
	Rng r(seed ^ 0x5eedf00dULL);

	std::vector<double> len[3], dlen[3];
	for (int n = 0; n < 3; ++n)
	{
		len[n] = rand_lengths(lines[n], r);
		dlen[n] = rand_lengths(lines[n], r);
	}
	std::vector<float> volt(gpu_core_array_size(g), std::numeric_limits<float>::quiet_NaN()), curr = volt;
	fill_field(volt, g, r);
	fill_field(curr, g, r);

	// x line 3: v/len vs v*(1/len) (E none); x lines 5, 6: the two-tap
	// FMA (E node at line 6)
	float vr = 0, v1 = 0, v2 = 0;
	double dr = 0, df = 0;
	len[0][5] = 1e-3;
	bool crafted = craft_recip(r, &vr, &dr) && craft_fma(r, len[0][5], &v1, &v2, &df);
	CHECK(crafted, "crafting inputs for the sensitivity checks");
	if (!crafted)
		return;
	len[0][3] = dr;
	len[0][6] = df;
	volt[gpu_core_index(g, 0, 3, 4, 5)] = vr;
	volt[gpu_core_index(g, 0, 6, 7, 8)] = v1;
	volt[gpu_core_index(g, 0, 5, 7, 8)] = v2;

	std::vector<double> wa[2][3], wb[2][3];
	for (int n = 0; n < 3; ++n)
		for (int f = 0; f < 2; ++f)
		{
			wa[f][n].resize(lines[n]);
			wb[f][n].resize(lines[n]);
			gpu_fd_weights(f, lines[n], (f ? dlen : len)[n].data(), wa[f][n].data(), wb[f][n].data());
		}

	gpu_stream_t s = 0;
	float *d_volt = NULL, *d_curr = NULL;
	const size_t bytes = gpu_core_array_size(g) * sizeof(float);
	bool ok = gpu_stream_create(&s) && gpu_malloc((void**)&d_volt, bytes) && gpu_malloc((void**)&d_curr, bytes)
			  && gpu_memcpy_h2d(d_volt, volt.data(), bytes, s) && gpu_memcpy_h2d(d_curr, curr.data(), bytes, s)
			  && gpu_stream_sync(s);
	CHECK(ok, "td probe setup");

	ref_fd_mesh mesh;
	mesh.g = g;
	for (int n = 0; n < 3; ++n)
	{
		mesh.len[n] = len[n].data();
		mesh.dlen[n] = dlen[n].data();
	}
	const float one[2] = {1.0f, 0.0f};
	const std::complex<float> phc(1.0f, 0.0f);
	bool fma_at = false, recip_at = false, other_at = false;
	unsigned bad = 0;
	for (int field = 0; ok && field < 2; ++field)
		for (int interp = 0; ok && interp < 3; ++interp)
		{
			std::vector<unsigned> pos[3];
			gpu_fd_dump d;
			d.field = field;
			d.interp = interp;
			d.freqs = 1;
			for (int n = 0; n < 3; ++n)
			{
				for (unsigned p = 0; p < lines[n]; ++p)
					pos[n].push_back(p);
				d.num[n] = lines[n];
				d.pos[n] = pos[n].data();
				d.len[n] = (field ? dlen : len)[n].data();
				d.wa[n] = wa[field][n].data();
				d.wb[n] = wb[field][n].data();
			}
			const size_t count = (size_t)3 * lines[0] * lines[1] * lines[2];
			gpu_fd* fd = gpu_fd_create(g, d, s);
			std::vector<float> dev(2 * count);
			ok = fd && gpu_fd_sample(fd, field ? d_curr : d_volt, one, s) && gpu_fd_download(fd, 0, dev.data(), s);
			gpu_fd_destroy(fd);
			CHECK(ok, "td probe: %s %s", field ? "H" : "E", INTERP_NAME[interp]);
			if (!ok)
				break;

			const unsigned* pp[3] = {pos[0].data(), pos[1].data(), pos[2].data()};
			std::vector<float> td(count);
			std::vector<std::complex<float> > acc(count);
			unsigned saved = ref_get_mxcsr();
			const ref_fd_variant variants[3] = {REF_FD_EXACT, REF_FD_FMA, REF_FD_RECIP};
			size_t nd[4];
			for (int v = 0; v < 4; ++v)
			{
				ref_set_denormal_mode(v == 3 ? !ftz : ftz);
				mesh.variant = variants[v == 3 ? 0 : v];
				ref_fd_calc_field(mesh, field ? curr.data() : volt.data(), field, interp, d.num, pp, td.data());
				acc.assign(count, std::complex<float>());
				ref_fd_accumulate(acc.data(), td.data(), count, phc);
				size_t first = 0;
				nd[v] = count_diff(reinterpret_cast<const float*>(acc.data()), dev.data(), 2 * count, &first);
				if (v == 0 && nd[0])
					printf("  td probe %s %s: %zu floats differ, first at %zu: ref %a, gpu %a\n", field ? "H" : "E",
						   INTERP_NAME[interp], nd[0], first, reinterpret_cast<const float*>(acc.data())[first],
						   dev[first]);
			}
#ifdef REF_HAVE_MXCSR
			_mm_setcsr(saved);
#else
			(void)saved;
#endif
			if (nd[0])
				++bad;
			fma_at |= nd[1] > 0;
			recip_at |= nd[2] > 0;
			other_at |= nd[3] > 0;
			printf("  td probe %s %-4s: %s (variants differ in: FMA %zu, 1/delta %zu, other denormal mode %zu floats)\n",
				   field ? "H" : "E", INTERP_NAME[interp], nd[0] ? "DIFFERENT" : "bitwise identical", nd[1], nd[2],
				   nd[3]);
		}
	CHECK(bad == 0, "td probe: %u of 6 dumps differ from the reference", bad);
	printf("  sensitivity: two-tap programs contracted into an FMA: %s\n", fma_at ? "differs" : "SAME");
	printf("  sensitivity: value * (1/delta) instead of value / delta: %s\n", recip_at ? "differs" : "SAME");
	printf("  sensitivity: other denormal mode (FTZ|DAZ %s): %s\n", ftz ? "OFF" : "ON", other_at ? "differs" : "SAME");
	CHECK(fma_at, "the inputs do not exercise the rounding of the two-tap programs");
	CHECK(recip_at, "the inputs do not exercise the division by the edge length");
	CHECK(other_at, "the inputs do not exercise the denormal mode");
	gpu_free(d_volt);
	gpu_free(d_curr);
	gpu_stream_destroy(s);
}

// Bad dumps are rejected, and so are NULL objects.
static void check_rejects()
{
	gpu_core_grid g;
	g.nx = 4;
	g.ny = 5;
	g.nz = 6;
	g.nzp = gpu_core_padded_nz(g.nz, 32);
	std::vector<double> l(8, 1e-3);
	std::vector<unsigned> p(8, 0);
	gpu_fd_dump d;
	d.field = 0;
	d.interp = 1;
	d.freqs = 2;
	for (int n = 0; n < 3; ++n)
	{
		d.num[n] = 2;
		d.pos[n] = p.data();
		d.len[n] = d.wa[n] = d.wb[n] = l.data();
	}
	gpu_fd* ok = gpu_fd_create(g, d, 0);
	CHECK(ok && gpu_fd_values(ok) == 24 && gpu_fd_device_bytes(ok) == gpu_fd_bytes_needed(g, d), "a valid small dump");
	gpu_fd_destroy(ok);
	gpu_fd_dump bad = d;
	bad.field = 2;
	CHECK(!gpu_fd_create(g, bad, 0), "field 2 is rejected");
	bad = d;
	bad.interp = 3;
	CHECK(!gpu_fd_create(g, bad, 0), "interpolation 3 is rejected");
	bad = d;
	bad.freqs = 0;
	CHECK(!gpu_fd_create(g, bad, 0), "no frequencies is rejected");
	bad = d;
	bad.num[1] = 0;
	CHECK(!gpu_fd_create(g, bad, 0), "an empty axis is rejected");
	std::vector<unsigned> far(2, 5);
	bad = d;
	bad.pos[0] = far.data();	// x has 4 lines
	CHECK(!gpu_fd_create(g, bad, 0), "a line outside the grid is rejected");
	bad = d;
	bad.wb[2] = NULL;
	CHECK(!gpu_fd_create(g, bad, 0), "a missing table is rejected");
	float buf[4] = {0, 0, 0, 0};
	CHECK(!gpu_fd_sample(NULL, buf, buf, 0) && !gpu_fd_flush(NULL, 0) && !gpu_fd_download(NULL, 0, buf, 0),
		  "a NULL dump is rejected");
	gpu_status_clear();
}

static bool parse_grid(const char* s, gpu_core_grid& g)
{
	unsigned x, y, z;
	if (sscanf(s, "%ux%ux%u", &x, &y, &z) != 3 || x < 4 || y < 4 || z < 4)
		return false;
	g.nx = x;
	g.ny = y;
	g.nz = z;
	g.nzp = gpu_core_padded_nz(z, 32);
	return true;
}

// An NF2FF box's twelve dumps on a big grid: device time per FD sample.
static void bench(const gpu_core_grid& g, unsigned nf, unsigned pml, unsigned repeat, double max_ms)
{
	const unsigned lines[3] = {g.nx, g.ny, g.nz};
	for (int n = 0; n < 3; ++n)
		if (2 * pml + 2 >= lines[n])
		{
			CHECK(false, "--pml %u does not fit the grid", pml);
			return;
		}
	std::vector<double> len[3], wa[2][3], wb[2][3];
	for (int n = 0; n < 3; ++n)
	{
		len[n].assign(lines[n], 1e-3);
		for (int f = 0; f < 2; ++f)
		{
			wa[f][n].resize(lines[n]);
			wb[f][n].resize(lines[n]);
			gpu_fd_weights(f, lines[n], len[n].data(), wa[f][n].data(), wb[f][n].data());
		}
	}
	size_t field_bytes = gpu_core_array_size(g) * sizeof(float);
	float *d_volt = NULL, *d_curr = NULL;
	gpu_stream_t s = 0;
	bool ok = gpu_stream_create(&s) && gpu_malloc((void**)&d_volt, field_bytes)
			  && gpu_malloc((void**)&d_curr, field_bytes) && gpu_memset(d_volt, 0, field_bytes, s)
			  && gpu_memset(d_curr, 0, field_bytes, s);
	std::vector<gpu_fd*> dumps;
	std::vector<int> fields;
	size_t values = 0, dev_bytes = 0;
	for (int field = 0; ok && field < 2; ++field)
		for (int face = 0; ok && face < 6; ++face)
		{
			std::vector<unsigned> pos[3];
			for (int n = 0; n < 3; ++n)
				for (unsigned p = pml + 1; p <= lines[n] - pml - 2; ++p)
					pos[n].push_back(p);
			int ax = face / 2;
			pos[ax].assign(1, face % 2 ? lines[ax] - pml - 2 : pml + 1);
			gpu_fd_dump d;
			d.field = field;
			d.interp = 1;
			d.freqs = nf;
			for (int n = 0; n < 3; ++n)
			{
				d.num[n] = (unsigned)pos[n].size();
				d.pos[n] = pos[n].data();
				d.len[n] = len[n].data();
				d.wa[n] = wa[field][n].data();
				d.wb[n] = wb[field][n].data();
			}
			gpu_fd* fd = gpu_fd_create(g, d, s);
			ok = fd != NULL;
			if (ok)
			{
				dumps.push_back(fd);
				fields.push_back(field);
				values += gpu_fd_values(fd);
				dev_bytes += gpu_fd_device_bytes(fd);
			}
		}
	CHECK(ok, "bench setup");
	if (ok)
	{
		printf("bench: NF2FF box %u lines in on a %ux%ux%u grid: 12 dumps, %zu values, %u frequencies, %.1f MiB\n", pml + 1,
			   g.nx, g.ny, g.nz, values, nf, dev_bytes / 1048576.0);
		std::vector<float> ph(2 * nf, 1e-10f);
		gpu_event_t e0 = NULL, e1 = NULL;
		ok = gpu_event_create(&e0) && gpu_event_create(&e1);
		// warm-up batch
		for (unsigned smp = 0; ok && smp < GPU_FD_BATCH; ++smp)
			for (size_t t = 0; ok && t < dumps.size(); ++t)
				ok = gpu_fd_sample(dumps[t], fields[t] ? d_curr : d_volt, ph.data(), s);
		ok = ok && gpu_stream_sync(s);
		double best = 1e300, sum = 0;
		for (unsigned rep = 0; ok && rep < repeat; ++rep)
		{
			// one whole batch per repetition, so the accumulation is included
			ok = gpu_event_record(e0, s);
			for (unsigned smp = 0; ok && smp < GPU_FD_BATCH; ++smp)
				for (size_t t = 0; ok && t < dumps.size(); ++t)
					ok = gpu_fd_sample(dumps[t], fields[t] ? d_curr : d_volt, ph.data(), s);
			float ms = 0;
			ok = ok && gpu_event_record(e1, s) && gpu_event_sync(e1) && gpu_event_elapsed_ms(e0, e1, &ms);
			double per = ms / GPU_FD_BATCH;
			best = std::min(best, per);
			sum += per;
		}
		CHECK(ok, "bench run");
		if (ok)
		{
			double mean = sum / repeat;
			double traffic = (double)values * nf * 16.0 / GPU_FD_BATCH + (double)values * 8.0;
			printf("bench: device time per FD sample (all 12 dumps): mean %.3f ms, best %.3f ms over %u batches of %u "
				   "(compulsory traffic %.1f MB per sample, %.0f GB/s at the best)\n", mean, best, repeat,
				   GPU_FD_BATCH, traffic / 1e6, traffic / best / 1e6);
			if (max_ms > 0)
				CHECK(mean <= max_ms, "mean %.3f ms per sample is above --max-ms %.3f", mean, max_ms);
		}
		gpu_event_destroy(e0);
		gpu_event_destroy(e1);
	}
	for (size_t t = 0; t < dumps.size(); ++t)
		gpu_fd_destroy(dumps[t]);
	gpu_free(d_volt);
	gpu_free(d_curr);
	gpu_stream_destroy(s);
}

int main(int argc, char* argv[])
{
	std::string want = "auto";
	unsigned samples = 21;
	uint64_t seed = 20261003;
	gpu_core_grid bg;
	bool do_bench = false;
	unsigned nf = 101, pml = 8, repeat = 20;
	double max_ms = 0;
	for (int n = 1; n < argc; ++n)
	{
		if (!strcmp(argv[n], "--device") && n + 1 < argc)
			want = argv[++n];
		else if (!strcmp(argv[n], "--samples") && n + 1 < argc)
			samples = strtoul(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--seed") && n + 1 < argc)
			seed = strtoull(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--bench") && n + 1 < argc && parse_grid(argv[n + 1], bg))
		{
			do_bench = true;
			++n;
		}
		else if (!strcmp(argv[n], "--freqs") && n + 1 < argc)
			nf = strtoul(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--pml") && n + 1 < argc)
			pml = strtoul(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--repeat") && n + 1 < argc)
			repeat = strtoul(argv[++n], NULL, 10);
		else if (!strcmp(argv[n], "--max-ms") && n + 1 < argc)
			max_ms = strtod(argv[++n], NULL);
		else
		{
			fprintf(stderr, "usage: %s [--device N|pci:BB[:DD]|auto] [--samples N] [--seed S]\n"
					"       %s [--device ...] --bench NXxNYxNZ [--freqs F] [--pml P] [--repeat R] [--max-ms M]\n",
					argv[0], argv[0]);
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

	if (do_bench)
		bench(bg, nf, pml, repeat ? repeat : 1, max_ms);
	else
	{
		run(samples < 2 ? 2 : samples, seed, ftz);
		td_probe(seed, ftz);
		check_rejects();
	}

	CHECK(gpu_device_sync(), "final sync");
	printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
	return g_failures ? 1 : 0;
}
