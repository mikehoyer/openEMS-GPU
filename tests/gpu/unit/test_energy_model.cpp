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

// test_energy_model: the GPU engine's end-criteria energy in a running
// simulation. An openEMS XML model is set up with --engine=gpu and stepped to
// N checkpoints spread over its NrTS. At each one:
//
//   - Engine_Interface_GPU::CalcFastEnergy (the device reduction) is compared
//     with Engine_Interface_FDTD::CalcFastEnergy, the upstream double formula,
//     evaluated on the full host mirror, under both MXCSR modes (FTZ|DAZ as
//     the CPU engines run, and IEEE as the raw basic engine runs); the
//     relative error must be <= --max-rel (default 1e-12);
//   - the E and H sums (Engine_GPU::CalcFastEnergy) are compared the same
//     way with a transliterated loop and with a long double sum;
//   - a second call must return the same bits.
//
// The whole run is repeated (--runs, default 2) in fresh simulations and the
// energies at the checkpoints must be bit-identical between runs; a digest of
// them is printed so separate processes can be compared too.
//
//   test_energy_model [--device D] [--checkpoints N] [--runs R] [--max-rel X] MODEL.xml
//
// Exit 0 = pass.

#include "openems.h"
#include "FDTD/gpu/operator_gpu.h"
#include "FDTD/gpu/engine_gpu.h"
#include "FDTD/gpu/engine_interface_gpu.h"
#include "FDTD/gpu/gpu_backend.h"
#include "tools/constants.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdint.h>
#include <string>
#include <vector>
#if defined(__SSE__) || defined(__x86_64__)
#include <xmmintrin.h>
#define HAVE_MXCSR 1
#endif

namespace
{
class EnergyProbe : public openEMS
{
public:
	Engine* Eng() const {return FDTD_Eng;}
	unsigned int MaxTS() const {return NrTS;}
};

uint64_t bits(double d)
{
	uint64_t u;
	memcpy(&u, &d, 8);
	return u;
}

double rel(double x, long double ref)
{
	if (ref == 0)
		return x == 0 ? 0 : INFINITY;
	return (double)(std::fabs((long double)x - ref) / std::fabs(ref));
}

// Runs f under MXCSR FTZ|DAZ (flush) or IEEE, restoring the mode afterwards.
template <class F> void with_denormals(bool flush, F f)
{
#ifdef HAVE_MXCSR
	unsigned saved = _mm_getcsr();
	_mm_setcsr(flush ? (saved | 0x8040) : (saved & ~0x8040u));
	f();
	_mm_setcsr(saved);
#else
	(void)flush;
	f();
#endif
}

// The E and H sums of the basic engine's loop, read through Engine::GetVolt
// (the host mirror), and the same squares in long double.
void mirror_sums(const Engine* eng, const unsigned* lines, double* e, double* h, long double* le, long double* lh)
{
	double E = 0, H = 0;
	long double LE = 0, LH = 0;
	for (unsigned x = 0; x + 1 < lines[0]; ++x)
		for (unsigned y = 0; y + 1 < lines[1]; ++y)
			for (unsigned z = 0; z + 1 < lines[2]; ++z)
				for (int n = 0; n < 3; ++n)
				{
					const float v = eng->Engine::GetVolt(n, x, y, z);
					const float c = eng->Engine::GetCurr(n, x, y, z);
					const float v2 = v * v, c2 = c * c;
					E += v2;
					H += c2;
					LE += v2;
					LH += c2;
				}
	*e = E;
	*h = H;
	*le = LE;
	*lh = LH;
}

struct Checkpoint
{
	unsigned ts;
	double energy;	// Engine_Interface_GPU::CalcFastEnergy
};

int run_once(const std::string& xml, const std::string& device, unsigned checkpoints, double max_rel, bool ftz,
			 std::vector<Checkpoint>& out)
{
	int fails = 0;
	EnergyProbe sim;
	std::vector<std::string> opts;
	opts.push_back("engine=gpu");
	opts.push_back("gpu-device=" + device);
	sim.SetLibraryArguments(opts);
	if (!sim.ParseFDTDSetup(xml))
	{
		printf("FAIL: cannot read %s\n", xml.c_str());
		return 1;
	}
	int ec = sim.SetupFDTD();
	if (ec != 0)
	{
		printf("FAIL: SetupFDTD returned %d\n", ec);
		return 1;
	}
	Engine_GPU* eng = dynamic_cast<Engine_GPU*>(sim.Eng());
	if (!eng)
	{
		printf("FAIL: the simulation did not create the GPU engine\n");
		return 1;
	}
	if (eng->GetMirrorMode() != Engine_GPU::MIRROR_FULL)
	{
		printf("FAIL: the host mirror is not a full copy (OPENEMS_GPU_MIRROR=full)\n");
		return 1;
	}
	Engine_Interface_FDTD* base_iface = sim.NewEngineInterface();
	Engine_Interface_GPU* iface = dynamic_cast<Engine_Interface_GPU*>(base_iface);
	if (!iface)
	{
		printf("FAIL: NewEngineInterface did not return an Engine_Interface_GPU\n");
		delete base_iface;
		return 1;
	}
	const gpu_core_grid g = eng->GetGrid();
	const unsigned lines[3] = {g.nx, g.ny, g.nz};
	const unsigned nrts = sim.MaxTS();
	printf("grid %ux%ux%u, NrTS %u, %u checkpoints\n", g.nx, g.ny, g.nz, nrts, checkpoints);
	printf("%8s %24s %10s %10s %10s %10s %10s\n", "timestep", "energy (device)", "vs FTZ", "vs IEEE", "E vs CPU",
		   "H vs CPU", "vs long");

	double peak = 0;
	for (unsigned c = 1; c <= checkpoints; ++c)
	{
		unsigned target = (unsigned)((unsigned long long)nrts * c / checkpoints);
		unsigned now = eng->GetNumberOfTimesteps();
		if (target > now && !eng->IterateTS(target - now))
		{
			printf("FAIL: IterateTS stopped at timestep %u\n", eng->GetNumberOfTimesteps());
			++fails;
			break;
		}
		const double gpu = iface->CalcFastEnergy();
		const double gpu2 = iface->CalcFastEnergy();
		double e = 0, h = 0;
		eng->CalcFastEnergy(&e, &h);

		double ref_ftz = 0, ref_ieee = 0, me = 0, mh = 0;
		long double le = 0, lh = 0;
		with_denormals(true, [&]() { ref_ftz = iface->Engine_Interface_FDTD::CalcFastEnergy(); });
		with_denormals(false, [&]() { ref_ieee = iface->Engine_Interface_FDTD::CalcFastEnergy(); });
		with_denormals(ftz, [&]() { mirror_sums(eng, lines, &me, &mh, &le, &lh); });
		const long double lref = (long double)EPS0 * le + (long double)MUE0 * lh;

		const double r_ftz = rel(gpu, ref_ftz), r_ieee = rel(gpu, ref_ieee);
		const double r_e = rel(e, me), r_h = rel(h, mh);
		const double r_long = std::max(rel(e, le), rel(h, lh));
		printf("%8u %24.17e %10.2e %10.2e %10.2e %10.2e %10.2e\n", eng->GetNumberOfTimesteps(), gpu, r_ftz, r_ieee,
			   r_e, r_h, r_long);
		if (bits(gpu) != bits(gpu2))
		{
			printf("FAIL: two calls at timestep %u differ: %a vs %a\n", eng->GetNumberOfTimesteps(), gpu, gpu2);
			++fails;
		}
		if (!(r_ftz <= max_rel && r_ieee <= max_rel && r_e <= max_rel && r_h <= max_rel && r_long <= max_rel))
		{
			printf("FAIL: relative error above %.0e at timestep %u (CPU formula %.17e / %.17e, long double %.17Le)\n",
				   max_rel, eng->GetNumberOfTimesteps(), ref_ftz, ref_ieee, lref);
			++fails;
		}
		if (!(gpu > 0))
		{
			printf("FAIL: energy %g at timestep %u (the model must be excited by then)\n", gpu,
				   eng->GetNumberOfTimesteps());
			++fails;
		}
		peak = std::max(peak, gpu);
		Checkpoint cp;
		cp.ts = eng->GetNumberOfTimesteps();
		cp.energy = gpu;
		out.push_back(cp);
	}
	if (!out.empty())
		printf("last/peak energy: %.3e (%.1f dB)\n", out.back().energy / peak,
			   10 * std::log10(out.back().energy / peak));
	if (eng->Failed())
	{
		printf("FAIL: the engine reported an error\n");
		++fails;
	}
	delete base_iface;
	return fails;
}
}

int main(int argc, char* argv[])
{
	std::string device = "auto";
	unsigned checkpoints = 10, runs = 2;
	double max_rel = 1e-12;
	std::string model;
	for (int a = 1; a < argc; ++a)
	{
		std::string s = argv[a];
		if (s == "--device" && a + 1 < argc)
			device = argv[++a];
		else if (s == "--checkpoints" && a + 1 < argc)
			checkpoints = (unsigned)atoi(argv[++a]);
		else if (s == "--runs" && a + 1 < argc)
			runs = (unsigned)atoi(argv[++a]);
		else if (s == "--max-rel" && a + 1 < argc)
			max_rel = atof(argv[++a]);
		else if (s.compare(0, 2, "--") == 0 || !model.empty())
		{
			printf("usage: test_energy_model [--device D] [--checkpoints N] [--runs R] [--max-rel X] MODEL.xml\n");
			return 2;
		}
		else
			model = s;
	}
	const char* env = getenv("OPENEMS_GPU_TEST_DEVICE");
	if (device == "auto" && env && *env)
		device = env;
	if (model.empty() || checkpoints == 0 || runs == 0)
	{
		printf("FAIL: no model given\n");
		return 2;
	}
	setenv("OPENEMS_GPU_MIRROR", "full", 1);	// the reference reads every field value
	const bool ftz = gpu_built_with_ftz();
	printf("device build %s; reference loops under MXCSR %s\n", ftz ? "flushes denormals" : "keeps denormals",
		   ftz ? "FTZ|DAZ" : "IEEE");

	int fails = 0;
	std::vector<std::vector<Checkpoint> > all(runs);
	for (unsigned r = 0; r < runs; ++r)
	{
		printf("== run %u of %u: %s\n", r + 1, runs, model.c_str());
		fails += run_once(model, device, checkpoints, max_rel, ftz, all[r]);
		uint64_t digest = 1469598103934665603ULL;	// FNV-1a over the energy bits
		for (size_t c = 0; c < all[r].size(); ++c)
		{
			uint64_t b = bits(all[r][c].energy);
			for (int k = 0; k < 8; ++k)
				digest = (digest ^ ((b >> (8 * k)) & 0xff)) * 1099511628211ULL;
		}
		printf("run %u: energy digest %016llx over %zu checkpoints\n", r + 1, (unsigned long long)digest,
			   all[r].size());
	}
	for (unsigned r = 1; r < runs; ++r)
	{
		bool same = all[r].size() == all[0].size();
		for (size_t c = 0; same && c < all[r].size(); ++c)
			same = all[r][c].ts == all[0][c].ts && bits(all[r][c].energy) == bits(all[0][c].energy);
		if (!same)
		{
			printf("FAIL: run %u's checkpoint energies differ from run 1's\n", r + 1);
			++fails;
		}
		else
			printf("run %u == run 1: %zu checkpoint energies bit-identical\n", r + 1, all[r].size());
	}
	printf("%s\n", fails ? "FAIL" : "PASS");
	return fails ? 1 : 0;
}
