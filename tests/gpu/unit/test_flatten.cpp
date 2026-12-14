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

// test_flatten: set up openEMS XML models with --engine=gpu and check that
// the coefficients the GPU engine uploaded, read back from the device, equal
// Operator::GetVV/GetVI/GetII/GetIV bit for bit at every (n,i,j,k), that the
// padding and the fields are zero, and that the device memory is released
// when the simulation is deleted.
//
//   test_flatten [--device D] [--threads N] [--max-upload-s S] MODEL.xml...
//
// D is passed as --gpu-device (index, pci:BB[:DD] or auto; auto honours
// OPENEMS_GPU_TEST_DEVICE). --max-upload-s fails a model whose flatten +
// upload took longer. Exit 0 = pass.

#include "openems.h"
#include "FDTD/gpu/operator_gpu.h"
#include "FDTD/gpu/engine_gpu.h"
#include "FDTD/gpu/gpu_backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdint.h>
#include <string>
#include <vector>

namespace
{
// Exposes the operator and engine of a set-up simulation.
class FlattenProbe : public openEMS
{
public:
	Operator* Op() const {return FDTD_Op;}
	Engine* Eng() const {return FDTD_Eng;}
};

uint32_t bits(float f)
{
	uint32_t u;
	memcpy(&u, &f, sizeof(u));
	return u;
}

int check_model(const std::string& xml, const std::string& device, int threads, double max_upload_s)
{
	printf("== %s\n", xml.c_str());
	FlattenProbe sim;
	std::vector<std::string> opts;
	opts.push_back("engine=gpu");
	opts.push_back("gpu-device=" + device);
	opts.push_back("verbose=1");
	if (threads > 0)
		opts.push_back("numThreads=" + std::to_string(threads));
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
	Operator_GPU* op = dynamic_cast<Operator_GPU*>(sim.Op());
	Engine_GPU* eng = dynamic_cast<Engine_GPU*>(sim.Eng());
	if (!op || !eng)
	{
		printf("FAIL: the simulation did not create the GPU operator and engine\n");
		return 1;
	}
	const gpu_core_grid g = eng->GetGrid();
	printf("grid %ux%ux%u (nzp %u), %.1f MB on device %d, flatten+upload %.3f s\n", g.nx, g.ny, g.nz, g.nzp,
		   eng->GetDeviceBytes() / 1048576.0, eng->GetDevice(), eng->GetUploadTime());

	int fails = 0;
	const size_t total = gpu_core_array_size(g);
	std::vector<float> dev(total);
	for (int kind = 0; kind < 4; ++kind)
	{
		Operator_GPU::CoeffKind k = (Operator_GPU::CoeffKind)kind;
		if (!eng->DownloadCoefficients(k, dev.data()))
		{
			printf("FAIL: download %s: %s\n", Operator_GPU::CoeffName(k), gpu_status_message());
			return 1;
		}
		size_t bad = 0, nonzero = 0, subnormal = 0;
		for (unsigned n = 0; n < 3; ++n)
			for (unsigned i = 0; i < g.nx; ++i)
				for (unsigned j = 0; j < g.ny; ++j)
					for (unsigned z = 0; z < g.nzp; ++z)
					{
						float d = dev[gpu_core_index(g, n, i, j, z)];
						float ref = z < g.nz ? op->GetCoeff(k, n, i, j, z) : 0.0f;
						if (bits(d) != bits(ref))
						{
							if (bad < 5)
								printf("  %s(%u,%u,%u,%u): device %a (0x%08x), operator %a (0x%08x)%s\n",
									   Operator_GPU::CoeffName(k), n, i, j, z, d, bits(d), ref, bits(ref),
									   z < g.nz ? "" : " [padding]");
							++bad;
						}
						if (z < g.nz && ref != 0)
						{
							++nonzero;
							if (std::fpclassify(ref) == FP_SUBNORMAL)
								++subnormal;
						}
					}
		printf("%s: %zu values, %zu nonzero (%zu subnormal), %zu differ\n", Operator_GPU::CoeffName(k),
			   (size_t)3 * g.nx * g.ny * g.nz, nonzero, subnormal, bad);
		if (bad || nonzero == 0)
		{
			printf("FAIL: %s\n", bad ? "coefficients differ" : "all coefficients are zero");
			++fails;
		}
	}

	std::vector<float> curr(total);
	if (!eng->DownloadFields(dev.data(), curr.data()))
	{
		printf("FAIL: download fields: %s\n", gpu_status_message());
		return 1;
	}
	size_t nz_fields = 0;
	for (size_t i = 0; i < total; ++i)
		nz_fields += (bits(dev[i]) != 0) + (bits(curr[i]) != 0);
	if (nz_fields)
	{
		printf("FAIL: %zu field values are not +0\n", nz_fields);
		++fails;
	}
	else
		printf("fields: all +0\n");

	if (max_upload_s > 0 && eng->GetUploadTime() > max_upload_s)
	{
		printf("FAIL: flatten+upload took %.3f s, limit %.3f s\n", eng->GetUploadTime(), max_upload_s);
		++fails;
	}
	return fails ? 1 : 0;
}
}

int main(int argc, char* argv[])
{
	std::string device = "auto";
	int threads = 0;
	double max_upload_s = 0;
	std::vector<std::string> models;
	for (int a = 1; a < argc; ++a)
	{
		std::string s = argv[a];
		if (s == "--device" && a + 1 < argc)
			device = argv[++a];
		else if (s == "--threads" && a + 1 < argc)
			threads = atoi(argv[++a]);
		else if (s == "--max-upload-s" && a + 1 < argc)
			max_upload_s = atof(argv[++a]);
		else if (s.compare(0, 2, "--") == 0)
		{
			printf("usage: test_flatten [--device D] [--threads N] [--max-upload-s S] MODEL.xml...\n");
			return 2;
		}
		else
			models.push_back(s);
	}
	const char* env = getenv("OPENEMS_GPU_TEST_DEVICE");
	if (device == "auto" && env && *env)
		device = env;
	if (models.empty())
	{
		printf("FAIL: no model given\n");
		return 2;
	}

	int fails = 0;
	size_t free0 = 0, total = 0;
	for (size_t m = 0; m < models.size(); ++m)
	{
		fails += check_model(models[m], device, threads, max_upload_s);
		// the simulation is gone: its device memory must be back
		size_t free1 = 0;
		if (gpu_mem_info(&free1, &total))
		{
			if (m == 0)
				free0 = free1;
			else if (free1 + ((size_t)64 << 20) < free0)
			{
				printf("FAIL: device memory not released: %.1f MB free after model 1, %.1f MB now\n",
					   free0 / 1048576.0, free1 / 1048576.0);
				++fails;
			}
			printf("device memory after the run: %.1f MB free\n", free1 / 1048576.0);
		}
	}
	printf("%s\n", fails ? "FAIL" : "PASS");
	return fails ? 1 : 0;
}
