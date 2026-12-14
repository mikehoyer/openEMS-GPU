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

// Device selection shared by the GPU unit tests and benchmarks:
//   --device N | pci:BB[:DD] | auto
// auto (the default; OPENEMS_GPU_TEST_DEVICE overrides it) takes the first
// device that drives no display, so test traffic stays off the desktop GPU.

#ifndef GPU_TEST_DEVICE_H
#define GPU_TEST_DEVICE_H

#include "gpu_device_select.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

inline std::string gpu_test_pci_addr(const gpu_device_info& d)
{
	return gpu_pci_addr(d);
}

inline bool gpu_test_drives_display(const gpu_device_info& d)
{
	return gpu_drives_display(d);
}

// Lists the devices (when verbose) and returns the index matching want, or
// -1 with a message. The chosen device is made current.
inline int gpu_test_select_device(std::string want, bool verbose = true)
{
	const char* env = getenv("OPENEMS_GPU_TEST_DEVICE");
	if (want == "auto" && env && *env)
		want = env;

	std::vector<gpu_device_info> devs;
	std::string err;
	bool fallback = false;
	int dev = gpu_select_device(want, devs, err, &fallback);
	for (size_t d = 0; d < devs.size(); ++d)	// with the free memory
		if (!gpu_device_query((int)d, &devs[d]))
		{
			printf("FAIL: query device %d: %s\n", (int)d, gpu_status_message());
			return -1;
		}
	if (verbose && !devs.empty())
	{
		printf("%d device(s):\n", (int)devs.size());
		for (size_t d = 0; d < devs.size(); ++d)
		{
			const gpu_device_info& i = devs[d];
			printf("  [%d] %s  %s  pci %s  %d CUs  VRAM %.2f GiB total, %.2f GiB free%s\n", (int)d, i.name, i.arch,
				   gpu_pci_addr(i).c_str(), i.multiprocessors, i.total_mem / 1073741824.0,
				   i.free_mem / 1073741824.0, gpu_drives_display(i) ? "  (display)" : "");
		}
	}
	if (dev < 0)
	{
		printf("FAIL: %s\n", err.c_str());
		return -1;
	}
	if (fallback)
		printf("warning: every device drives a display, using device 0\n");
	if (!gpu_set_device(dev))
	{
		printf("FAIL: set device %d: %s\n", dev, gpu_status_message());
		return -1;
	}
	printf("using device %d: %s, pci %s, %.2f GiB free\n", dev, devs[dev].name,
		   gpu_pci_addr(devs[dev]).c_str(), devs[dev].free_mem / 1073741824.0);
	return dev;
}

#endif // GPU_TEST_DEVICE_H
