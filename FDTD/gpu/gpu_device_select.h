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

// Device selection, shared by the GPU engine (--gpu-device) and the GPU unit
// tests (--device). A choice is one of
//   N            the runtime's device index
//   pci:BB[:DD]  the device on PCI bus BB (hex), optionally slot DD
//   auto         the first device that drives no display; device 0 if all do
// Host-only C++11 on top of gpu_backend.h.

#ifndef GPU_DEVICE_SELECT_H
#define GPU_DEVICE_SELECT_H

#include "gpu_backend.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#ifndef _WIN32
#include <glob.h>
#endif

inline std::string gpu_pci_addr(const gpu_device_info& d)
{
	char buf[32];
	snprintf(buf, sizeof(buf), "%04x:%02x:%02x.0", d.pci_domain, d.pci_bus, d.pci_device);
	return buf;
}

// Linux only: does the PCI function own the boot framebuffer or a connected
// display? Compute there can stall the desktop.
inline bool gpu_drives_display(const gpu_device_info& d)
{
#ifdef __linux__
	std::string base = "/sys/bus/pci/devices/" + gpu_pci_addr(d);
	std::ifstream vga((base + "/boot_vga").c_str());
	int boot_vga = 0;
	if (vga >> boot_vga && boot_vga == 1)
		return true;
	glob_t g;
	bool connected = false;
	if (glob((base + "/drm/card*/card*-*/status").c_str(), 0, NULL, &g) == 0)
	{
		for (size_t n = 0; n < g.gl_pathc; ++n)
		{
			std::ifstream st(g.gl_pathv[n]);
			std::string s;
			if (st >> s && s == "connected")
				connected = true;
		}
		globfree(&g);
	}
	return connected;
#else
	(void)d;
	return false;
#endif
}

// Reads the properties of every device into devs (gpu_device_props: no
// context is created on any of them, free_mem stays 0) and returns the index
// matching want, or -1 with the reason in err. Does not make the device
// current. warn is set when auto had to fall back to a display device.
inline int gpu_select_device(const std::string& want, std::vector<gpu_device_info>& devs,
							 std::string& err, bool* warn = NULL)
{
	if (warn)
		*warn = false;
	devs.clear();
	int count = 0;
	if (!gpu_device_count(&count) || count < 1)
	{
		err = std::string("no GPU device found (") + gpu_status_message() + ")";
		return -1;
	}
	devs.resize(count);
	for (int d = 0; d < count; ++d)
		if (!gpu_device_props(d, &devs[d]))
		{
			char buf[64];
			snprintf(buf, sizeof(buf), "cannot query GPU device %d: ", d);
			err = buf + std::string(gpu_status_message());
			return -1;
		}

	int dev = -1;
	if (want.empty() || want == "auto")
	{
		for (int d = 0; d < count && dev < 0; ++d)
			if (!gpu_drives_display(devs[d]))
				dev = d;
		if (dev < 0)
		{
			dev = 0;
			if (warn)
				*warn = true;
		}
	}
	else if (want.compare(0, 4, "pci:") == 0)
	{
		unsigned bus = 0, slot = 0;
		int consumed = 0;
		int nf = 0;
		const char* s = want.c_str() + 4;
		if (sscanf(s, "%x:%x%n", &bus, &slot, &consumed) == 2 && s[consumed] == 0)
			nf = 2;
		else if (sscanf(s, "%x%n", &bus, &consumed) == 1 && s[consumed] == 0)
			nf = 1;
		for (int d = 0; d < count && dev < 0; ++d)
			if (nf >= 1 && devs[d].pci_bus == (int)bus && (nf < 2 || devs[d].pci_device == (int)slot))
				dev = d;
	}
	else
	{
		char* end = NULL;
		long d = strtol(want.c_str(), &end, 10);
		if (end != want.c_str() && *end == 0 && d >= 0 && d < count)
			dev = (int)d;
	}
	if (dev < 0)
	{
		char buf[64];
		snprintf(buf, sizeof(buf), "' (%d device%s found)", count, count == 1 ? "" : "s");
		err = "no GPU device matches '" + want + buf;
	}
	return dev;
}

#endif // GPU_DEVICE_SELECT_H
