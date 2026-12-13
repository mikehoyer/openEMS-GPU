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

#include "gpu_runtime.h"
#include "gpu_backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

// Written by CMake: the device flags, architectures and FTZ setting of this
// library. A bare compile (tests/gpu/env/cuda_compile_check.sh) has none.
#if __has_include("gpu_build_info.h")
#include "gpu_build_info.h"
#endif
#ifndef OPENEMS_GPU_DEVICE_FLAGS
#define OPENEMS_GPU_DEVICE_FLAGS "(not recorded)"
#endif
#ifndef OPENEMS_GPU_ARCHS
#define OPENEMS_GPU_ARCHS "(not recorded)"
#endif
#ifndef OPENEMS_GPU_FTZ
#ifdef OPENEMS_NO_FLUSH_TO_ZERO
#define OPENEMS_GPU_FTZ 0
#else
#define OPENEMS_GPU_FTZ 1
#endif
#endif

#define GPU_STR2(x) #x
#define GPU_STR(x) GPU_STR2(x)

namespace
{
std::mutex g_status_mutex;
bool g_status_ok = true;
std::string g_status_msg;

inline gpuStream_t to_stream(gpu_stream_t s)
{
	return reinterpret_cast<gpuStream_t>(s);
}
}

bool gpu_record_error(gpuError_t err, const char* expr, const char* file, int line)
{
	if (err == gpuSuccess)
		return true;
	(void)gpuGetLastError();	// reset it, or the next GPU_CHECK_LAUNCH reports it again
	std::lock_guard<std::mutex> lock(g_status_mutex);
	if (g_status_ok)
	{
		char buf[1024];
		snprintf(buf, sizeof(buf), "%s error %d (%s) in %s at %s:%d", GPU_BACKEND_NAME,
				 (int)err, gpuGetErrorString(err), expr, file, line);
		g_status_msg = buf;
		g_status_ok = false;
	}
	return false;
}

bool gpu_status_ok()
{
	std::lock_guard<std::mutex> lock(g_status_mutex);
	return g_status_ok;
}

const char* gpu_status_message()
{
	thread_local std::string copy;
	std::lock_guard<std::mutex> lock(g_status_mutex);
	copy = g_status_msg;
	return copy.c_str();
}

void gpu_status_clear()
{
	std::lock_guard<std::mutex> lock(g_status_mutex);
	g_status_ok = true;
	g_status_msg.clear();
}

const char* gpu_backend_name()
{
	return GPU_BACKEND_NAME;
}

const char* gpu_backend_info()
{
#if defined(__HIPCC__)
	return "HIP " GPU_STR(HIP_VERSION_MAJOR) "." GPU_STR(HIP_VERSION_MINOR) "." GPU_STR(HIP_VERSION_PATCH)
		   ", archs " OPENEMS_GPU_ARCHS;
#else
	return "CUDA " GPU_STR(CUDART_VERSION) ", archs " OPENEMS_GPU_ARCHS;
#endif
}

const char* gpu_device_flags()
{
	return OPENEMS_GPU_DEVICE_FLAGS;
}

bool gpu_built_with_ftz()
{
	return OPENEMS_GPU_FTZ != 0;
}

bool gpu_runtime_version(int* runtime, int* driver)
{
	*runtime = *driver = 0;
	return GPU_CHECK(gpuRuntimeGetVersion(runtime)) && GPU_CHECK(gpuDriverGetVersion(driver));
}

bool gpu_device_count(int* count)
{
	*count = 0;
	return GPU_CHECK(gpuGetDeviceCount(count));
}

bool gpu_device_props(int dev, gpu_device_info* info)
{
	memset(info, 0, sizeof(*info));
	gpuDeviceProp_t prop;
	if (!GPU_CHECK(gpuGetDeviceProperties(&prop, dev)))
		return false;
	info->index = dev;
	snprintf(info->name, sizeof(info->name), "%s", prop.name);
	GPU_ARCH_NAME(prop, info->arch, sizeof(info->arch));
	info->pci_domain = prop.pciDomainID;
	info->pci_bus = prop.pciBusID;
	info->pci_device = prop.pciDeviceID;
	info->multiprocessors = prop.multiProcessorCount;
	info->total_mem = prop.totalGlobalMem;
	size_t llc = prop.l2CacheSize > 0 ? (size_t)prop.l2CacheSize : 0;
#if defined(__HIPCC__)
	// RDNA2/3/4 Infinity Cache (MALL/L3) is not included in prop.l2CacheSize,
	// which reports only the smaller L2. Estimate it from arch + CU/WGP count.
	if (llc < ((size_t)32 << 20))
	{
		if (!strncmp(info->arch, "gfx1100", 7))
			llc = (info->multiprocessors >= 48) ? ((size_t)96 << 20)
				  : (info->multiprocessors >= 40) ? ((size_t)80 << 20) : ((size_t)64 << 20);
		else if (!strncmp(info->arch, "gfx1101", 7) || !strncmp(info->arch, "gfx1201", 7))
			llc = (size_t)64 << 20;
		else if (!strncmp(info->arch, "gfx1102", 7) || !strncmp(info->arch, "gfx1200", 7))
			llc = (size_t)32 << 20;
		else if (!strncmp(info->arch, "gfx1030", 7))
			llc = (size_t)128 << 20;
		else if (!strncmp(info->arch, "gfx1031", 7))
			llc = (size_t)96 << 20;
	}
#endif
	info->llc_bytes = llc;
	return true;
}

bool gpu_device_query(int dev, gpu_device_info* info)
{
	if (!gpu_device_props(dev, info) || !GPU_CHECK(gpuSetDevice(dev)))
		return false;
	return GPU_CHECK(gpuMemGetInfo(&info->free_mem, &info->total_mem));
}

bool gpu_set_device(int dev)
{
	return GPU_CHECK(gpuSetDevice(dev));
}

bool gpu_mem_info(size_t* free_bytes, size_t* total_bytes)
{
	return GPU_CHECK(gpuMemGetInfo(free_bytes, total_bytes));
}

bool gpu_malloc(void** dptr, size_t bytes)
{
	*dptr = 0;
	return GPU_CHECK(gpuMalloc(dptr, bytes));
}

bool gpu_free(void* dptr)
{
	return dptr == 0 || GPU_CHECK(gpuFree(dptr));
}

bool gpu_malloc_host(void** hptr, size_t bytes)
{
	*hptr = 0;
	return GPU_CHECK(gpuMallocHost(hptr, bytes));
}

bool gpu_try_malloc_host(void** hptr, size_t bytes)
{
	*hptr = 0;
	gpuError_t err = gpuMallocHost(hptr, bytes);
	if (err == gpuSuccess)
		return true;
	(void)gpuGetLastError();
	*hptr = 0;
	return false;
}

bool gpu_free_host(void* hptr)
{
	return hptr == 0 || GPU_CHECK(gpuFreeHost(hptr));
}

bool gpu_memcpy_h2d(void* dst, const void* src, size_t bytes, gpu_stream_t stream)
{
	return GPU_CHECK(gpuMemcpyAsync(dst, src, bytes, gpuMemcpyHostToDevice, to_stream(stream)));
}

bool gpu_memcpy_d2h(void* dst, const void* src, size_t bytes, gpu_stream_t stream)
{
	return GPU_CHECK(gpuMemcpyAsync(dst, src, bytes, gpuMemcpyDeviceToHost, to_stream(stream)));
}

bool gpu_memcpy2d_d2h(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
					  gpu_stream_t stream)
{
	return GPU_CHECK(gpuMemcpy2DAsync(dst, dpitch, src, spitch, width, height, gpuMemcpyDeviceToHost,
									  to_stream(stream)));
}

bool gpu_memcpy_d2d(void* dst, const void* src, size_t bytes, gpu_stream_t stream)
{
	return GPU_CHECK(gpuMemcpyAsync(dst, src, bytes, gpuMemcpyDeviceToDevice, to_stream(stream)));
}

bool gpu_memset(void* dptr, int value, size_t bytes, gpu_stream_t stream)
{
	return GPU_CHECK(gpuMemsetAsync(dptr, value, bytes, to_stream(stream)));
}

bool gpu_stream_create(gpu_stream_t* stream)
{
	gpuStream_t s = 0;
	bool ok = GPU_CHECK(gpuStreamCreate(&s));
	*stream = reinterpret_cast<gpu_stream_t>(s);
	return ok;
}

bool gpu_stream_create_nonblocking(gpu_stream_t* stream)
{
	gpuStream_t s = 0;
	bool ok = GPU_CHECK(gpuStreamCreateWithFlags(&s, gpuStreamNonBlocking));
	*stream = reinterpret_cast<gpu_stream_t>(s);
	return ok;
}

bool gpu_stream_destroy(gpu_stream_t stream)
{
	return stream == 0 || GPU_CHECK(gpuStreamDestroy(to_stream(stream)));
}

bool gpu_stream_sync(gpu_stream_t stream)
{
	return GPU_CHECK(gpuStreamSynchronize(to_stream(stream)));
}

bool gpu_stream_wait_event(gpu_stream_t stream, gpu_event_t ev)
{
	return GPU_CHECK(gpuStreamWaitEvent(to_stream(stream), reinterpret_cast<gpuEvent_t>(ev), 0));
}

bool gpu_device_sync()
{
	return GPU_CHECK(gpuDeviceSynchronize());
}

bool gpu_peer_can_access(int dev, int peer, bool* can_access)
{
	int flag = 0;
	if (!GPU_CHECK(gpuDeviceCanAccessPeer(&flag, dev, peer)))
	{
		if (can_access)
			*can_access = false;
		return false;
	}
	if (can_access)
		*can_access = (flag != 0);
	return true;
}

bool gpu_peer_enable(int dev, int peer)
{
	if (!GPU_CHECK(gpuSetDevice(dev)))
		return false;
	gpuError_t err = gpuDeviceEnablePeerAccess(peer, 0);
	if (err == gpuSuccess || err == gpuErrorPeerAccessAlreadyEnabled)
	{
		if (err != gpuSuccess)
			(void)gpuGetLastError();
		return true;
	}
	return GPU_CHECK(err);
}

bool gpu_memcpy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, gpu_stream_t stream)
{
	return GPU_CHECK(gpuMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, to_stream(stream)));
}

bool gpu_event_create(gpu_event_t* ev)
{
	gpuEvent_t e = 0;
	bool ok = GPU_CHECK(gpuEventCreate(&e));
	*ev = reinterpret_cast<gpu_event_t>(e);
	return ok;
}

bool gpu_event_create_fast(gpu_event_t* ev)
{
	gpuEvent_t e = 0;
	bool ok = GPU_CHECK(gpuEventCreateWithFlags(&e, gpuEventDisableTiming));
	*ev = reinterpret_cast<gpu_event_t>(e);
	return ok;
}

bool gpu_event_destroy(gpu_event_t ev)
{
	return ev == 0 || GPU_CHECK(gpuEventDestroy(reinterpret_cast<gpuEvent_t>(ev)));
}

bool gpu_event_record(gpu_event_t ev, gpu_stream_t stream)
{
	return GPU_CHECK(gpuEventRecord(reinterpret_cast<gpuEvent_t>(ev), to_stream(stream)));
}

bool gpu_event_elapsed_ms(gpu_event_t start, gpu_event_t stop, float* ms)
{
	return GPU_CHECK(gpuEventElapsedTime(ms, reinterpret_cast<gpuEvent_t>(start), reinterpret_cast<gpuEvent_t>(stop)));
}

bool gpu_event_sync(gpu_event_t ev)
{
	return GPU_CHECK(gpuEventSynchronize(reinterpret_cast<gpuEvent_t>(ev)));
}

bool gpu_stream_begin_capture(gpu_stream_t stream)
{
	return GPU_CHECK(gpuStreamBeginCapture(to_stream(stream), gpuStreamCaptureModeThreadLocal));
}

bool gpu_stream_end_capture(gpu_stream_t stream, gpu_graph_t* graph)
{
	gpuGraph_t g = 0;
	bool ok = GPU_CHECK(gpuStreamEndCapture(to_stream(stream), &g));
	*graph = reinterpret_cast<gpu_graph_t>(g);
	return ok;
}

bool gpu_graph_instantiate(gpu_graph_exec_t* exec, gpu_graph_t graph)
{
	gpuGraphExec_t e = 0;
	bool ok = GPU_CHECK(gpuGraphInstantiate(&e, reinterpret_cast<gpuGraph_t>(graph)));
	*exec = reinterpret_cast<gpu_graph_exec_t>(e);
	return ok;
}

bool gpu_graph_launch(gpu_graph_exec_t exec, gpu_stream_t stream)
{
	return GPU_CHECK(gpuGraphLaunch(reinterpret_cast<gpuGraphExec_t>(exec), to_stream(stream)));
}

bool gpu_graph_destroy(gpu_graph_t graph)
{
	return graph == 0 || GPU_CHECK(gpuGraphDestroy(reinterpret_cast<gpuGraph_t>(graph)));
}

bool gpu_graph_exec_destroy(gpu_graph_exec_t exec)
{
	return exec == 0 || GPU_CHECK(gpuGraphExecDestroy(reinterpret_cast<gpuGraphExec_t>(exec)));
}

__global__ void k_ts_set(unsigned int* d_ts, unsigned int val)
{
	if (blockIdx.x == 0 && threadIdx.x == 0)
		*d_ts = val;
}

__global__ void k_ts_add(unsigned int* d_ts, unsigned int delta)
{
	if (blockIdx.x == 0 && threadIdx.x == 0)
		*d_ts += delta;
}

bool gpu_ts_set(unsigned int* d_ts, unsigned int val, gpu_stream_t stream)
{
	if (!d_ts)
		return GPU_CHECK(gpuErrorInvalidValue);
	k_ts_set<<<1, 1, 0, to_stream(stream)>>>(d_ts, val);
	return GPU_CHECK_LAUNCH();
}

bool gpu_ts_add(unsigned int* d_ts, unsigned int delta, gpu_stream_t stream)
{
	if (!d_ts)
		return GPU_CHECK(gpuErrorInvalidValue);
	k_ts_add<<<1, 1, 0, to_stream(stream)>>>(d_ts, delta);
	return GPU_CHECK_LAUNCH();
}

// a*b+c exactly as the kernels write such expressions. With contraction on,
// the compiler fuses it into one FMA.
__global__ void k_probe_mad(const float* __restrict__ in, float* __restrict__ out)
{
	if (blockIdx.x == 0 && threadIdx.x == 0)
	{
		out[0] = in[0] * in[1] + in[2];
		out[1] = in[3] * in[4];	// subnormal * 1
	}
}

bool gpu_probe_fp_semantics(gpu_fp_semantics* out)
{
	memset(out, 0, sizeof(*out));
	// a*b = 1 + 2^-11 + 2^-24 exactly; the 2^-24 is a rounding tie that
	// fl() drops, so fl(fl(a*b)+c) = 0 while fma(a,b,c) = 2^-24.
	const float a = 1.0f + std::ldexp(1.0f, -12);
	const float c = -(1.0f + std::ldexp(1.0f, -11));
	const float sub = std::ldexp(1.0f, -140);	// subnormal (min normal is 2^-126)
	float h_in[5] = {a, a, c, sub, 1.0f};
	float h_out[2] = {0, 0};

	volatile float prod = a * a;	// volatile: the host side must not contract either
	out->mad_separate = prod + c;
	out->fma_result = std::fma(a, a, c);
	out->subnormal_result = -1;

	float* d = 0;
	if (!gpu_malloc((void**)&d, 7 * sizeof(float)))
		return false;
	bool ok = GPU_CHECK(gpuMemcpy(d, h_in, sizeof(h_in), gpuMemcpyHostToDevice));
	if (ok)
	{
		k_probe_mad<<<1, 1, 0, 0>>>(d, d + 5);
		ok = GPU_CHECK_LAUNCH() && GPU_CHECK(gpuDeviceSynchronize())
			 && GPU_CHECK(gpuMemcpy(h_out, d + 5, sizeof(h_out), gpuMemcpyDeviceToHost));
	}
	gpu_free(d);
	if (!ok)
		return false;
	out->mad_result = h_out[0];
	out->subnormal_result = h_out[1];
	out->contract_off = (h_out[0] == out->mad_separate) && (out->mad_separate != out->fma_result);
	out->flush_to_zero = (h_out[1] == 0.0f);
	return true;
}
