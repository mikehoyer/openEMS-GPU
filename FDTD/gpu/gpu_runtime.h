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

#ifndef GPU_RUNTIME_H
#define GPU_RUNTIME_H

// Backend selection for the device sources (*.cu) of the GPU engine. They are
// compiled as HIP by clang or hipcc, or as CUDA by nvcc, and use only the
// neutral gpu* names below. Host code compiled by the C++ compiler never
// includes this header; it uses the POD facade in gpu_backend.h.

#if defined(__HIPCC__)

#include <hip/hip_runtime.h>

#define GPU_BACKEND_NAME "HIP"

typedef hipError_t gpuError_t;
typedef hipStream_t gpuStream_t;
typedef hipEvent_t gpuEvent_t;
typedef hipGraph_t gpuGraph_t;
typedef hipGraphExec_t gpuGraphExec_t;
typedef hipDeviceProp_t gpuDeviceProp_t;

#define gpuSuccess                 hipSuccess
#define gpuErrorInvalidValue       hipErrorInvalidValue
#define gpuErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define gpuMalloc                  hipMalloc
#define gpuFree                    hipFree
#define gpuMallocHost(p, n)        hipHostMalloc((p), (n), hipHostMallocDefault)
#define gpuFreeHost                hipHostFree
#define gpuMemcpy                  hipMemcpy
#define gpuMemcpyAsync             hipMemcpyAsync
#define gpuMemcpy2DAsync           hipMemcpy2DAsync
#define gpuMemcpyPeerAsync         hipMemcpyPeerAsync
#define gpuDeviceCanAccessPeer     hipDeviceCanAccessPeer
#define gpuDeviceEnablePeerAccess  hipDeviceEnablePeerAccess
#define gpuMemcpyHostToDevice      hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost      hipMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice    hipMemcpyDeviceToDevice
#define gpuMemset                  hipMemset
#define gpuMemsetAsync             hipMemsetAsync
#define gpuMemGetInfo              hipMemGetInfo
#define gpuStreamCreate            hipStreamCreate
#define gpuStreamCreateWithFlags   hipStreamCreateWithFlags
#define gpuStreamNonBlocking       hipStreamNonBlocking
#define gpuStreamDestroy           hipStreamDestroy
#define gpuStreamSynchronize       hipStreamSynchronize
#define gpuStreamWaitEvent         hipStreamWaitEvent
#define gpuStreamBeginCapture      hipStreamBeginCapture
#define gpuStreamEndCapture        hipStreamEndCapture
#define gpuStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define gpuGraphInstantiate(e, g)  hipGraphInstantiate((e), (g), NULL, NULL, 0)
#define gpuGraphLaunch             hipGraphLaunch
#define gpuGraphDestroy            hipGraphDestroy
#define gpuGraphExecDestroy        hipGraphExecDestroy
#define gpuEventCreate             hipEventCreate
#define gpuEventCreateWithFlags    hipEventCreateWithFlags
#define gpuEventDisableTiming      hipEventDisableTiming
#define gpuEventDestroy            hipEventDestroy
#define gpuEventRecord             hipEventRecord
#define gpuEventSynchronize        hipEventSynchronize
#define gpuEventElapsedTime        hipEventElapsedTime
#define gpuDeviceSynchronize       hipDeviceSynchronize
#define gpuGetLastError            hipGetLastError
#define gpuGetErrorString          hipGetErrorString
#define gpuGetDeviceCount          hipGetDeviceCount
#define gpuGetDevice               hipGetDevice
#define gpuSetDevice               hipSetDevice
#define gpuGetDeviceProperties     hipGetDeviceProperties
#define gpuRuntimeGetVersion       hipRuntimeGetVersion
#define gpuDriverGetVersion        hipDriverGetVersion

// Architecture name as the runtime reports it, e.g. "gfx1100".
#define GPU_ARCH_NAME(prop, buf, len) snprintf((buf), (len), "%s", (prop).gcnArchName)

#else

#include <cuda_runtime.h>

#define GPU_BACKEND_NAME "CUDA"

typedef cudaError_t gpuError_t;
typedef cudaStream_t gpuStream_t;
typedef cudaEvent_t gpuEvent_t;
typedef cudaGraph_t gpuGraph_t;
typedef cudaGraphExec_t gpuGraphExec_t;
typedef cudaDeviceProp gpuDeviceProp_t;

#define gpuSuccess                 cudaSuccess
#define gpuErrorInvalidValue       cudaErrorInvalidValue
#define gpuErrorPeerAccessAlreadyEnabled cudaErrorPeerAccessAlreadyEnabled
#define gpuMalloc                  cudaMalloc
#define gpuFree                    cudaFree
#define gpuMallocHost(p, n)        cudaMallocHost((p), (n))
#define gpuFreeHost                cudaFreeHost
#define gpuMemcpy                  cudaMemcpy
#define gpuMemcpyAsync             cudaMemcpyAsync
#define gpuMemcpy2DAsync           cudaMemcpy2DAsync
#define gpuMemcpyPeerAsync         cudaMemcpyPeerAsync
#define gpuDeviceCanAccessPeer     cudaDeviceCanAccessPeer
#define gpuDeviceEnablePeerAccess  cudaDeviceEnablePeerAccess
#define gpuMemcpyHostToDevice      cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost      cudaMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice    cudaMemcpyDeviceToDevice
#define gpuMemset                  cudaMemset
#define gpuMemsetAsync             cudaMemsetAsync
#define gpuMemGetInfo              cudaMemGetInfo
#define gpuStreamCreate            cudaStreamCreate
#define gpuStreamCreateWithFlags   cudaStreamCreateWithFlags
#define gpuStreamNonBlocking       cudaStreamNonBlocking
#define gpuStreamDestroy           cudaStreamDestroy
#define gpuStreamSynchronize       cudaStreamSynchronize
#define gpuStreamWaitEvent         cudaStreamWaitEvent
#define gpuStreamBeginCapture      cudaStreamBeginCapture
#define gpuStreamEndCapture        cudaStreamEndCapture
#define gpuStreamCaptureModeThreadLocal cudaStreamCaptureModeThreadLocal
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
#define gpuGraphInstantiate(e, g)  cudaGraphInstantiate((e), (g), 0)
#else
#define gpuGraphInstantiate(e, g)  cudaGraphInstantiate((e), (g), NULL, NULL, 0)
#endif
#define gpuGraphLaunch             cudaGraphLaunch
#define gpuGraphDestroy            cudaGraphDestroy
#define gpuGraphExecDestroy        cudaGraphExecDestroy
#define gpuEventCreate             cudaEventCreate
#define gpuEventCreateWithFlags    cudaEventCreateWithFlags
#define gpuEventDisableTiming      cudaEventDisableTiming
#define gpuEventDestroy            cudaEventDestroy
#define gpuEventRecord             cudaEventRecord
#define gpuEventSynchronize        cudaEventSynchronize
#define gpuEventElapsedTime        cudaEventElapsedTime
#define gpuDeviceSynchronize       cudaDeviceSynchronize
#define gpuGetLastError            cudaGetLastError
#define gpuGetErrorString          cudaGetErrorString
#define gpuGetDeviceCount          cudaGetDeviceCount
#define gpuGetDevice               cudaGetDevice
#define gpuSetDevice               cudaSetDevice
#define gpuGetDeviceProperties     cudaGetDeviceProperties
#define gpuRuntimeGetVersion       cudaRuntimeGetVersion
#define gpuDriverGetVersion        cudaDriverGetVersion

// CUDA has no architecture string; format the compute capability, "sm_120".
#define GPU_ARCH_NAME(prop, buf, len) snprintf((buf), (len), "sm_%d%d", (prop).major, (prop).minor)

#endif

// Evaluates a runtime call. On failure the first error (code, message,
// expression, location) is recorded in the backend status, see
// gpu_status_ok()/gpu_status_message() in gpu_backend.h, and the macro yields
// false. It never throws: an exception must not reach openEMS::SetupFDTD or
// RunFDTD, which Python calls without exception translation.
bool gpu_record_error(gpuError_t err, const char* expr, const char* file, int line);
#define GPU_CHECK(expr) gpu_record_error((expr), #expr, __FILE__, __LINE__)

// Checks a kernel launch (launch configuration errors only; faults during
// execution surface at the next synchronizing call).
#define GPU_CHECK_LAUNCH() gpu_record_error(gpuGetLastError(), "kernel launch", __FILE__, __LINE__)

// Optional page-locked host allocation: returns false without touching the
// process-wide error status when pinned memory is unavailable.
bool gpu_try_malloc_host(void** hptr, size_t bytes);

#endif // GPU_RUNTIME_H
