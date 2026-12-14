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

// Footprint gather of the host mirror: copies the field values the
// processing reads into one compact buffer, which goes to pinned host
// memory in a single transfer. Pure data movement, no arithmetic.

#include "gpu_runtime.h"
#include "gpu_backend.h"

#include <algorithm>
#include <new>

namespace
{

inline gpuStream_t to_stream(gpu_stream_t s)
{
	return reinterpret_cast<gpuStream_t>(s);
}

const unsigned GATHER_BLOCK = 256;

__global__ void __launch_bounds__(GATHER_BLOCK)
k_gather(size_t count, size_t count0, const unsigned* __restrict__ idx, const float* __restrict__ field0,
		 const float* __restrict__ field1, float* __restrict__ out)
{
	const size_t t = (size_t)blockIdx.x * GATHER_BLOCK + threadIdx.x;
	if (t < count)
		out[t] = (t < count0 ? field0 : field1)[idx[t]];
}

} // namespace

struct gpu_gather
{
	size_t count;		// indices in use
	size_t count0;		// of which into field0 (the first ones)
	size_t capacity;	// indices the buffers hold
	unsigned* d_idx;	// [capacity]
	float* d_out;		// [capacity]
	float* h_out;		// [capacity], pinned unless h_pinned is false
	bool h_pinned;
};

namespace
{

void release(gpu_gather* g)
{
	gpu_free(g->d_idx);
	gpu_free(g->d_out);
	if (g->h_pinned)
		gpu_free_host(g->h_out);
	else
		delete[] g->h_out;
	g->d_idx = NULL;
	g->d_out = NULL;
	g->h_out = NULL;
	g->h_pinned = false;
	g->capacity = 0;
	g->count = 0;
	g->count0 = 0;
}

bool reserve(gpu_gather* g, size_t count)
{
	if (count <= g->capacity)
		return true;
	release(g);
	// some headroom, as the footprint grows by a processing at a time
	size_t cap = std::max(count + count / 4, (size_t)1024);
	if (!gpu_malloc((void**)&g->d_idx, cap * sizeof(unsigned)) || !gpu_malloc((void**)&g->d_out, cap * sizeof(float)))
	{
		release(g);
		return false;
	}
	if (gpu_try_malloc_host((void**)&g->h_out, cap * sizeof(float)))
		g->h_pinned = true;
	else
	{
		// Pinned memory is an optimisation: fall back to pageable memory.
		g->h_out = new (std::nothrow) float[cap];
		if (!g->h_out)
		{
			release(g);
			return GPU_CHECK(gpuErrorInvalidValue);
		}
	}
	g->capacity = cap;
	return true;
}

} // namespace

gpu_gather* gpu_gather_create()
{
	gpu_gather* g = new (std::nothrow) gpu_gather();
	if (!g)
		GPU_CHECK(gpuErrorInvalidValue);
	return g;
}

void gpu_gather_destroy(gpu_gather* g)
{
	if (!g)
		return;
	release(g);
	delete g;
}

bool gpu_gather_set(gpu_gather* g, const unsigned* idx, size_t count0, size_t count1, size_t limit,
					gpu_stream_t stream)
{
	size_t count = count0 + count1;
	if (!g || (count && !idx))
		return GPU_CHECK(gpuErrorInvalidValue);
	for (size_t t = 0; t < count; ++t)
		if (idx[t] >= limit)
			return GPU_CHECK(gpuErrorInvalidValue);
	if (!reserve(g, count))
		return false;
	g->count = 0;
	g->count0 = 0;
	// idx is pageable and only valid during the call: wait for the copy.
	if (count && !(gpu_memcpy_h2d(g->d_idx, idx, count * sizeof(unsigned), stream) && gpu_stream_sync(stream)))
		return false;
	g->count = count;
	g->count0 = count0;
	return true;
}

size_t gpu_gather_count(const gpu_gather* g, int field)
{
	if (!g)
		return 0;
	return field == 0 ? g->count0 : g->count - g->count0;
}

size_t gpu_gather_device_bytes(const gpu_gather* g)
{
	return g ? g->capacity * (sizeof(unsigned) + sizeof(float)) : 0;
}

size_t gpu_gather_host_bytes(const gpu_gather* g)
{
	return g ? g->capacity * sizeof(float) : 0;
}

bool gpu_gather_launch(gpu_gather* g, const float* field0, const float* field1, gpu_stream_t stream)
{
	if (!g || (g->count0 && !field0) || (g->count > g->count0 && !field1))
		return GPU_CHECK(gpuErrorInvalidValue);
	if (g->count == 0)
		return true;
	size_t blocks = (g->count + GATHER_BLOCK - 1) / GATHER_BLOCK;
	if (blocks > 0x7fffffffu)
		return GPU_CHECK(gpuErrorInvalidValue);
	k_gather<<<(unsigned)blocks, GATHER_BLOCK, 0, to_stream(stream)>>>(g->count, g->count0, g->d_idx, field0, field1,
																	   g->d_out);
	return GPU_CHECK_LAUNCH() && gpu_memcpy_d2h(g->h_out, g->d_out, g->count * sizeof(float), stream);
}

const float* gpu_gather_result(const gpu_gather* g)
{
	return g ? g->h_out : NULL;
}
