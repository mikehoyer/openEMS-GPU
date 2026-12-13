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

#include "operator_gpu.h"
#include "engine_gpu.h"
#include "tools/useful.h"

#include <cstring>
#include <stdint.h>

using std::cout;
using std::endl;

Operator_GPU* Operator_GPU::New(unsigned int numThreads)
{
	cout << "Create FDTD operator (GPU engine: compressed SSE setup + multi-threading)" << endl;
	Operator_GPU* op = new Operator_GPU();
	op->setNumThreads(numThreads);
	op->Init();
	return op;
}

Operator_GPU::Operator_GPU() : Operator_Multithread()
{
}

Operator_GPU::~Operator_GPU()
{
}

Engine* Operator_GPU::CreateEngine()
{
	m_Engine = Engine_GPU::New(this);
	return m_Engine;
}

const char* Operator_GPU::CoeffName(CoeffKind kind)
{
	static const char* names[] = {"vv", "vi", "ii", "iv"};
	return names[kind];
}

FDTD_FLOAT Operator_GPU::GetOperatorCoeff(const Operator_Multithread* op, CoeffKind kind, unsigned int n,
										  unsigned int x, unsigned int y, unsigned int z)
{
	switch (kind)
	{
	case COEFF_VV:
		return op->GetVV(n, x, y, z);
	case COEFF_VI:
		return op->GetVI(n, x, y, z);
	case COEFF_II:
		return op->GetII(n, x, y, z);
	default:
		return op->GetIV(n, x, y, z);
	}
}

unsigned int Operator_GPU::GetOperatorNumThreads(const Operator_Multithread* op)
{
	return op ? op->m_numThreads : 1;
}

FDTD_FLOAT Operator_GPU::GetCoeff(CoeffKind kind, unsigned int n, unsigned int x, unsigned int y, unsigned int z) const
{
	return GetOperatorCoeff(this, kind, n, x, y, z);
}

void Operator_GPU::FlattenOperatorLines(const Operator_Multithread* op, unsigned int n, CoeffKind kind, float* dst,
										unsigned int nzp, unsigned int startX, unsigned int stopX, unsigned int xOrigin)
{
	const unsigned int ny = op->numLines[1];
	const unsigned int nz = op->numLines[2];
	if (op->m_Use_Compression)
	{
		// The compressed store: z = lane*numVectors + kv lives in lane `lane`
		// of the f4vector at m_Op_index(x, y, kv), as in GetVV().
		const std::vector<f4vector, aligned_allocator<f4vector> >* arr;
		switch (kind)
		{
		case COEFF_VV:
			arr = &op->f4_vv_Compressed[n];
			break;
		case COEFF_VI:
			arr = &op->f4_vi_Compressed[n];
			break;
		case COEFF_II:
			arr = &op->f4_ii_Compressed[n];
			break;
		default:
			arr = &op->f4_iv_Compressed[n];
			break;
		}
		const f4vector* c = arr->data();
		const unsigned int numVectors = op->numVectors;
		for (unsigned int x = startX; x < stopX; ++x)
			for (unsigned int y = 0; y < ny; ++y)
			{
				float* row = dst + ((size_t)(x - xOrigin) * ny + y) * nzp;
				for (unsigned int kv = 0; kv < numVectors; ++kv)
				{
					const f4vector& v = c[op->m_Op_index(x, y, kv)];
					for (unsigned int lane = 0; lane < 4; ++lane)
					{
						unsigned int z = lane * numVectors + kv;
						if (z < nz)
							row[z] = v.f[lane];
					}
				}
				if (nzp > nz)
					memset(row + nz, 0, (nzp - nz) * sizeof(float));
			}
		return;
	}
	for (unsigned int x = startX; x < stopX; ++x)
		for (unsigned int y = 0; y < ny; ++y)
		{
			float* row = dst + ((size_t)(x - xOrigin) * ny + y) * nzp;
			for (unsigned int z = 0; z < nz; ++z)
				row[z] = GetOperatorCoeff(op, kind, n, x, y, z);
			if (nzp > nz)
				memset(row + nz, 0, (nzp - nz) * sizeof(float));
		}
}

void Operator_GPU::FlattenOperatorCoefficients(const Operator_Multithread* op, unsigned int n, CoeffKind kind,
											   float* dst, unsigned int nzp, unsigned int numThreads,
											   unsigned int xBegin, unsigned int xCount)
{
	const unsigned int nx = (xCount > 0) ? xCount : (op->numLines[0] - xBegin);
	if (nx == 0)
		return;
	if (numThreads == 0 || numThreads > AvailableThreads())
		numThreads = AvailableThreads();
	if (numThreads > nx)
		numThreads = nx;
	if (numThreads <= 1)
	{
		FlattenOperatorLines(op, n, kind, dst, nzp, xBegin, xBegin + nx, xBegin);
		return;
	}
	std::vector<unsigned int> jobs = AssignJobs2Threads(nx, numThreads, true);
	boost::thread_group threads;
	unsigned int start = xBegin;
	for (size_t t = 0; t < jobs.size(); ++t)
	{
		unsigned int stop = start + jobs[t];
		threads.create_thread([=]() { FlattenOperatorLines(op, n, kind, dst, nzp, start, stop, xBegin); });
		start = stop;
	}
	threads.join_all();
}

void Operator_GPU::FlattenCoefficients(unsigned int n, CoeffKind kind, float* dst, unsigned int nzp,
									   unsigned int numThreads) const
{
	FlattenOperatorCoefficients(this, n, kind, dst, nzp, numThreads);
}

namespace
{
struct CoeffKey
{
	uint32_t b[6];
	bool operator==(const CoeffKey& o) const
	{
		return memcmp(b, o.b, sizeof(b)) == 0;
	}
};

inline uint64_t coeff_key_hash(const CoeffKey& k)
{
	uint64_t h = 1469598103934665603ULL;	// FNV-1a over the 6 words
	for (int n = 0; n < 6; ++n)
	{
		h ^= k.b[n];
		h *= 1099511628211ULL;
	}
	return h ^ (h >> 32);
}

// Flat open-addressing hash map from 6-word CoeffKey -> row index.
// Avoids per-node heap allocations of std::unordered_map on 1M+ distinct sets.
class CoeffKeyTable
{
public:
	enum : unsigned int { EMPTY = ~0u };

	explicit CoeffKeyTable(size_t initial_cap = 1024)
	{
		size_t cap = 1024;
		while (cap < initial_cap)
			cap <<= 1;
		m_mask = cap - 1;
		m_size = 0;
		m_vals.assign(cap, EMPTY);
		m_keys.resize(cap);
	}

	// Returns existing row id, or inserts new_id if absent (returns new_id).
	unsigned int find_or_insert(const CoeffKey& k, unsigned int new_id, bool& inserted)
	{
		if ((m_size + 1) * 10 >= (m_mask + 1) * 7)
			rehash((m_mask + 1) * 2);
		size_t slot = (size_t)coeff_key_hash(k) & m_mask;
		while (true)
		{
			unsigned int v = m_vals[slot];
			if (v == EMPTY)
			{
				m_keys[slot] = k;
				m_vals[slot] = new_id;
				++m_size;
				inserted = true;
				return new_id;
			}
			if (m_keys[slot] == k)
			{
				inserted = false;
				return v;
			}
			slot = (slot + 1) & m_mask;
		}
	}

private:
	void rehash(size_t new_cap)
	{
		std::vector<CoeffKey> old_keys;
		std::vector<unsigned int> old_vals;
		old_keys.swap(m_keys);
		old_vals.swap(m_vals);
		m_keys.resize(new_cap);
		m_vals.assign(new_cap, EMPTY);
		m_mask = new_cap - 1;
		for (size_t i = 0; i < old_vals.size(); ++i)
		{
			unsigned int v = old_vals[i];
			if (v == EMPTY)
				continue;
			size_t slot = (size_t)coeff_key_hash(old_keys[i]) & m_mask;
			while (m_vals[slot] != EMPTY)
				slot = (slot + 1) & m_mask;
			m_keys[slot] = old_keys[i];
			m_vals[slot] = v;
		}
	}

	size_t m_mask;
	size_t m_size;
	std::vector<CoeffKey> m_keys;
	std::vector<unsigned int> m_vals;
};
}

bool Operator_GPU::CompressOperatorCoefficients(const Operator_Multithread* op, std::vector<float> rows[2],
												std::vector<unsigned int> idx[2], unsigned int nzp, size_t maxRows,
												size_t distinct[2], unsigned int xBegin, unsigned int xCount)
{
	for (int h = 0; h < 2; ++h)
	{
		rows[h].clear();
		idx[h].clear();
		distinct[h] = 0;
	}
	if (!op->m_Use_Compression)
		return false;
	const unsigned int nx = (xCount > 0) ? xCount : (op->numLines[0] - xBegin);
	const unsigned int ny = op->numLines[1], nz = op->numLines[2];
	const unsigned int numVectors = op->numVectors;
	const size_t nvec = op->f4_vv_Compressed[0].size();
	const unsigned int UNSET = ~0u;
	// per half step: the coefficient pair and, filled on first use, the
	// row of lane l of SSE vector r
	const std::vector<f4vector, aligned_allocator<f4vector> >* arr[2][2][3];
	for (int n = 0; n < 3; ++n)
	{
		arr[0][0][n] = &op->f4_vv_Compressed[n];
		arr[0][1][n] = &op->f4_vi_Compressed[n];
		arr[1][0][n] = &op->f4_ii_Compressed[n];
		arr[1][1][n] = &op->f4_iv_Compressed[n];
	}
	bool half_ok[2] = {true, true};
	auto compress_half = [&](int h) {
		const f4vector* p0[3] = {arr[h][0][0]->data(), arr[h][0][1]->data(), arr[h][0][2]->data()};
		const f4vector* p1[3] = {arr[h][1][0]->data(), arr[h][1][1]->data(), arr[h][1][2]->data()};
		std::vector<unsigned int> lane_row(nvec * 4, UNSET);
		size_t init_cap = std::min(nvec * 4, maxRows);
		CoeffKeyTable seen(init_cap > 1024 ? std::min(init_cap, (size_t)65536) : 1024);
		idx[h].assign((size_t)nx * ny * nzp, 0);
		size_t found = 0;
		bool ok = true;
		for (unsigned int lx = 0; ok && lx < nx; ++lx)
		{
			const unsigned int x = xBegin + lx;
			for (unsigned int y = 0; ok && y < ny; ++y)
			{
				unsigned int* row = &idx[h][((size_t)lx * ny + y) * nzp];
				unsigned int kv = 0, lane = 0;
				for (unsigned int z = 0; z < nz; ++z)
				{
					const size_t vec_idx = (size_t)op->m_Op_index(x, y, kv);
					const size_t p = vec_idx * 4 + lane;
					unsigned int r = lane_row[p];
					if (r == UNSET)
					{
						CoeffKey key;
						for (int n = 0; n < 3; ++n)
						{
							memcpy(&key.b[n], &p0[n][vec_idx].f[lane], sizeof(float));
							memcpy(&key.b[3 + n], &p1[n][vec_idx].f[lane], sizeof(float));
						}
						if (found >= maxRows)
						{
							// Still check if key already exists before aborting
							bool inserted = false;
							unsigned int existing = seen.find_or_insert(key, (unsigned int)found, inserted);
							if (inserted)
							{
								ok = false;
								break;
							}
							r = lane_row[p] = existing;
						}
						else
						{
							bool inserted = false;
							r = seen.find_or_insert(key, (unsigned int)found, inserted);
							if (inserted)
							{
								++found;
								const size_t base = rows[h].size();
								rows[h].resize(base + 6);
								memcpy(&rows[h][base], key.b, sizeof(key.b));
							}
							lane_row[p] = r;
						}
					}
					row[z] = r;
					if (++kv == numVectors)
					{
						kv = 0;
						++lane;
					}
				}
			}
		}
		distinct[h] = found;
		half_ok[h] = ok;
	};

	if (nx * (size_t)ny * nz >= 65536 && AvailableThreads() >= 2)
	{
		boost::thread t0([&]() { compress_half(0); });
		compress_half(1);
		t0.join();
	}
	else
	{
		compress_half(0);
		if (half_ok[0])
			compress_half(1);
	}
	bool ok = half_ok[0] && half_ok[1];
	if (!ok)
	{
		for (int h = 0; h < 2; ++h)
		{
			std::vector<float>().swap(rows[h]);
			std::vector<unsigned int>().swap(idx[h]);
		}
	}
	return ok;
}

bool Operator_GPU::CompressCoefficients(std::vector<float> rows[2], std::vector<unsigned int> idx[2],
										unsigned int nzp, size_t maxRows, size_t distinct[2]) const
{
	return CompressOperatorCoefficients(this, rows, idx, nzp, maxRows, distinct);
}
