/*
*	Copyright (C) 2010 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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

#include "operator_sse_compressed.h"
#include "engine_sse_compressed.h"
#include "engine_sse.h"

#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

using std::cout;
using std::endl;

Operator_SSE_Compressed* Operator_SSE_Compressed::New()
{
	cout << "Create FDTD operator (compressed SSE)" << endl;
	Operator_SSE_Compressed* op = new Operator_SSE_Compressed();
	op->Init();
	return op;
}

Operator_SSE_Compressed::Operator_SSE_Compressed() : Operator_sse()
{
	m_Use_Compression = false;
}

Operator_SSE_Compressed::~Operator_SSE_Compressed()
{
	Delete();
}

Engine* Operator_SSE_Compressed::CreateEngine()
{
	if (!m_Use_Compression)
		//! create a default sse-engine
		m_Engine = Engine_sse::New(this);
  else
	  m_Engine = Engine_SSE_Compressed::New(this);
	return m_Engine;
}

int Operator_SSE_Compressed::CalcECOperator( DebugFlags debugFlags )
{
	int ErrCode = Operator_sse::CalcECOperator( debugFlags );
	m_Use_Compression = false;
	m_Use_Compression = CompressOperator();

	return ErrCode;
}

void Operator_SSE_Compressed::Init()
{
	Operator_sse::Init();
	m_Use_Compression = false;
}

void Operator_SSE_Compressed::Delete()
{
	m_Use_Compression = false;
	for (int n=0; n<3; n++)
	{
		f4_vv_Compressed[n].clear();
		f4_vi_Compressed[n].clear();
		f4_iv_Compressed[n].clear();
		f4_ii_Compressed[n].clear();
	}
}

void Operator_SSE_Compressed::Reset()
{
	Delete();
	Operator_sse::Reset();
}

void Operator_SSE_Compressed::InitOperator()
{
	//cleanup compression
	m_Use_Compression = false;
	for (int n=0; n<3; n++)
	{
		f4_vv_Compressed[n].clear();
		f4_vi_Compressed[n].clear();
		f4_iv_Compressed[n].clear();
		f4_ii_Compressed[n].clear();
	}

	Operator_sse::InitOperator();
	m_Op_index.Init("Op_index", numLines);
}

void Operator_SSE_Compressed::ShowStat() const
{
	Operator_sse::ShowStat();

	cout << "SSE compression enabled\t: " << (m_Use_Compression?"yes":"no") << endl;
	cout << "Unique SSE operators\t: " << f4_vv_Compressed->size() << endl;
	cout << "-----------------------------------" << endl;
}

namespace {

static inline uint32_t CanonFloatBits(float v)
{
	uint32_t bits;
	memcpy(&bits, &v, sizeof(bits));
	return (bits == 0x80000000u) ? 0u : bits;
}

static inline uint64_t HashVec4(uint64_t h, const f4vector& v)
{
	for (int c = 0; c < 4; ++c)
	{
		h ^= CanonFloatBits(v.f[c]);
		h *= 1099511628211ULL;
	}
	return h;
}

static inline uint64_t HashCoeff(const f4vector vv[3], const f4vector vi[3],
								 const f4vector iv[3], const f4vector ii[3])
{
	uint64_t h = 14695981039346656037ULL;
	for (int n = 0; n < 3; ++n)
	{
		h = HashVec4(h, vv[n]);
		h = HashVec4(h, vi[n]);
		h = HashVec4(h, iv[n]);
		h = HashVec4(h, ii[n]);
	}
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdULL;
	h ^= h >> 33;
	return h;
}

static inline bool Vec4Equal(const f4vector& a, const f4vector& b)
{
	for (int c = 0; c < 4; ++c)
		if (CanonFloatBits(a.f[c]) != CanonFloatBits(b.f[c]))
			return false;
	return true;
}

} // namespace

bool Operator_SSE_Compressed::CompressOperator()
{
	if (g_settings.GetVerboseLevel()>0)
		cout << "Compressing the FDTD operator... this may take a while..." << endl;

	ArrayLib::ArrayNIJK<f4vector>& f4_vv = *f4_vv_ptr;
	ArrayLib::ArrayNIJK<f4vector>& f4_vi = *f4_vi_ptr;
	ArrayLib::ArrayNIJK<f4vector>& f4_iv = *f4_iv_ptr;
	ArrayLib::ArrayNIJK<f4vector>& f4_ii = *f4_ii_ptr;

	const uint32_t kEmpty = 0xFFFFFFFFu;
	size_t tableCap = 4096;
	std::vector<uint32_t> table(tableCap, kEmpty);
	std::vector<uint64_t> hashes;
	hashes.reserve(1024);

	auto rehash = [&](size_t newCap) {
		std::vector<uint32_t> next(newCap, kEmpty);
		const size_t mask = newCap - 1;
		for (uint32_t idx = 0; idx < (uint32_t)hashes.size(); ++idx)
		{
			size_t slot = (size_t)hashes[idx] & mask;
			while (next[slot] != kEmpty)
				slot = (slot + 1) & mask;
			next[slot] = idx;
		}
		table.swap(next);
		tableCap = newCap;
	};

	unsigned int pos[3];
	for (pos[0]=0; pos[0]<numLines[0]; ++pos[0])
	{
		for (pos[1]=0; pos[1]<numLines[1]; ++pos[1])
		{
			for (pos[2]=0; pos[2]<numVectors; ++pos[2])
			{
				const f4vector vv[3] = { f4_vv(0, pos[0], pos[1], pos[2]), f4_vv(1, pos[0], pos[1], pos[2]), f4_vv(2, pos[0], pos[1], pos[2]) };
				const f4vector vi[3] = { f4_vi(0, pos[0], pos[1], pos[2]), f4_vi(1, pos[0], pos[1], pos[2]), f4_vi(2, pos[0], pos[1], pos[2]) };
				const f4vector iv[3] = { f4_iv(0, pos[0], pos[1], pos[2]), f4_iv(1, pos[0], pos[1], pos[2]), f4_iv(2, pos[0], pos[1], pos[2]) };
				const f4vector ii[3] = { f4_ii(0, pos[0], pos[1], pos[2]), f4_ii(1, pos[0], pos[1], pos[2]), f4_ii(2, pos[0], pos[1], pos[2]) };

				const uint64_t h = HashCoeff(vv, vi, iv, ii);
				const size_t mask = tableCap - 1;
				size_t slot = (size_t)h & mask;
				uint32_t found = kEmpty;
				while (table[slot] != kEmpty)
				{
					const uint32_t idx = table[slot];
					if (hashes[idx] == h &&
						Vec4Equal(f4_vv_Compressed[0][idx], vv[0]) &&
						Vec4Equal(f4_vv_Compressed[1][idx], vv[1]) &&
						Vec4Equal(f4_vv_Compressed[2][idx], vv[2]) &&
						Vec4Equal(f4_vi_Compressed[0][idx], vi[0]) &&
						Vec4Equal(f4_vi_Compressed[1][idx], vi[1]) &&
						Vec4Equal(f4_vi_Compressed[2][idx], vi[2]) &&
						Vec4Equal(f4_iv_Compressed[0][idx], iv[0]) &&
						Vec4Equal(f4_iv_Compressed[1][idx], iv[1]) &&
						Vec4Equal(f4_iv_Compressed[2][idx], iv[2]) &&
						Vec4Equal(f4_ii_Compressed[0][idx], ii[0]) &&
						Vec4Equal(f4_ii_Compressed[1][idx], ii[1]) &&
						Vec4Equal(f4_ii_Compressed[2][idx], ii[2]))
					{
						found = idx;
						break;
					}
					slot = (slot + 1) & mask;
				}

				if (found == kEmpty)
				{
					const uint32_t index = (uint32_t)f4_vv_Compressed[0].size();
					for (int n=0; n<3; n++)
					{
						f4_vv_Compressed[n].push_back( vv[n] );
						f4_vi_Compressed[n].push_back( vi[n] );
						f4_iv_Compressed[n].push_back( iv[n] );
						f4_ii_Compressed[n].push_back( ii[n] );
					}
					hashes.push_back(h);
					table[slot] = index;
					m_Op_index(pos[0], pos[1], pos[2]) = index;
					if ((hashes.size() + 1) * 2 >= tableCap)
						rehash(tableCap * 2);
				}
				else
				{
					m_Op_index(pos[0], pos[1], pos[2]) = found;
				}
			}
		}
	}

	delete f4_vv_ptr;
	delete f4_vi_ptr;
	delete f4_iv_ptr;
	delete f4_ii_ptr;
	f4_vv_ptr = NULL;
	f4_vi_ptr = NULL;
	f4_iv_ptr = NULL;
	f4_ii_ptr = NULL;

	return true;
}




// ----------------------------------------------------------------------------

SSE_coeff::SSE_coeff( f4vector vv[3], f4vector vi[3], f4vector iv[3], f4vector ii[3] )
{
	for (int n=0; n<3; n++)
	{
		m_vv[n] = vv[n];
		m_vi[n] = vi[n];
		m_iv[n] = iv[n];
		m_ii[n] = ii[n];
	}
}

bool SSE_coeff::operator==( const SSE_coeff& other ) const
{
	for (int n=0; n<3; n++)
	{
		if (memcmp( &(m_vv[n]), &(other.m_vv[n]), sizeof(f4vector) ) != 0) return false;
		if (memcmp( &(m_vi[n]), &(other.m_vi[n]), sizeof(f4vector) ) != 0) return false;
		if (memcmp( &(m_iv[n]), &(other.m_iv[n]), sizeof(f4vector) ) != 0) return false;
		if (memcmp( &(m_ii[n]), &(other.m_ii[n]), sizeof(f4vector) ) != 0) return false;
	}
	return true;
}
bool SSE_coeff::operator!=( const SSE_coeff& other ) const
{
	return !(*this == other);
}
bool SSE_coeff::operator<( const SSE_coeff& other ) const
{
	for (int n=0; n<3; n++)
	{
		for (int c=0; c<4; c++)
		{
			if (m_vv[n].f[c] > other.m_vv[n].f[c]) return false;
			if (m_vv[n].f[c] < other.m_vv[n].f[c]) return true;
			if (m_vi[n].f[c] > other.m_vi[n].f[c]) return false;
			if (m_vi[n].f[c] < other.m_vi[n].f[c]) return true;
			if (m_iv[n].f[c] > other.m_iv[n].f[c]) return false;
			if (m_iv[n].f[c] < other.m_iv[n].f[c]) return true;
			if (m_ii[n].f[c] > other.m_ii[n].f[c]) return false;
			if (m_ii[n].f[c] < other.m_ii[n].f[c]) return true;
		}
	}
	return false;
}

void SSE_coeff::print( std::ostream& stream ) const
{
	stream << "SSE_coeff: (" << endl;
	for (int n=0; n<3; n++)
	{
		stream << "n=" << n << ":" << endl;
		stream << "vv=";
		for (int c=0; c<4; c++)
			stream << m_vv[n].f[c] << " ";
		stream << endl << "vi=";
		for (int c=0; c<4; c++)
			stream << m_vi[n].f[c] << " ";
		stream << endl << "iv=";
		for (int c=0; c<4; c++)
			stream << m_iv[n].f[c] << " ";
		stream << endl << "ii=";
		for (int c=0; c<4; c++)
			stream << m_ii[n].f[c] << " ";
		stream << endl;
	}
	stream << ")" << endl;
}
