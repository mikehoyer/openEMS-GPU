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

#include "engine_gpu_ext_upml.h"
#include "engine_gpu_ext_steadystate.h"
#include "FDTD/extensions/operator_ext_upml.h"
#include "FDTD/extensions/engine_extension.h"

#include <algorithm>
#include <cstring>
#include <sstream>

Engine_GPU_Ext_UPML::Engine_GPU_Ext_UPML(Operator_Ext_UPML* op_ext) : Engine_GPU_Extension(op_ext)
{
	m_Op_UPML = op_ext;
	m_Priority = ENG_EXT_PRIO_UPML;
}

Engine_GPU_Ext_UPML::~Engine_GPU_Ext_UPML()
{
}

bool Engine_GPU_Ext_UPML::Upload(std::string& err)
{
	err.clear();
	return true;
}

bool Engine_GPU_Ext_UPML::GetSlab(gpu_upml_slab& slab) const
{
	for (int a = 0; a < 3; ++a)
	{
		slab.start[a] = m_Op_UPML->m_StartPos[a];
		slab.num[a] = m_Op_UPML->m_numLines[a];
		if (slab.num[a] == 0)
			return false;
	}
	slab.vv = m_Op_UPML->vv.data();
	slab.vvfo = m_Op_UPML->vvfo.data();
	slab.vvfn = m_Op_UPML->vvfn.data();
	slab.ii = m_Op_UPML->ii.data();
	slab.iifo = m_Op_UPML->iifo.data();
	slab.iifn = m_Op_UPML->iifn.data();
	return true;
}

std::vector<gpu_upml_slab> Engine_GPU_Ext_UPML::Slabs(const std::vector<Engine_Extension*>& exts,
													  unsigned int x0, unsigned int x1, unsigned int x_offset)
{
	std::vector<gpu_upml_slab> slabs;
	for (size_t n = 0; n < exts.size(); ++n)
	{
		const Engine_GPU_Ext_UPML* u = dynamic_cast<const Engine_GPU_Ext_UPML*>(exts[n]);
		gpu_upml_slab s;
		if (u && u->GetSlab(s))
		{
			if (x1 > 0)
			{
				const unsigned int lo = std::max(s.start[0], x0);
				const unsigned int hi = std::min(s.start[0] + s.num[0], x1);
				if (lo >= hi)
					continue;
				s.start[0] = lo - x_offset;
				s.num[0] = hi - lo;
			}
			slabs.push_back(s);
		}
	}
	return slabs;
}

gpu_upml* Engine_GPU_Ext_UPML::Upload(const std::vector<Engine_Extension*>& exts, const gpu_core_grid& grid,
									  gpu_stream_t stream, std::string& err,
									  bool double_buffer_volt, bool double_buffer_curr,
									  unsigned int x0, unsigned int x1, unsigned int x_offset)
{
	err.clear();
	std::vector<gpu_upml_slab> slabs;
	std::vector<std::vector<float> > sliced_bufs;
	for (size_t n = 0; n < exts.size(); ++n)
	{
		const Engine_GPU_Ext_UPML* u = dynamic_cast<const Engine_GPU_Ext_UPML*>(exts[n]);
		gpu_upml_slab s;
		if (!u || !u->GetSlab(s))
			continue;
		if (x1 > 0)
		{
			const unsigned int orig_start = s.start[0];
			const unsigned int orig_num = s.num[0];
			const unsigned int lo = std::max(orig_start, x0);
			const unsigned int hi = std::min(orig_start + orig_num, x1);
			if (lo >= hi)
				continue;
			if (lo != orig_start || hi != orig_start + orig_num)
			{
				const unsigned int new_num = hi - lo;
				const size_t plane = (size_t)s.num[1] * s.num[2];
				const size_t old_comp = (size_t)orig_num * plane;
				const size_t new_comp = (size_t)new_num * plane;
				const size_t dx = (size_t)(lo - orig_start) * plane;
				const float* srcs[6] = {s.vv, s.vvfo, s.vvfn, s.ii, s.iifo, s.iifn};
				const size_t base = sliced_bufs.size();
				sliced_bufs.resize(base + 6);
				for (int a = 0; a < 6; ++a)
				{
					std::vector<float>& dst = sliced_bufs[base + a];
					dst.resize(3 * new_comp);
					for (int c = 0; c < 3; ++c)
						memcpy(&dst[(size_t)c * new_comp], srcs[a] + (size_t)c * old_comp + dx,
							   new_comp * sizeof(float));
				}
				// Pointers fixed up below after sliced_bufs stops growing.
			}
			s.start[0] = lo - x_offset;
			s.num[0] = hi - lo;
		}
		slabs.push_back(s);
	}
	if (x1 > 0 && !sliced_bufs.empty())
	{
		// Rebind sliced pointers now that sliced_bufs will not reallocate.
		size_t si = 0, bi = 0;
		for (size_t n = 0; n < exts.size(); ++n)
		{
			const Engine_GPU_Ext_UPML* u = dynamic_cast<const Engine_GPU_Ext_UPML*>(exts[n]);
			gpu_upml_slab orig;
			if (!u || !u->GetSlab(orig))
				continue;
			const unsigned int lo = std::max(orig.start[0], x0);
			const unsigned int hi = std::min(orig.start[0] + orig.num[0], x1);
			if (lo >= hi)
				continue;
			if (lo != orig.start[0] || hi != orig.start[0] + orig.num[0])
			{
				slabs[si].vv = sliced_bufs[bi + 0].data();
				slabs[si].vvfo = sliced_bufs[bi + 1].data();
				slabs[si].vvfn = sliced_bufs[bi + 2].data();
				slabs[si].ii = sliced_bufs[bi + 3].data();
				slabs[si].iifo = sliced_bufs[bi + 4].data();
				slabs[si].iifn = sliced_bufs[bi + 5].data();
				bi += 6;
			}
			++si;
		}
	}
	if (slabs.empty())
		return NULL;
	std::ostringstream why;
	if (slabs.size() > GPU_UPML_MAX_SLABS)
		why << slabs.size() << " UPML slabs, the GPU engine handles at most " << GPU_UPML_MAX_SLABS;
	const unsigned n[3] = {grid.nx, grid.ny, grid.nz};
	for (size_t s = 0; why.str().empty() && s < slabs.size(); ++s)
	{
		for (int a = 0; a < 3; ++a)
			if (slabs[s].start[a] >= n[a] || slabs[s].num[a] > n[a] - slabs[s].start[a])
			{
				why << "a UPML slab leaves the grid (axis " << a << ": lines " << slabs[s].start[a] << " + "
					<< slabs[s].num[a] << " of " << n[a] << ")";
				break;
			}
		for (size_t t = 0; why.str().empty() && t < s; ++t)
		{
			bool overlap = true;
			for (int a = 0; a < 3; ++a)
				overlap = overlap && slabs[s].start[a] < slabs[t].start[a] + slabs[t].num[a]
						  && slabs[t].start[a] < slabs[s].start[a] + slabs[s].num[a];
			if (overlap)
				why << "two UPML slabs overlap (the PMLs on both sides of an axis fill all of its lines but one; "
					   "use fewer PML cells or a larger box)";
		}
	}
	if (!why.str().empty())
	{
		err = why.str();
		return NULL;
	}
	gpu_upml* u = gpu_upml_create_ex(grid, (unsigned)slabs.size(), slabs.data(), double_buffer_volt,
									 double_buffer_curr, stream);
	if (!u)
		err = std::string("uploading the UPML failed: ") + gpu_status_message();
	return u;
}

bool Engine_GPU_Ext_UPML::CheckOrder(const std::vector<Engine_Extension*>& sorted, std::string& err)
{
	// Engine::DoPre*Updates runs the list backwards and DoPost*Updates
	// forwards, so the UPML pre hooks run last and its post hooks first --
	// right around the core update, where the fused kernel puts them -- only
	// if no other extension precedes a UPML one.
	size_t first_other = sorted.size();
	for (size_t n = 0; n < sorted.size(); ++n)
	{
		// SteadyState only reads voltages in Apply2Voltages (after UPML's
		// DoPostVoltageUpdates) and has no pre/post hooks, so its default
		// ENG_EXT_PRIO_STEADYSTATE (+2e6) above UPML (+1e6) is safe.
		if (dynamic_cast<const Engine_GPU_Ext_SteadyState*>(sorted[n]) != NULL
			&& sorted[n]->GetPriority() == ENG_EXT_PRIO_STEADYSTATE)
			continue;
		bool upml = dynamic_cast<const Engine_GPU_Ext_UPML*>(sorted[n]) != NULL;
		if (!upml && first_other == sorted.size())
			first_other = n;
		if (upml && first_other < n)
		{
			std::ostringstream s;
			s << "the UPML runs inside the core update and must be the highest-priority extension, but "
			  << sorted[first_other]->GetExtensionName() << " (priority " << sorted[first_other]->GetPriority()
			  << ") comes before it (priority " << sorted[n]->GetPriority() << ")";
			err = s.str();
			return false;
		}
	}
	return true;
}
