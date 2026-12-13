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

#include "engine_gpu_ext_debye.h"
#include "tools/global.h"

#include <iostream>
#include <vector>

Engine_GPU_Ext_Debye::Engine_GPU_Ext_Debye(Operator_Ext_DebyeMaterial* op_ext)
	: Engine_GPU_Extension(op_ext)
{
	m_Op_Deb = op_ext;
	m_debye = NULL;
}

Engine_GPU_Ext_Debye::~Engine_GPU_Ext_Debye()
{
	FreeDevice();
}

void Engine_GPU_Ext_Debye::FreeDevice()
{
	gpu_debye_destroy(m_debye);
	m_debye = NULL;
}

size_t Engine_GPU_Ext_Debye::GetDeviceBytes() const
{
	return gpu_debye_device_bytes(m_debye);
}

size_t Engine_GPU_Ext_Debye::GetDeviceBytesNeeded() const
{
	const size_t cells = m_Op_Deb->m_LM_Count.empty() ? 0 : (size_t)m_Op_Deb->m_LM_Count.at(0);
	const size_t edges = 3 * cells;
	const unsigned poles = m_Op_Deb->m_PoleCount > 0 ? (unsigned)m_Op_Deb->m_PoleCount : 0u;
	if (edges > 0xFFFFFFFFu)
		return (size_t)-1;
	return gpu_debye_bytes_needed((unsigned)edges, poles);
}

bool Engine_GPU_Ext_Debye::CollectVoltEdges(std::vector<VoltEdge>& out) const
{
	if (m_Op_Deb->m_LM_Count.empty())
		return true;
	const unsigned int count = m_Op_Deb->m_LM_Count.at(0);
	if (count == 0)
		return true;
	unsigned int** pos = m_Op_Deb->m_LM_pos[0];
	out.reserve(out.size() + 3 * (size_t)count);
	for (unsigned int i = 0; i < count; ++i)
		for (unsigned int n = 0; n < 3; ++n)
		{
			VoltEdge e = {n, pos[0][i], pos[1][i], pos[2][i]};
			out.push_back(e);
		}
	return true;
}

bool Engine_GPU_Ext_Debye::Upload(std::string& err)
{
	FreeDevice();
	const gpu_core_grid& g = m_Eng_GPU->GetGrid();
	const unsigned cells = m_Op_Deb->m_LM_Count.empty() ? 0u : m_Op_Deb->m_LM_Count.at(0);
	const unsigned poles = m_Op_Deb->m_PoleCount > 0 ? (unsigned)m_Op_Deb->m_PoleCount : 0u;
	if (cells == 0 || poles == 0)
	{
		m_debye = gpu_debye_create(0, 0, NULL, NULL, NULL, NULL, m_Eng_GPU->GetStream());
		return m_debye != NULL;
	}
	unsigned int** pos = m_Op_Deb->m_LM_pos[0];
	std::vector<unsigned> owned_cells;
	owned_cells.reserve(cells);
	for (unsigned i = 0; i < cells; ++i)
		if (m_Eng_GPU->OwnsGlobalX(pos[0][i]))
			owned_cells.push_back(i);
	const unsigned fcells = (unsigned)owned_cells.size();
	if (fcells == 0)
	{
		m_debye = gpu_debye_create(0, 0, NULL, NULL, NULL, NULL, m_Eng_GPU->GetStream());
		return m_debye != NULL;
	}
	const size_t total = 3 * (size_t)fcells;
	if (total > 0xFFFFFFFFu)
	{
		err = "too many Debye cells for the GPU engine";
		return false;
	}
	const unsigned count = (unsigned)total;
	std::vector<unsigned long long> target(count);
	std::vector<float> solve(count);
	std::vector<float> relax((size_t)poles * count);
	std::vector<float> drive((size_t)poles * count);
	for (unsigned n = 0; n < 3; ++n)
	{
		for (unsigned idx = 0; idx < fcells; ++idx)
		{
			const unsigned i = owned_cells[idx];
			const unsigned lx = m_Eng_GPU->GlobalToLocalX(pos[0][i]);
			const unsigned y = pos[1][i], z = pos[2][i];
			if (lx >= g.nx || y >= g.ny || z >= g.nz)
			{
				err = "Debye cell " + std::to_string(i) + " lies outside the grid";
				return false;
			}
			const unsigned e = n * fcells + idx;
			target[e] = gpu_core_index(g, n, lx, y, z);
			solve[e] = m_Op_Deb->v_solve_ADE[n][i];
			for (unsigned o = 0; o < poles; ++o)
			{
				relax[(size_t)o * count + e] = m_Op_Deb->v_relax_ADE[o][n][i];
				drive[(size_t)o * count + e] = m_Op_Deb->v_drive_ADE[o][n][i];
			}
		}
	}
	m_debye = gpu_debye_create(count, poles, target.data(), solve.data(), relax.data(), drive.data(),
							   m_Eng_GPU->GetStream());
	if (!m_debye)
	{
		err = std::string("uploading the Debye material failed: ") + gpu_status_message();
		return false;
	}
	if (g_settings.GetVerboseLevel() > 0)
		std::cout << "GPU engine: " << m_Op_Deb->GetExtensionName() << ": " << poles << " pole"
				  << (poles == 1 ? "" : "s") << ", " << cells << " cells (" << count << " edges)" << std::endl;
	return true;
}

void Engine_GPU_Ext_Debye::DoPreVoltageUpdates()
{
	if (gpu_debye_count(m_debye) == 0 || m_Eng_GPU->Failed())
		return;
	if (!gpu_debye_pre(m_debye, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(m_Op_Deb->GetExtensionName() + " (pre voltage update): " + gpu_status_message());
}

void Engine_GPU_Ext_Debye::DoPostVoltageUpdates()
{
	if (gpu_debye_count(m_debye) == 0 || m_Eng_GPU->Failed())
		return;
	if (!gpu_debye_post(m_debye, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(m_Op_Deb->GetExtensionName() + " (post voltage update): " + gpu_status_message());
}

void Engine_GPU_Ext_Debye::Apply2Voltages()
{
	if (gpu_debye_count(m_debye) == 0 || m_Eng_GPU->Failed())
		return;
	if (!gpu_debye_apply(m_debye, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(m_Op_Deb->GetExtensionName() + " (voltage apply): " + gpu_status_message());
}
