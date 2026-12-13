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

#include "engine_gpu_ext_lumpedrlc.h"
#include "tools/global.h"

#include <iostream>
#include <vector>

Engine_GPU_Ext_LumpedRLC::Engine_GPU_Ext_LumpedRLC(Operator_Ext_LumpedRLC* op_ext) : Engine_GPU_Extension(op_ext)
{
	// Engine_Ext_LumpedRLC keeps the default priority (Engine_Extension).
	m_Op_RLC = op_ext;
	m_rlc = NULL;
	m_vrot = m_jrot = 0;
}

Engine_GPU_Ext_LumpedRLC::~Engine_GPU_Ext_LumpedRLC()
{
	FreeDevice();
}

void Engine_GPU_Ext_LumpedRLC::FreeDevice()
{
	gpu_rlc_destroy(m_rlc);
	m_rlc = NULL;
}

size_t Engine_GPU_Ext_LumpedRLC::GetDeviceBytes() const
{
	return gpu_rlc_device_bytes(m_rlc);
}

size_t Engine_GPU_Ext_LumpedRLC::GetDeviceBytesNeeded() const
{
	// at most one target per entry
	return gpu_rlc_bytes_needed(m_Op_RLC->RLC_count, m_Op_RLC->RLC_count);
}

bool Engine_GPU_Ext_LumpedRLC::CollectVoltEdges(std::vector<VoltEdge>& out) const
{
	const unsigned int count = m_Op_RLC->RLC_count;
	out.reserve(out.size() + count);
	for (unsigned int n = 0; n < count; ++n)
	{
		int dir = m_Op_RLC->v_RLC_dir[n];
		if (dir < 0 || dir > 2)
			return false;
		VoltEdge e = {(unsigned int)dir, m_Op_RLC->v_RLC_pos[0][n], m_Op_RLC->v_RLC_pos[1][n],
					  m_Op_RLC->v_RLC_pos[2][n]};
		out.push_back(e);
	}
	return true;
}

bool Engine_GPU_Ext_LumpedRLC::Upload(std::string& err)
{
	FreeDevice();
	m_vrot = m_jrot = 0;
	const unsigned count = m_Op_RLC->RLC_count;
	const gpu_core_grid& g = m_Eng_GPU->GetGrid();
	std::vector<unsigned long long> target;
	std::vector<float> coeff_buf[GPU_RLC_NCOEFF];
	target.reserve(count);
	for (int c = 0; c < GPU_RLC_NCOEFF; ++c)
		coeff_buf[c].reserve(count);
	const float* src_coeff[GPU_RLC_NCOEFF];
	src_coeff[GPU_RLC_ILV] = m_Op_RLC->v_RLC_ilv;
	src_coeff[GPU_RLC_I2V] = m_Op_RLC->v_RLC_i2v;
	src_coeff[GPU_RLC_VV2] = m_Op_RLC->v_RLC_vv2;
	src_coeff[GPU_RLC_VJ1] = m_Op_RLC->v_RLC_vj1;
	src_coeff[GPU_RLC_VJ2] = m_Op_RLC->v_RLC_vj2;
	src_coeff[GPU_RLC_VVD] = m_Op_RLC->v_RLC_vvd;
	src_coeff[GPU_RLC_IB0] = m_Op_RLC->v_RLC_ib0;
	src_coeff[GPU_RLC_B1] = m_Op_RLC->v_RLC_b1;
	src_coeff[GPU_RLC_B2] = m_Op_RLC->v_RLC_b2;
	for (unsigned n = 0; n < count; ++n)
	{
		int dir = m_Op_RLC->v_RLC_dir[n];
		unsigned x = m_Op_RLC->v_RLC_pos[0][n], y = m_Op_RLC->v_RLC_pos[1][n], z = m_Op_RLC->v_RLC_pos[2][n];
		if (!m_Eng_GPU->OwnsGlobalX(x))
			continue;
		unsigned lx = m_Eng_GPU->GlobalToLocalX(x);
		if (dir < 0 || dir > 2 || lx >= g.nx || y >= g.ny || z >= g.nz)
		{
			err = "entry " + std::to_string(n) + " lies outside the grid";
			return false;
		}
		target.push_back(gpu_core_index(g, dir, lx, y, z));
		for (int c = 0; c < GPU_RLC_NCOEFF; ++c)
			coeff_buf[c].push_back(src_coeff[c][n]);
	}
	const unsigned fcount = (unsigned)target.size();
	const float* coeff[GPU_RLC_NCOEFF];
	for (int c = 0; c < GPU_RLC_NCOEFF; ++c)
		coeff[c] = fcount ? coeff_buf[c].data() : NULL;
	m_rlc = gpu_rlc_create(fcount, fcount ? target.data() : NULL, coeff, m_Eng_GPU->GetStream());
	if (!m_rlc)
	{
		err = std::string("uploading the lumped RLC entries failed: ") + gpu_status_message();
		return false;
	}
	if (g_settings.GetVerboseLevel() > 0)
	{
		std::cout << "GPU engine: lumped RLC: " << gpu_rlc_count(m_rlc) << " entries on " << gpu_rlc_targets(m_rlc)
				  << " edges";
		if (gpu_rlc_max_run(m_rlc) > 1)
			std::cout << " (shared edges: the last entry writes, as on the CPU)";
		std::cout << std::endl;
	}
	return true;
}

void Engine_GPU_Ext_LumpedRLC::DoPreVoltageUpdates()
{
	// Engine_Ext_LumpedRLC rotates its Vd pointers, then updates Il.
	m_vrot = (m_vrot + 1) % 3;
	if (gpu_rlc_count(m_rlc) == 0 || m_Eng_GPU->Failed())
		return;
	if (!gpu_rlc_pre(m_rlc, m_vrot, m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("lumped RLC (pre voltage update): ") + gpu_status_message());
}

void Engine_GPU_Ext_LumpedRLC::Apply2Voltages()
{
	// Engine_Ext_LumpedRLC rotates its J pointers, then updates Vd, J and V.
	m_jrot = (m_jrot + 1) % 3;
	if (gpu_rlc_count(m_rlc) == 0 || m_Eng_GPU->Failed())
		return;
	if (!gpu_rlc_apply(m_rlc, m_Eng_GPU->GetDeviceVolt(), m_vrot, m_jrot, m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("lumped RLC (voltage apply): ") + gpu_status_message());
}
