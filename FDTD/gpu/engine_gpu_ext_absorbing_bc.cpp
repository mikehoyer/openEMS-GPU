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

#include "engine_gpu_ext_absorbing_bc.h"
#include "tools/global.h"

#include <iostream>
#include <vector>

bool Engine_GPU_Ext_AbsorbingBC::IsSupportedType(const Operator_Ext_Absorbing_BC* op_ext)
{
	if (!op_ext)
		return false;
	return op_ext->m_ABCtype == Operator_Ext_Absorbing_BC::MUR_1ST
		   || op_ext->m_ABCtype == Operator_Ext_Absorbing_BC::MUR_1ST_SA;
}

Engine_GPU_Ext_AbsorbingBC::Engine_GPU_Ext_AbsorbingBC(Operator_Ext_Absorbing_BC* op_ext)
	: Engine_GPU_Extension(op_ext)
{
	m_Op_ABC = op_ext;
	m_abc = NULL;
	m_super_abs = (op_ext->m_ABCtype == Operator_Ext_Absorbing_BC::MUR_1ST_SA);
}

Engine_GPU_Ext_AbsorbingBC::~Engine_GPU_Ext_AbsorbingBC()
{
	FreeDevice();
}

void Engine_GPU_Ext_AbsorbingBC::FreeDevice()
{
	gpu_abc_destroy(m_abc);
	m_abc = NULL;
}

size_t Engine_GPU_Ext_AbsorbingBC::GetDeviceBytes() const
{
	return gpu_abc_device_bytes(m_abc);
}

size_t Engine_GPU_Ext_AbsorbingBC::GetDeviceBytesNeeded() const
{
	return gpu_abc_bytes_needed(m_Op_ABC->m_numLines[0], m_Op_ABC->m_numLines[1], m_super_abs);
}

bool Engine_GPU_Ext_AbsorbingBC::CollectVoltEdges(std::vector<VoltEdge>& out) const
{
	const unsigned int ny = (unsigned int)m_Op_ABC->m_ny;
	const unsigned int nyP = (unsigned int)m_Op_ABC->m_nyP;
	const unsigned int nyPP = (unsigned int)m_Op_ABC->m_nyPP;
	const unsigned int n0 = m_Op_ABC->m_numLines[0];
	const unsigned int n1 = m_Op_ABC->m_numLines[1];
	out.reserve(out.size() + (size_t)2 * n0 * n1);
	unsigned int pos[3] = {0, 0, 0};
	pos[ny] = m_Op_ABC->m_sheetX0[ny];
	for (unsigned int i = 0; i < n0; ++i)
	{
		pos[nyP] = m_Op_ABC->m_sheetX0[nyP] + i;
		for (unsigned int j = 0; j < n1; ++j)
		{
			pos[nyPP] = m_Op_ABC->m_sheetX0[nyPP] + j;
			VoltEdge eP = {nyP, pos[0], pos[1], pos[2]};
			VoltEdge ePP = {nyPP, pos[0], pos[1], pos[2]};
			out.push_back(eP);
			out.push_back(ePP);
		}
	}
	return true;
}

bool Engine_GPU_Ext_AbsorbingBC::CollectVoltReadEdges(std::vector<VoltEdge>& out) const
{
	const unsigned int ny = (unsigned int)m_Op_ABC->m_ny;
	const unsigned int nyP = (unsigned int)m_Op_ABC->m_nyP;
	const unsigned int nyPP = (unsigned int)m_Op_ABC->m_nyPP;
	const unsigned int n0 = m_Op_ABC->m_numLines[0];
	const unsigned int n1 = m_Op_ABC->m_numLines[1];
	const unsigned int shift = m_Op_ABC->m_sheetX0[ny] + (m_Op_ABC->m_normalSignPositive ? 1u : (unsigned int)-1);
	out.reserve(out.size() + (size_t)n0 * n1);
	unsigned int pos[3] = {0, 0, 0};
	pos[ny] = shift;
	for (unsigned int i = 0; i < n0; ++i)
	{
		pos[nyP] = m_Op_ABC->m_sheetX0[nyP] + i;
		for (unsigned int j = 0; j < n1; ++j)
		{
			pos[nyPP] = m_Op_ABC->m_sheetX0[nyPP] + j;
			VoltEdge e = {nyP, pos[0], pos[1], pos[2]};
			out.push_back(e);
		}
	}
	return true;
}

bool Engine_GPU_Ext_AbsorbingBC::CollectCurrEdges(std::vector<VoltEdge>& out) const
{
	if (!m_super_abs || m_Op_ABC->m_numLines[0] <= 1 || m_Op_ABC->m_numLines[1] <= 1)
		return true;
	const unsigned int ny = (unsigned int)m_Op_ABC->m_ny;
	const unsigned int nyP = (unsigned int)m_Op_ABC->m_nyP;
	const unsigned int nyPP = (unsigned int)m_Op_ABC->m_nyPP;
	const unsigned int n0 = m_Op_ABC->m_numLines[0] - 1;
	const unsigned int n1 = m_Op_ABC->m_numLines[1] - 1;
	const unsigned int lineI = m_Op_ABC->m_sheetX0[ny] + (m_Op_ABC->m_normalSignPositive ? 0u : (unsigned int)-1);
	out.reserve(out.size() + (size_t)2 * n0 * n1);
	unsigned int pos[3] = {0, 0, 0};
	pos[ny] = lineI;
	for (unsigned int i = 0; i < n0; ++i)
	{
		pos[nyP] = m_Op_ABC->m_sheetX0[nyP] + i;
		for (unsigned int j = 0; j < n1; ++j)
		{
			pos[nyPP] = m_Op_ABC->m_sheetX0[nyPP] + j;
			VoltEdge eP = {nyP, pos[0], pos[1], pos[2]};
			VoltEdge ePP = {nyPP, pos[0], pos[1], pos[2]};
			out.push_back(eP);
			out.push_back(ePP);
		}
	}
	return true;
}

bool Engine_GPU_Ext_AbsorbingBC::CollectCurrReadEdges(std::vector<VoltEdge>& out) const
{
	if (!m_super_abs || m_Op_ABC->m_numLines[0] <= 1 || m_Op_ABC->m_numLines[1] <= 1)
		return true;
	const unsigned int ny = (unsigned int)m_Op_ABC->m_ny;
	const unsigned int nyP = (unsigned int)m_Op_ABC->m_nyP;
	const unsigned int nyPP = (unsigned int)m_Op_ABC->m_nyPP;
	const unsigned int n0 = m_Op_ABC->m_numLines[0] - 1;
	const unsigned int n1 = m_Op_ABC->m_numLines[1] - 1;
	const unsigned int shiftI = m_Op_ABC->m_sheetX0[ny] + (m_Op_ABC->m_normalSignPositive ? 1u : (unsigned int)-2);
	out.reserve(out.size() + (size_t)n0 * n1);
	unsigned int pos[3] = {0, 0, 0};
	pos[ny] = shiftI;
	for (unsigned int i = 0; i < n0; ++i)
	{
		pos[nyP] = m_Op_ABC->m_sheetX0[nyP] + i;
		for (unsigned int j = 0; j < n1; ++j)
		{
			pos[nyPP] = m_Op_ABC->m_sheetX0[nyPP] + j;
			VoltEdge e = {nyP, pos[0], pos[1], pos[2]};
			out.push_back(e);
		}
	}
	return true;
}

bool Engine_GPU_Ext_AbsorbingBC::Upload(std::string& err)
{
	FreeDevice();
	const unsigned int n0 = m_Op_ABC->m_numLines[0], n1 = m_Op_ABC->m_numLines[1];
	const size_t n = (size_t)n0 * n1;
	std::vector<float> k1P(n), k1PP(n), k2P, k2PP;
	if (m_super_abs)
	{
		k2P.resize(n);
		k2PP.resize(n);
	}
	for (unsigned int i = 0; i < n0; ++i)
		for (unsigned int j = 0; j < n1; ++j)
		{
			const size_t t = (size_t)i * n1 + j;
			k1P[t] = m_Op_ABC->m_K1_nyP(i, j);
			k1PP[t] = m_Op_ABC->m_K1_nyPP(i, j);
			if (m_super_abs)
			{
				k2P[t] = m_Op_ABC->m_K2_nyP(i, j);
				k2PP[t] = m_Op_ABC->m_K2_nyPP(i, j);
			}
		}
	gpu_abc_sheet s;
	s.ny = (unsigned)m_Op_ABC->m_ny;
	for (int a = 0; a < 3; ++a)
		s.start[a] = m_Op_ABC->m_sheetX0[a];
	s.num[0] = n0;
	s.num[1] = n1;
	s.normal_positive = m_Op_ABC->m_normalSignPositive;
	s.super_abs = m_super_abs;
	s.k1_nyP = k1P.data();
	s.k1_nyPP = k1PP.data();
	s.k2_nyP = m_super_abs ? k2P.data() : NULL;
	s.k2_nyPP = m_super_abs ? k2PP.data() : NULL;
	m_abc = gpu_abc_create(m_Eng_GPU->GetGrid(), s, m_Eng_GPU->GetStream());
	if (!m_abc)
	{
		err = std::string("uploading the local absorbing BC sheet failed: ") + gpu_status_message();
		return false;
	}
	if (g_settings.GetVerboseLevel() > 0)
	{
		const char* xyz = "xyz";
		std::cout << "GPU engine: AbsorbingBC (" << (m_super_abs ? "MUR_1ST_SA" : "MUR_1ST") << "): normal "
				  << (s.normal_positive ? "+" : "-") << xyz[s.ny] << " at line " << s.start[s.ny] << ", "
				  << n0 << " x " << n1 << " values" << std::endl;
	}
	return true;
}

void Engine_GPU_Ext_AbsorbingBC::DoPreVoltageUpdates()
{
	if (m_Eng_GPU->Failed())
		return;
	if (!gpu_abc_volt_pre(m_abc, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("AbsorbingBC (pre voltage update): ") + gpu_status_message());
}

void Engine_GPU_Ext_AbsorbingBC::DoPostVoltageUpdates()
{
	if (m_Eng_GPU->Failed())
		return;
	if (!gpu_abc_volt_post(m_abc, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("AbsorbingBC (post voltage update): ") + gpu_status_message());
}

void Engine_GPU_Ext_AbsorbingBC::Apply2Voltages()
{
	if (m_Eng_GPU->Failed())
		return;
	if (!gpu_abc_volt_apply(m_abc, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("AbsorbingBC (voltage apply): ") + gpu_status_message());
}

void Engine_GPU_Ext_AbsorbingBC::DoPreCurrentUpdates()
{
	if (!m_super_abs || m_Eng_GPU->Failed())
		return;
	if (!gpu_abc_curr_pre(m_abc, m_Eng_GPU->GetDeviceCurr(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("AbsorbingBC (pre current update): ") + gpu_status_message());
}

void Engine_GPU_Ext_AbsorbingBC::DoPostCurrentUpdates()
{
	if (!m_super_abs || m_Eng_GPU->Failed())
		return;
	if (!gpu_abc_curr_post(m_abc, m_Eng_GPU->GetDeviceCurr(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("AbsorbingBC (post current update): ") + gpu_status_message());
}

void Engine_GPU_Ext_AbsorbingBC::Apply2Current()
{
	if (!m_super_abs || m_Eng_GPU->Failed())
		return;
	if (!gpu_abc_curr_apply(m_abc, m_Eng_GPU->GetDeviceCurr(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("AbsorbingBC (current apply): ") + gpu_status_message());
}
