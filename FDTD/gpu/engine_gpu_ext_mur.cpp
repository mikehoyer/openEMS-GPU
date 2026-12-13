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

#include "engine_gpu_ext_mur.h"
#include "FDTD/extensions/operator_ext_excitation.h"
#include "FDTD/excitation.h"
#include "tools/global.h"

#include <iostream>
#include <vector>

Engine_GPU_Ext_Mur::Engine_GPU_Ext_Mur(Operator_Ext_Mur_ABC* op_ext, bool quiet) : Engine_GPU_Extension(op_ext)
{
	// Engine_Ext_Mur_ABC keeps the default priority (Engine_Extension).
	m_Op_mur = op_ext;
	m_mur = NULL;

	// Engine_Ext_Mur_ABC::Engine_Ext_Mur_ABC, unchanged: find an excitation
	// on this face and hold the face off until it is done.
	const int ny = m_Op_mur->m_ny, nyP = m_Op_mur->m_nyP, nyPP = m_Op_mur->m_nyPP;
	const unsigned int lineNr = m_Op_mur->m_LineNr;
	int maxDelay=-1;
	Operator_Ext_Excitation* Exc_ext = m_Op_mur->m_Op->GetExcitationExtension();
	if (Exc_ext) //an unused excitation extension is dropped by the operator
	{
		for (unsigned int n=0; n<Exc_ext->GetVoltCount(); ++n)
		{
			if ( ((Exc_ext->Volt_dir[n]==nyP) || (Exc_ext->Volt_dir[n]==nyPP)) && (Exc_ext->Volt_index[ny][n]==lineNr) )
			{
				if ((int)Exc_ext->Volt_delay[n]>maxDelay)
					maxDelay = (int)Exc_ext->Volt_delay[n];
			}
		}
	}
	m_start_TS = 0;
	if (maxDelay>=0)
	{
		m_start_TS = maxDelay + m_Op_mur->m_Op->GetExcitationSignal()->GetLength() + 10;
		// the CPU's warning text after the class name (tests match it)
		if (!quiet)
			std::cerr << "Engine_GPU_Ext_Mur: Warning: Excitation inside the Mur-ABC #" << ny << "-" << (int)(lineNr>0)
					  << " found!!!!  Mur-ABC will be switched on after excitation is done at " << m_start_TS
					  << " timesteps!!! " << std::endl;
	}
}

Engine_GPU_Ext_Mur::~Engine_GPU_Ext_Mur()
{
	FreeDevice();
}

void Engine_GPU_Ext_Mur::FreeDevice()
{
	gpu_mur_destroy(m_mur);
	m_mur = NULL;
}

size_t Engine_GPU_Ext_Mur::GetDeviceBytes() const
{
	return gpu_mur_device_bytes(m_mur);
}

size_t Engine_GPU_Ext_Mur::GetDeviceBytesNeeded() const
{
	return gpu_mur_bytes_needed(m_Op_mur->m_numLines[0], m_Op_mur->m_numLines[1]);
}

bool Engine_GPU_Ext_Mur::CollectVoltEdges(std::vector<VoltEdge>& out) const
{
	const unsigned int ny = (unsigned int)m_Op_mur->m_ny;
	const unsigned int nyP = (unsigned int)m_Op_mur->m_nyP;
	const unsigned int nyPP = (unsigned int)m_Op_mur->m_nyPP;
	const unsigned int line = m_Op_mur->m_LineNr;
	const unsigned int n0 = m_Op_mur->m_numLines[0];
	const unsigned int n1 = m_Op_mur->m_numLines[1];
	out.reserve(out.size() + (size_t)2 * n0 * n1);
	unsigned int pos[3] = {0, 0, 0};
	pos[ny] = line;
	for (unsigned int a = 0; a < n0; ++a)
	{
		pos[nyP] = a;
		for (unsigned int b = 0; b < n1; ++b)
		{
			pos[nyPP] = b;
			VoltEdge eP = {nyP, pos[0], pos[1], pos[2]};
			VoltEdge ePP = {nyPP, pos[0], pos[1], pos[2]};
			out.push_back(eP);
			out.push_back(ePP);
		}
	}
	return true;
}

bool Engine_GPU_Ext_Mur::CollectVoltReadEdges(std::vector<VoltEdge>& out) const
{
	// DoPreVoltageUpdates / DoPostVoltageUpdates read the neighbour line
	// m_LineNr_Shift; include every cell on that plane so 2-step light-cone
	// replay always computes V^1 there (including grid boundary corners).
	const unsigned int ny = (unsigned int)m_Op_mur->m_ny;
	const unsigned int nyP = (unsigned int)m_Op_mur->m_nyP;
	const unsigned int nyPP = (unsigned int)m_Op_mur->m_nyPP;
	const unsigned int shift = (unsigned int)m_Op_mur->m_LineNr_Shift;
	const unsigned int n0 = m_Op_mur->m_numLines[0];
	const unsigned int n1 = m_Op_mur->m_numLines[1];
	out.reserve(out.size() + (size_t)n0 * n1);
	unsigned int pos[3] = {0, 0, 0};
	pos[ny] = shift;
	for (unsigned int a = 0; a < n0; ++a)
	{
		pos[nyP] = a;
		for (unsigned int b = 0; b < n1; ++b)
		{
			pos[nyPP] = b;
			VoltEdge e = {nyP, pos[0], pos[1], pos[2]};
			out.push_back(e);
		}
	}
	return true;
}

bool Engine_GPU_Ext_Mur::Upload(std::string& err)
{
	FreeDevice();
	const unsigned int ny = (unsigned)m_Op_mur->m_ny;
	const unsigned int n0 = m_Op_mur->m_numLines[0], n1 = m_Op_mur->m_numLines[1];
	gpu_mur_face f;
	f.ny = ny;
	unsigned int i0 = 0, i1 = n0, j0 = 0, j1 = n1;
	if (ny == 0)
	{
		if (!m_Eng_GPU->OwnsGlobalX(m_Op_mur->m_LineNr))
			return true;
		f.line = m_Eng_GPU->GlobalToLocalX(m_Op_mur->m_LineNr);
		f.shift = m_Eng_GPU->GlobalToLocalX((unsigned)m_Op_mur->m_LineNr_Shift);
		f.start[0] = 0;
		f.start[1] = 0;
	}
	else if (ny == 1)
	{
		// nyP = 2 (z), nyPP = 0 (x): clip j along x to owned slab [x0, x1)
		f.line = m_Op_mur->m_LineNr;
		f.shift = (unsigned)m_Op_mur->m_LineNr_Shift;
		j0 = m_Eng_GPU->GetSlabX0();
		j1 = m_Eng_GPU->GetSlabX1() < n1 ? m_Eng_GPU->GetSlabX1() : n1;
		if (j0 >= j1)
			return true;
		f.start[0] = 0;
		f.start[1] = m_Eng_GPU->GlobalToLocalX(j0);
	}
	else
	{
		// ny == 2: nyP = 0 (x), nyPP = 1 (y): clip i along x to owned slab [x0, x1)
		f.line = m_Op_mur->m_LineNr;
		f.shift = (unsigned)m_Op_mur->m_LineNr_Shift;
		i0 = m_Eng_GPU->GetSlabX0();
		i1 = m_Eng_GPU->GetSlabX1() < n0 ? m_Eng_GPU->GetSlabX1() : n0;
		if (i0 >= i1)
			return true;
		f.start[0] = m_Eng_GPU->GlobalToLocalX(i0);
		f.start[1] = 0;
	}
	const unsigned int fn0 = i1 - i0, fn1 = j1 - j0;
	std::vector<float> cP((size_t)fn0 * fn1), cPP((size_t)fn0 * fn1);
	for (unsigned int i = 0; i < fn0; ++i)
		for (unsigned int j = 0; j < fn1; ++j)
		{
			cP[(size_t)i * fn1 + j] = m_Op_mur->m_Mur_Coeff_nyP(i0 + i, j0 + j);
			cPP[(size_t)i * fn1 + j] = m_Op_mur->m_Mur_Coeff_nyPP(i0 + i, j0 + j);
		}
	f.num[0] = fn0;
	f.num[1] = fn1;
	f.coeff_nyP = cP.data();
	f.coeff_nyPP = cPP.data();
	m_mur = gpu_mur_create(m_Eng_GPU->GetGrid(), f, m_Eng_GPU->GetStream());
	if (!m_mur)
	{
		err = std::string("uploading the Mur ABC face failed: ") + gpu_status_message();
		return false;
	}
	if (g_settings.GetVerboseLevel() > 0)
	{
		const char* xyz = "xyz";
		std::cout << "GPU engine: Mur ABC: " << xyz[f.ny] << (f.line > 0 ? "max" : "min") << " face (line " << f.line
				  << "), " << fn0 << " x " << fn1 << " values";
		if (m_start_TS > 0)
			std::cout << ", switched on at timestep " << m_start_TS;
		std::cout << std::endl;
	}
	return true;
}

bool Engine_GPU_Ext_Mur::IsActive() const
{
	return m_Eng->GetNumberOfTimesteps() >= m_start_TS;
}

void Engine_GPU_Ext_Mur::DoPreVoltageUpdates()
{
	if (!m_mur || !IsActive() || m_Eng_GPU->Failed())
		return;
	if (!gpu_mur_pre(m_mur, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("Mur ABC (pre voltage update): ") + gpu_status_message());
}

void Engine_GPU_Ext_Mur::DoPostVoltageUpdates()
{
	if (!m_mur || !IsActive() || m_Eng_GPU->Failed())
		return;
	if (!gpu_mur_post(m_mur, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("Mur ABC (post voltage update): ") + gpu_status_message());
}

void Engine_GPU_Ext_Mur::Apply2Voltages()
{
	if (!m_mur || !IsActive() || m_Eng_GPU->Failed())
		return;
	if (!gpu_mur_apply(m_mur, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("Mur ABC (voltage apply): ") + gpu_status_message());
}
