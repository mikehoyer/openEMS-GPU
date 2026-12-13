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

#include "engine_gpu_ext_tfsf.h"
#include "FDTD/extensions/engine_extension.h"
#include "FDTD/excitation.h"
#include "tools/global.h"

#include <iostream>
#include <vector>

Engine_GPU_Ext_TFSF::Engine_GPU_Ext_TFSF(Operator_Ext_TFSF* op_ext) : Engine_GPU_Extension(op_ext)
{
	m_Op_TFSF = op_ext;
	m_Priority = ENG_EXT_PRIO_TFSF;
	m_volt = NULL;
	m_curr = NULL;
}

Engine_GPU_Ext_TFSF::~Engine_GPU_Ext_TFSF()
{
	FreeDevice();
}

void Engine_GPU_Ext_TFSF::FreeDevice()
{
	gpu_tfsf_destroy(m_volt);
	gpu_tfsf_destroy(m_curr);
	m_volt = m_curr = NULL;
}

size_t Engine_GPU_Ext_TFSF::EntryCount() const
{
	size_t total = 0;
	for (int n = 0; n < 3; ++n)
	{
		const int nP = (n + 1) % 3;
		const int nPP = (n + 2) % 3;
		const size_t plane = (size_t)m_Op_TFSF->m_numLines[nP] * m_Op_TFSF->m_numLines[nPP];
		if (m_Op_TFSF->m_ActiveDir[n][0])
			total += 2 * plane;
		if (m_Op_TFSF->m_ActiveDir[n][1])
			total += 2 * plane;
	}
	return total;
}

size_t Engine_GPU_Ext_TFSF::GetDeviceBytes() const
{
	return gpu_tfsf_device_bytes(m_volt) + gpu_tfsf_device_bytes(m_curr);
}

size_t Engine_GPU_Ext_TFSF::GetDeviceBytesNeeded() const
{
	const size_t c = EntryCount();
	if (c == 0)
		return 0;
	const Excitation* exc = m_Op_TFSF->m_Exc;
	const unsigned len = exc ? exc->GetLength() : 0;
	// Upper bound: at most one distinct target per entry, for both volt and curr.
	return 2 * gpu_tfsf_bytes_needed((unsigned)c, (unsigned)c, len);
}

bool Engine_GPU_Ext_TFSF::CollectVoltEdges(std::vector<VoltEdge>& out) const
{
	out.reserve(out.size() + EntryCount());
	for (int n = 0; n < 3; ++n)
	{
		const unsigned int nP = (unsigned int)((n + 1) % 3);
		const unsigned int nPP = (unsigned int)((n + 2) % 3);
		for (int l = 0; l < 2; ++l)
		{
			if (!m_Op_TFSF->m_ActiveDir[n][l])
				continue;
			unsigned int pos[3] = {0, 0, 0};
			pos[n] = (l == 0) ? m_Op_TFSF->m_Start[n] : m_Op_TFSF->m_Stop[n];
			for (unsigned int i = 0; i < m_Op_TFSF->m_numLines[nP]; ++i)
			{
				pos[nP] = m_Op_TFSF->m_Start[nP] + i;
				for (unsigned int j = 0; j < m_Op_TFSF->m_numLines[nPP]; ++j)
				{
					pos[nPP] = m_Op_TFSF->m_Start[nPP] + j;
					VoltEdge eP = {nP, pos[0], pos[1], pos[2]};
					VoltEdge ePP = {nPP, pos[0], pos[1], pos[2]};
					out.push_back(eP);
					out.push_back(ePP);
				}
			}
		}
	}
	return true;
}

bool Engine_GPU_Ext_TFSF::CollectCurrEdges(std::vector<VoltEdge>& out) const
{
	out.reserve(out.size() + EntryCount());
	for (int n = 0; n < 3; ++n)
	{
		const unsigned int nP = (unsigned int)((n + 1) % 3);
		const unsigned int nPP = (unsigned int)((n + 2) % 3);
		for (int l = 0; l < 2; ++l)
		{
			if (!m_Op_TFSF->m_ActiveDir[n][l])
				continue;
			unsigned int pos[3] = {0, 0, 0};
			pos[n] = (l == 0) ? (m_Op_TFSF->m_Start[n] - 1) : m_Op_TFSF->m_Stop[n];
			for (unsigned int i = 0; i < m_Op_TFSF->m_numLines[nP]; ++i)
			{
				pos[nP] = m_Op_TFSF->m_Start[nP] + i;
				for (unsigned int j = 0; j < m_Op_TFSF->m_numLines[nPP]; ++j)
				{
					pos[nPP] = m_Op_TFSF->m_Start[nPP] + j;
					VoltEdge eP = {nP, pos[0], pos[1], pos[2]};
					VoltEdge ePP = {nPP, pos[0], pos[1], pos[2]};
					out.push_back(eP);
					out.push_back(ePP);
				}
			}
		}
	}
	return true;
}

bool Engine_GPU_Ext_TFSF::Upload(std::string& err)
{
	FreeDevice();
	const Excitation* exc = m_Op_TFSF->m_Exc;
	if (!exc)
	{
		err = "TFSF has no excitation signal";
		return false;
	}
	const unsigned int length = exc->GetLength();
	const size_t total = EntryCount();
	if (total > 0 && (length == 0 || !exc->GetCurrentSignal() || !exc->GetVoltageSignal()))
	{
		err = "TFSF excitation signal was not built";
		return false;
	}
	const gpu_core_grid& g = m_Eng_GPU->GetGrid();

	std::vector<unsigned long long> v_target, c_target;
	std::vector<unsigned> v_delay, c_delay;
	std::vector<float> v_delta, c_delta;
	std::vector<float> v_amp, c_amp;
	v_target.reserve(total);
	v_delay.reserve(total);
	v_delta.reserve(total);
	v_amp.reserve(total);
	c_target.reserve(total);
	c_delay.reserve(total);
	c_delta.reserve(total);
	c_amp.reserve(total);

	// Exact CPU traversal order from Engine_Ext_TFSF::DoPostVoltageUpdates /
	// DoPostCurrentUpdates: n = 0..2, lower plane then upper plane, i, j,
	// component nP (c=0) then nPP (c=1).
	for (int n = 0; n < 3; ++n)
	{
		const unsigned int nP = (unsigned int)((n + 1) % 3);
		const unsigned int nPP = (unsigned int)((n + 2) % 3);
		for (int l = 0; l < 2; ++l)
		{
			if (!m_Op_TFSF->m_ActiveDir[n][l])
				continue;
			unsigned int vpos[3] = {0, 0, 0};
			unsigned int cpos[3] = {0, 0, 0};
			vpos[n] = (l == 0) ? m_Op_TFSF->m_Start[n] : m_Op_TFSF->m_Stop[n];
			cpos[n] = (l == 0) ? (m_Op_TFSF->m_Start[n] - 1) : m_Op_TFSF->m_Stop[n];
			unsigned int ui_pos = 0;
			for (unsigned int i = 0; i < m_Op_TFSF->m_numLines[nP]; ++i)
			{
				vpos[nP] = cpos[nP] = m_Op_TFSF->m_Start[nP] + i;
				for (unsigned int j = 0; j < m_Op_TFSF->m_numLines[nPP]; ++j, ++ui_pos)
				{
					vpos[nPP] = cpos[nPP] = m_Op_TFSF->m_Start[nPP] + j;

					if (m_Eng_GPU->OwnsGlobalX(vpos[0]))
					{
						const unsigned int lvx = m_Eng_GPU->GlobalToLocalX(vpos[0]);
						v_target.push_back(gpu_core_index(g, nP, lvx, vpos[1], vpos[2]));
						v_delay.push_back(m_Op_TFSF->m_VoltDelay[n][l][0][ui_pos]);
						v_delta.push_back(m_Op_TFSF->m_VoltDelayDelta[n][l][0][ui_pos]);
						v_amp.push_back(m_Op_TFSF->m_VoltAmp[n][l][0][ui_pos]);

						v_target.push_back(gpu_core_index(g, nPP, lvx, vpos[1], vpos[2]));
						v_delay.push_back(m_Op_TFSF->m_VoltDelay[n][l][1][ui_pos]);
						v_delta.push_back(m_Op_TFSF->m_VoltDelayDelta[n][l][1][ui_pos]);
						v_amp.push_back(m_Op_TFSF->m_VoltAmp[n][l][1][ui_pos]);
					}

					if (m_Eng_GPU->OwnsGlobalX(cpos[0]))
					{
						const unsigned int lcx = m_Eng_GPU->GlobalToLocalX(cpos[0]);
						c_target.push_back(gpu_core_index(g, nP, lcx, cpos[1], cpos[2]));
						c_delay.push_back(m_Op_TFSF->m_CurrDelay[n][l][0][ui_pos]);
						c_delta.push_back(m_Op_TFSF->m_CurrDelayDelta[n][l][0][ui_pos]);
						c_amp.push_back(m_Op_TFSF->m_CurrAmp[n][l][0][ui_pos]);

						c_target.push_back(gpu_core_index(g, nPP, lcx, cpos[1], cpos[2]));
						c_delay.push_back(m_Op_TFSF->m_CurrDelay[n][l][1][ui_pos]);
						c_delta.push_back(m_Op_TFSF->m_CurrDelayDelta[n][l][1][ui_pos]);
						c_amp.push_back(m_Op_TFSF->m_CurrAmp[n][l][1][ui_pos]);
					}
				}
			}
		}
	}

	// Note: CPU DoPostVoltageUpdates uses GetCurrentSignal() (H-field added to V),
	// and DoPostCurrentUpdates uses GetVoltageSignal() (E-field added to I).
	m_volt = gpu_tfsf_create((unsigned)v_target.size(), v_target.empty() ? NULL : v_target.data(),
							 v_delay.empty() ? NULL : v_delay.data(), v_delta.empty() ? NULL : v_delta.data(),
							 v_amp.empty() ? NULL : v_amp.data(), exc->GetCurrentSignal(),
							 v_target.empty() ? 0 : length, m_Eng_GPU->GetStream());
	if (m_volt)
		m_curr = gpu_tfsf_create((unsigned)c_target.size(), c_target.empty() ? NULL : c_target.data(),
								 c_delay.empty() ? NULL : c_delay.data(), c_delta.empty() ? NULL : c_delta.data(),
								 c_amp.empty() ? NULL : c_amp.data(), exc->GetVoltageSignal(),
								 c_target.empty() ? 0 : length, m_Eng_GPU->GetStream());
	if (!m_volt || !m_curr)
	{
		err = std::string("uploading TFSF plane wave failed: ") + gpu_status_message();
		return false;
	}
	if (g_settings.GetVerboseLevel() > 0)
	{
		std::cout << "GPU engine: TFSF: " << gpu_tfsf_count(m_volt) << " E entries on " << gpu_tfsf_targets(m_volt)
				  << " edges, " << gpu_tfsf_count(m_curr) << " H entries on " << gpu_tfsf_targets(m_curr)
				  << " edges, " << length << " samples" << std::endl;
	}
	return true;
}

int Engine_GPU_Ext_TFSF::SignalPeriodSteps() const
{
	return int(m_Op_TFSF->m_Exc->GetSignalPeriod() / m_Op_TFSF->m_Exc->GetTimestep());
}

void Engine_GPU_Ext_TFSF::DoPostVoltageUpdates()
{
	if (gpu_tfsf_targets(m_volt) == 0 || m_Eng_GPU->Failed())
		return;
	if (m_Eng_GPU->GraphCapturing())
	{
		if (!gpu_tfsf_apply_devts(m_volt, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetDeviceTS(),
								  m_Eng_GPU->GetGraphTSOffset(), SignalPeriodSteps(), m_Eng_GPU->GetStream()))
			m_Eng_GPU->Fail(std::string("TFSF (post voltage update): ") + gpu_status_message());
		return;
	}
	if (!gpu_tfsf_apply(m_volt, m_Eng_GPU->GetDeviceVolt(), m_Eng->GetNumberOfTimesteps(), SignalPeriodSteps(),
						m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("TFSF (post voltage update): ") + gpu_status_message());
}

void Engine_GPU_Ext_TFSF::DoPostCurrentUpdates()
{
	if (gpu_tfsf_targets(m_curr) == 0 || m_Eng_GPU->Failed())
		return;
	if (m_Eng_GPU->GraphCapturing())
	{
		if (!gpu_tfsf_apply_devts(m_curr, m_Eng_GPU->GetDeviceCurr(), m_Eng_GPU->GetDeviceTS(),
								  m_Eng_GPU->GetGraphTSOffset(), SignalPeriodSteps(), m_Eng_GPU->GetStream()))
			m_Eng_GPU->Fail(std::string("TFSF (post current update): ") + gpu_status_message());
		return;
	}
	if (!gpu_tfsf_apply(m_curr, m_Eng_GPU->GetDeviceCurr(), m_Eng->GetNumberOfTimesteps(), SignalPeriodSteps(),
						m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("TFSF (post current update): ") + gpu_status_message());
}
