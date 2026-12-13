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

#include "engine_gpu_ext_excitation.h"
#include "FDTD/extensions/operator_ext_excitation.h"
#include "FDTD/extensions/engine_extension.h"
#include "FDTD/excitation.h"
#include "tools/global.h"

#include <iostream>
#include <vector>

Engine_GPU_Ext_Excitation::Engine_GPU_Ext_Excitation(Operator_Ext_Excitation* op_ext) : Engine_GPU_Extension(op_ext)
{
	m_Op_Exc = op_ext;
	m_Priority = ENG_EXT_PRIO_EXCITATION;
	m_volt = NULL;
	m_curr = NULL;
}

Engine_GPU_Ext_Excitation::~Engine_GPU_Ext_Excitation()
{
	FreeDevice();
}

void Engine_GPU_Ext_Excitation::FreeDevice()
{
	gpu_exc_destroy(m_volt);
	gpu_exc_destroy(m_curr);
	m_volt = m_curr = NULL;
}

size_t Engine_GPU_Ext_Excitation::GetDeviceBytes() const
{
	return gpu_exc_device_bytes(m_volt) + gpu_exc_device_bytes(m_curr);
}

size_t Engine_GPU_Ext_Excitation::GetDeviceBytesNeeded() const
{
	const Excitation* exc = m_Op_Exc->m_Exc;
	const size_t sig_len = (exc && exc->GetLength() > 0) ? exc->GetLength() : 1;
	size_t bytes = 0;
	const unsigned counts[2] = {m_Op_Exc->Volt_Count, m_Op_Exc->Curr_Count};
	for (int f = 0; f < 2; ++f)
	{
		if (counts[f] == 0)
			continue;
		const size_t c = counts[f];
		// Upper bound (at most one target per entry): target, first[c+1], delay, amp, signal
		bytes += c * sizeof(unsigned long long) + (c + 1) * sizeof(unsigned) + c * sizeof(unsigned)
				 + c * sizeof(float) + sig_len * sizeof(float);
	}
	return bytes;
}

bool Engine_GPU_Ext_Excitation::CollectVoltEdges(std::vector<VoltEdge>& out) const
{
	const unsigned int count = m_Op_Exc->Volt_Count;
	out.reserve(out.size() + count);
	for (unsigned int n = 0; n < count; ++n)
	{
		VoltEdge e = {m_Op_Exc->Volt_dir[n], m_Op_Exc->Volt_index[0][n], m_Op_Exc->Volt_index[1][n],
					  m_Op_Exc->Volt_index[2][n]};
		out.push_back(e);
	}
	return true;
}

bool Engine_GPU_Ext_Excitation::CollectCurrEdges(std::vector<VoltEdge>& out) const
{
	const unsigned int count = m_Op_Exc->Curr_Count;
	out.reserve(out.size() + count);
	for (unsigned int n = 0; n < count; ++n)
	{
		VoltEdge e = {m_Op_Exc->Curr_dir[n], m_Op_Exc->Curr_index[0][n], m_Op_Exc->Curr_index[1][n],
					  m_Op_Exc->Curr_index[2][n]};
		out.push_back(e);
	}
	return true;
}

namespace
{
gpu_exc_list* upload(const Engine_GPU* eng, const gpu_core_grid& g, unsigned int count, unsigned int* const index[3],
					 const unsigned short* dir, const unsigned int* delay, const FDTD_FLOAT* amp,
					 const FDTD_FLOAT* signal, unsigned int length, gpu_stream_t stream)
{
	std::vector<unsigned long long> target;
	std::vector<unsigned int> f_delay;
	std::vector<float> f_amp;
	target.reserve(count);
	f_delay.reserve(count);
	f_amp.reserve(count);
	for (unsigned int n = 0; n < count; ++n)
	{
		const unsigned int gx = index[0][n];
		if (!eng->OwnsGlobalX(gx))
			continue;
		target.push_back(gpu_core_index(g, dir[n], eng->GlobalToLocalX(gx), index[1][n], index[2][n]));
		f_delay.push_back(delay[n]);
		f_amp.push_back(amp[n]);
	}
	const unsigned int fcount = (unsigned int)target.size();
	return gpu_exc_create(fcount, fcount ? target.data() : NULL, fcount ? f_delay.data() : NULL,
						  fcount ? f_amp.data() : NULL, signal, fcount ? length : 0, stream);
}
}

bool Engine_GPU_Ext_Excitation::Upload(std::string& err)
{
	FreeDevice();
	const Excitation* exc = m_Op_Exc->m_Exc;
	if (exc == NULL)
	{
		err = "the excitation has no signal";
		return false;
	}
	if ((m_Op_Exc->Volt_Count && !exc->GetVoltageSignal()) || (m_Op_Exc->Curr_Count && !exc->GetCurrentSignal()))
	{
		err = "the excitation signal was not built";
		return false;
	}
	const gpu_core_grid& g = m_Eng_GPU->GetGrid();
	unsigned int length = exc->GetLength();
	m_volt = upload(m_Eng_GPU, g, m_Op_Exc->Volt_Count, m_Op_Exc->Volt_index, m_Op_Exc->Volt_dir, m_Op_Exc->Volt_delay,
					m_Op_Exc->Volt_amp, exc->GetVoltageSignal(), m_Op_Exc->Volt_Count ? length : 0,
					m_Eng_GPU->GetStream());
	if (m_volt)
		m_curr = upload(m_Eng_GPU, g, m_Op_Exc->Curr_Count, m_Op_Exc->Curr_index, m_Op_Exc->Curr_dir,
						m_Op_Exc->Curr_delay, m_Op_Exc->Curr_amp, exc->GetCurrentSignal(),
						m_Op_Exc->Curr_Count ? length : 0, m_Eng_GPU->GetStream());
	if (!m_volt || !m_curr)
	{
		err = std::string("uploading the excitation failed: ") + gpu_status_message();
		return false;
	}
	if (g_settings.GetVerboseLevel() > 0)
	{
		std::cout << "GPU engine: excitation: " << gpu_exc_count(m_volt) << " E entries on "
				  << gpu_exc_targets(m_volt) << " edges, " << gpu_exc_count(m_curr) << " H entries on "
				  << gpu_exc_targets(m_curr) << " edges, " << length << " samples";
		if (gpu_exc_max_run(m_volt) > 1 || gpu_exc_max_run(m_curr) > 1)
			std::cout << " (shared edges are applied in order)";
		std::cout << std::endl;
	}
	return true;
}

int Engine_GPU_Ext_Excitation::SignalModulus(int numTS) const
{
	// engine_ext_excitation.cpp, unchanged
	int p = numTS+1;
	if (m_Op_Exc->m_Exc->GetSignalPeriod()>0)
		p = int(m_Op_Exc->m_Exc->GetSignalPeriod()/m_Op_Exc->m_Exc->GetTimestep());
	return p;
}

void Engine_GPU_Ext_Excitation::Apply2Voltages()
{
	if (gpu_exc_targets(m_volt) == 0 || m_Eng_GPU->Failed())
		return;
	if (m_Eng_GPU->GraphCapturing())
	{
		const int period = (m_Op_Exc->m_Exc->GetSignalPeriod() > 0)
							   ? int(m_Op_Exc->m_Exc->GetSignalPeriod() / m_Op_Exc->m_Exc->GetTimestep())
							   : 0;
		if (!gpu_exc_apply_devts(m_volt, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetDeviceTS(),
								 m_Eng_GPU->GetGraphTSOffset(), period, m_Eng_GPU->GetStream()))
			m_Eng_GPU->Fail(std::string("E excitation: ") + gpu_status_message());
		return;
	}
	int numTS = m_Eng->GetNumberOfTimesteps();
	if (!gpu_exc_apply(m_volt, m_Eng_GPU->GetDeviceVolt(), numTS, SignalModulus(numTS), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("E excitation: ") + gpu_status_message());
}

void Engine_GPU_Ext_Excitation::Apply2Current()
{
	if (gpu_exc_targets(m_curr) == 0 || m_Eng_GPU->Failed())
		return;
	if (m_Eng_GPU->GraphCapturing())
	{
		const int period = (m_Op_Exc->m_Exc->GetSignalPeriod() > 0)
							   ? int(m_Op_Exc->m_Exc->GetSignalPeriod() / m_Op_Exc->m_Exc->GetTimestep())
							   : 0;
		if (!gpu_exc_apply_devts(m_curr, m_Eng_GPU->GetDeviceCurr(), m_Eng_GPU->GetDeviceTS(),
								 m_Eng_GPU->GetGraphTSOffset(), period, m_Eng_GPU->GetStream()))
			m_Eng_GPU->Fail(std::string("H excitation: ") + gpu_status_message());
		return;
	}
	int numTS = m_Eng->GetNumberOfTimesteps();
	if (!gpu_exc_apply(m_curr, m_Eng_GPU->GetDeviceCurr(), numTS, SignalModulus(numTS), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("H excitation: ") + gpu_status_message());
}
