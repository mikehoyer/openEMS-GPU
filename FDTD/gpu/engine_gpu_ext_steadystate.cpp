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

#include "engine_gpu_ext_steadystate.h"
#include "FDTD/extensions/engine_extension.h"
#include "FDTD/engine_interface_fdtd.h"
#include "tools/global.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

Engine_GPU_Ext_SteadyState::Engine_GPU_Ext_SteadyState(Operator_Ext_SteadyState* op_ext, bool is_peer)
	: Engine_GPU_Extension(op_ext)
{
	m_Op_SS = op_ext;
	m_Priority = ENG_EXT_PRIO_STEADYSTATE;
	m_ss = NULL;
	m_last_total_energy = 0.0;
	m_proxy = NULL;
	if (!is_peer)
	{
		m_proxy = new Proxy(op_ext);
		m_Op_SS->m_Eng_Ext = m_proxy;
	}
}

Engine_GPU_Ext_SteadyState::~Engine_GPU_Ext_SteadyState()
{
	FreeDevice();
	if (m_Op_SS && m_Op_SS->m_Eng_Ext == m_proxy)
		m_Op_SS->m_Eng_Ext = NULL;
	delete m_proxy;
	m_proxy = NULL;
}

void Engine_GPU_Ext_SteadyState::FreeDevice()
{
	gpu_ss_destroy(m_ss);
	m_ss = NULL;
	std::vector<float>().swap(m_host_records);
}

size_t Engine_GPU_Ext_SteadyState::GetDeviceBytes() const
{
	return gpu_ss_device_bytes(m_ss);
}

size_t Engine_GPU_Ext_SteadyState::GetDeviceBytesNeeded() const
{
	return gpu_ss_bytes_needed((unsigned)m_Op_SS->m_E_probe_dir.size(), m_Op_SS->m_TS_period);
}

bool Engine_GPU_Ext_SteadyState::CollectVoltReadEdges(std::vector<VoltEdge>& out) const
{
	const size_t n = m_Op_SS->m_E_probe_dir.size();
	out.reserve(out.size() + n);
	for (size_t i = 0; i < n; ++i)
	{
		VoltEdge e = {(unsigned int)m_Op_SS->m_E_probe_dir[i], m_Op_SS->m_E_probe_pos[0][i],
					  m_Op_SS->m_E_probe_pos[1][i], m_Op_SS->m_E_probe_pos[2][i]};
		out.push_back(e);
	}
	return true;
}

bool Engine_GPU_Ext_SteadyState::Upload(std::string& err)
{
	FreeDevice();
	const size_t n = m_Op_SS->m_E_probe_dir.size();
	const unsigned int p = m_Op_SS->m_TS_period;
	const gpu_core_grid& g = m_Eng_GPU->GetGrid();
	std::vector<unsigned long long> target;
	m_probe_global_idx.clear();
	target.reserve(n);
	m_probe_global_idx.reserve(n);
	for (size_t i = 0; i < n; ++i)
	{
		const unsigned int gx = m_Op_SS->m_E_probe_pos[0][i];
		if (!m_Eng_GPU->OwnsGlobalX(gx))
			continue;
		target.push_back(gpu_core_index(g, (unsigned)m_Op_SS->m_E_probe_dir[i], m_Eng_GPU->GlobalToLocalX(gx),
										m_Op_SS->m_E_probe_pos[1][i], m_Op_SS->m_E_probe_pos[2][i]));
		m_probe_global_idx.push_back(i);
	}
	m_ss = gpu_ss_create((unsigned)target.size(), p, target.empty() ? NULL : target.data(), m_Eng_GPU->GetStream());
	if (!m_ss)
	{
		err = std::string("uploading steady-state probe ring buffer failed: ") + gpu_status_message();
		return false;
	}
	if (m_proxy)
		m_host_records.resize(n * 2 * (size_t)p, 0.0f);
	if (g_settings.GetVerboseLevel() > 0 && m_proxy)
		std::cout << "GPU engine: steady-state detection: " << n << " E-probes, period " << p << " timesteps"
				  << std::endl;
	return true;
}

bool Engine_GPU_Ext_SteadyState::DownloadLocalRecords(std::vector<float>& out, std::vector<size_t>& global_idx) const
{
	global_idx = m_probe_global_idx;
	const size_t ln = m_probe_global_idx.size();
	if (ln == 0)
	{
		out.clear();
		return true;
	}
	out.resize(ln * 2 * (size_t)m_Op_SS->m_TS_period, 0.0f);
	if (!gpu_set_device(m_Eng_GPU->GetDevice()))
		return false;
	return gpu_ss_download(m_ss, out.data(), m_Eng_GPU->GetStream());
}

void Engine_GPU_Ext_SteadyState::Apply2Voltages()
{
	if (m_Eng_GPU->Failed())
		return;
	const unsigned int p = m_Op_SS->m_TS_period;
	if (p == 0)
		return;
	if (m_Eng_GPU->GraphCapturing())
	{
		if (!m_probe_global_idx.empty()
			&& !gpu_ss_record_devts(m_ss, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetDeviceTS(),
									m_Eng_GPU->GetGraphTSOffset(), m_Eng_GPU->GetStream()))
			m_Eng_GPU->Fail(std::string("steady-state probe record: ") + gpu_status_message());
		return;
	}
	const unsigned int TS = m_Eng->GetNumberOfTimesteps();
	const unsigned int rel_pos = TS % (2 * p);
	if (!m_probe_global_idx.empty()
		&& !gpu_ss_record(m_ss, m_Eng_GPU->GetDeviceVolt(), rel_pos, m_Eng_GPU->GetStream()))
	{
		m_Eng_GPU->Fail(std::string("steady-state probe record: ") + gpu_status_message());
		return;
	}
	if (!m_proxy)
		return;	// peer ranks only record; root rank gathers and evaluates
	if ((TS % p == 0) && (TS >= 2 * p))
	{
		const size_t nprobes = m_Op_SS->m_E_probe_dir.size();
		const size_t stride = 2 * (size_t)p;
		if (!m_Eng_GPU->IsMultiGPU())
		{
			if (nprobes > 0 && !gpu_ss_download(m_ss, m_host_records.data(), m_Eng_GPU->GetStream()))
			{
				m_Eng_GPU->Fail(std::string("steady-state probe download: ") + gpu_status_message());
				return;
			}
		}
		else if (nprobes > 0)
		{
			auto copy_rank = [&](const Engine_GPU_Ext_SteadyState* ext) -> bool {
				std::vector<float> lbuf;
				std::vector<size_t> gidx;
				if (!ext->DownloadLocalRecords(lbuf, gidx))
					return false;
				for (size_t li = 0; li < gidx.size(); ++li)
					memcpy(&m_host_records[gidx[li] * stride], &lbuf[li * stride], stride * sizeof(float));
				return true;
			};
			if (!copy_rank(this))
			{
				m_Eng_GPU->Fail(std::string("steady-state probe download: ") + gpu_status_message());
				return;
			}
			const std::vector<Engine_GPU*>& peers = m_Eng_GPU->GetMultiGPUPeers();
			for (size_t r = 0; r < peers.size(); ++r)
			{
				const std::vector<Engine_Extension*>& pexts = peers[r]->GetExtensions();
				for (size_t e = 0; e < pexts.size(); ++e)
				{
					const Engine_GPU_Ext_SteadyState* pss = dynamic_cast<const Engine_GPU_Ext_SteadyState*>(pexts[e]);
					if (pss && pss->GetOpSS() == m_Op_SS && !copy_rank(pss))
					{
						m_Eng_GPU->Fail(std::string("steady-state probe download: ") + gpu_status_message());
						return;
					}
				}
			}
			gpu_set_device(m_Eng_GPU->GetDevice());
		}
		bool no_valid = true;
		double last_max_diff = 0.0;
		Engine_Interface_FDTD* eng_if = m_proxy->GetEngineInterface();
		if (eng_if)
		{
			const double curr_total_energy = eng_if->CalcFastEnergy();
			if (m_last_total_energy > 0.0)
			{
				last_max_diff = std::fabs(curr_total_energy - m_last_total_energy) / m_last_total_energy;
				no_valid = false;
			}
			m_last_total_energy = curr_total_energy;
		}
		unsigned int old_pos = 0;
		unsigned int new_pos = p;
		if (rel_pos <= p)
		{
			new_pos = 0;
			old_pos = p;
		}
		std::vector<double> curr_pow(nprobes, 0.0);
		std::vector<double> diff_pow(nprobes, 0.0);
		double max_pow = 0.0;
		for (size_t n = 0; n < nprobes; ++n)
		{
			const float* buf = &m_host_records[n * stride];
			for (unsigned int nt = 0; nt < p; ++nt)
			{
				const double vn = (double)buf[nt + new_pos];
				const double vo = (double)buf[nt + old_pos];
				curr_pow[n] += vn * vn;
				diff_pow[n] += (vo - vn) * (vo - vn);
			}
			max_pow = std::max(max_pow, curr_pow[n]);
		}
		for (size_t n = 0; n < nprobes; ++n)
		{
			if (curr_pow[n] > max_pow * 1e-2)
			{
				last_max_diff = std::max(last_max_diff, diff_pow[n] / curr_pow[n]);
				no_valid = false;
			}
		}
		if (no_valid || last_max_diff > 1.0)
			last_max_diff = 1.0;
		m_proxy->SetLastDiff(last_max_diff);
	}
}
