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

#ifndef ENGINE_GPU_EXT_STEADYSTATE_H
#define ENGINE_GPU_EXT_STEADYSTATE_H

#include "engine_gpu.h"
#include "FDTD/extensions/operator_ext_steadystate.h"
#include "FDTD/extensions/engine_ext_steadystate.h"

#include <vector>

struct gpu_ss;

//! Steady-state detection on the device: Engine_Ext_SteadyState for Engine_GPU.
/*!
	Records the E-probe samples into a device ring buffer every timestep with no
	host synchronisation, and evaluates the energy and period-to-period probe
	difference on the host once per excitation period (TS >= 2*p, TS % p == 0).

	Exposes an Engine_Ext_SteadyState proxy via op_ext->m_Eng_Ext so openEMS
	can attach the Engine_Interface_FDTD and query GetLastDiff() unchanged.
*/
class Engine_GPU_Ext_SteadyState : public Engine_GPU_Extension
{
public:
	Engine_GPU_Ext_SteadyState(Operator_Ext_SteadyState* op_ext, bool is_peer = false);
	virtual ~Engine_GPU_Ext_SteadyState();

	virtual bool Upload(std::string& err);
	virtual void FreeDevice();
	virtual size_t GetDeviceBytes() const;
	virtual size_t GetDeviceBytesNeeded() const;
	virtual bool CollectVoltEdges(std::vector<VoltEdge>& out) const {(void)out; return true;}
	virtual bool CollectVoltReadEdges(std::vector<VoltEdge>& out) const;

	virtual void Apply2Voltages();

	virtual unsigned int NextGraphBarrier(unsigned int cur_ts) const
	{
		const unsigned int p = GetPeriodTS();
		if (p == 0)
			return ~0u;
		if (cur_ts < 2 * p)
			return 2 * p;
		const unsigned int rem = cur_ts % p;
		return rem == 0 ? cur_ts : (cur_ts + (p - rem));
	}

	unsigned int GetPeriodTS() const {return m_Op_SS ? m_Op_SS->m_TS_period : 0;}
	const Operator_Ext_SteadyState* GetOpSS() const {return m_Op_SS;}
	bool DownloadLocalRecords(std::vector<float>& out, std::vector<size_t>& global_idx) const;

protected:
	class Proxy : public Engine_Ext_SteadyState
	{
	public:
		Proxy(Operator_Ext_SteadyState* op_ext) : Engine_Ext_SteadyState(op_ext) {}
		Engine_Interface_FDTD* GetEngineInterface() const {return m_Eng_Interface;}
		void SetLastDiff(double d) {m_last_max_diff = d;}
	};

	Operator_Ext_SteadyState* m_Op_SS;
	Proxy* m_proxy;
	gpu_ss* m_ss;
	double m_last_total_energy;
	std::vector<float> m_host_records;
	std::vector<size_t> m_probe_global_idx;
};

#endif // ENGINE_GPU_EXT_STEADYSTATE_H
