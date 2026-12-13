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

#ifndef ENGINE_GPU_EXT_MUR_H
#define ENGINE_GPU_EXT_MUR_H

#include "engine_gpu.h"
#include "FDTD/extensions/operator_ext_mur_abc.h"

struct gpu_mur;

//! Mur's absorbing boundary on one face, on the device: Engine_Ext_Mur_ABC
//! for Engine_GPU.
/*!
	Same priority and hooks as the CPU extension (DoPreVoltageUpdates,
	DoPostVoltageUpdates, Apply2Voltages); the arithmetic is in
	kernels_ext.cu (gpu_mur_*).

	The start timestep is the CPU's: when an excitation voltage tangential
	to the face lies on the face line, the face stays off until the longest
	delay of those plus the signal length plus 10 timesteps, with the CPU's
	warning naming that timestep. The host skips the launches until then.
*/
class Engine_GPU_Ext_Mur : public Engine_GPU_Extension
{
public:
	Engine_GPU_Ext_Mur(Operator_Ext_Mur_ABC* op_ext, bool quiet = false);
	virtual ~Engine_GPU_Ext_Mur();

	virtual bool Upload(std::string& err);
	virtual void FreeDevice();
	virtual size_t GetDeviceBytes() const;
	virtual size_t GetDeviceBytesNeeded() const;
	virtual bool CollectVoltEdges(std::vector<VoltEdge>& out) const;
	virtual bool CollectVoltReadEdges(std::vector<VoltEdge>& out) const;

	virtual void DoPreVoltageUpdates();
	virtual void DoPostVoltageUpdates();
	virtual void Apply2Voltages();
	virtual unsigned int GraphState() const {return IsActive() ? 1u : 0u;}
	virtual unsigned int NextGraphBarrier(unsigned int cur_ts) const
	{
		return cur_ts < m_start_TS ? m_start_TS : ~0u;
	}

	//! The first timestep at which the face acts (0: from the start).
	unsigned int GetStartTS() const {return m_start_TS;}
	//! The device side, for tests (NULL before Upload).
	const gpu_mur* GetDeviceData() const {return m_mur;}

protected:
	//! Engine_Ext_Mur_ABC::IsActive
	bool IsActive() const;

	Operator_Ext_Mur_ABC* m_Op_mur;
	gpu_mur* m_mur;
	unsigned int m_start_TS;
};

#endif // ENGINE_GPU_EXT_MUR_H
