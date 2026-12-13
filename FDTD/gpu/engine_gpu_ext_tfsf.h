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

#ifndef ENGINE_GPU_EXT_TFSF_H
#define ENGINE_GPU_EXT_TFSF_H

#include "engine_gpu.h"
#include "FDTD/extensions/operator_ext_tfsf.h"

struct gpu_tfsf_list;

//! Total-Field/Scattered-Field plane-wave excitation on the device:
//! Engine_Ext_TFSF for Engine_GPU.
class Engine_GPU_Ext_TFSF : public Engine_GPU_Extension
{
public:
	Engine_GPU_Ext_TFSF(Operator_Ext_TFSF* op_ext);
	virtual ~Engine_GPU_Ext_TFSF();

	virtual bool Upload(std::string& err);
	virtual void FreeDevice();
	virtual size_t GetDeviceBytes() const;
	virtual size_t GetDeviceBytesNeeded() const;
	virtual bool CollectVoltEdges(std::vector<VoltEdge>& out) const;
	virtual bool CollectCurrEdges(std::vector<VoltEdge>& out) const;

	virtual void DoPostVoltageUpdates();
	virtual void DoPostCurrentUpdates();

	const gpu_tfsf_list* GetVoltList() const {return m_volt;}
	const gpu_tfsf_list* GetCurrList() const {return m_curr;}

protected:
	size_t EntryCount() const;
	int SignalPeriodSteps() const;

	Operator_Ext_TFSF* m_Op_TFSF;
	gpu_tfsf_list* m_volt;
	gpu_tfsf_list* m_curr;
};

#endif // ENGINE_GPU_EXT_TFSF_H
