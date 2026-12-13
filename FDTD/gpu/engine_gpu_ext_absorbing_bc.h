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

#ifndef ENGINE_GPU_EXT_ABSORBING_BC_H
#define ENGINE_GPU_EXT_ABSORBING_BC_H

#include "engine_gpu.h"
#include "FDTD/extensions/operator_ext_absorbing_bc.h"

struct gpu_abc;

//! Local absorbing boundary condition sheet on the device:
//! Engine_Ext_Absorbing_BC (MUR_1ST and MUR_1ST_SA) for Engine_GPU.
class Engine_GPU_Ext_AbsorbingBC : public Engine_GPU_Extension
{
public:
	Engine_GPU_Ext_AbsorbingBC(Operator_Ext_Absorbing_BC* op_ext);
	virtual ~Engine_GPU_Ext_AbsorbingBC();

	static bool IsSupportedType(const Operator_Ext_Absorbing_BC* op_ext);

	virtual bool Upload(std::string& err);
	virtual void FreeDevice();
	virtual size_t GetDeviceBytes() const;
	virtual size_t GetDeviceBytesNeeded() const;
	virtual bool CollectVoltEdges(std::vector<VoltEdge>& out) const;
	virtual bool CollectVoltReadEdges(std::vector<VoltEdge>& out) const;
	virtual bool CollectCurrEdges(std::vector<VoltEdge>& out) const;
	virtual bool CollectCurrReadEdges(std::vector<VoltEdge>& out) const;

	virtual void DoPreVoltageUpdates();
	virtual void DoPostVoltageUpdates();
	virtual void Apply2Voltages();

	virtual void DoPreCurrentUpdates();
	virtual void DoPostCurrentUpdates();
	virtual void Apply2Current();

	const gpu_abc* GetDeviceData() const {return m_abc;}

protected:
	Operator_Ext_Absorbing_BC* m_Op_ABC;
	gpu_abc* m_abc;
	bool m_super_abs;
};

#endif // ENGINE_GPU_EXT_ABSORBING_BC_H
