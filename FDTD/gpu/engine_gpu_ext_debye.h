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

#ifndef ENGINE_GPU_EXT_DEBYE_H
#define ENGINE_GPU_EXT_DEBYE_H

#include "engine_gpu.h"
#include "FDTD/extensions/operator_ext_debyematerial.h"

struct gpu_debye;

//! Debye dispersive material on the device: Engine_Ext_DebyeMaterial (with
//! Engine_Ext_Dispersive's Apply2Voltages) for Engine_GPU.
class Engine_GPU_Ext_Debye : public Engine_GPU_Extension
{
public:
	Engine_GPU_Ext_Debye(Operator_Ext_DebyeMaterial* op_ext);
	virtual ~Engine_GPU_Ext_Debye();

	virtual bool Upload(std::string& err);
	virtual void FreeDevice();
	virtual size_t GetDeviceBytes() const;
	virtual size_t GetDeviceBytesNeeded() const;
	virtual bool CollectVoltEdges(std::vector<VoltEdge>& out) const;

	virtual void DoPreVoltageUpdates();
	virtual void DoPostVoltageUpdates();
	virtual void Apply2Voltages();

	const gpu_debye* GetDeviceData() const {return m_debye;}

protected:
	Operator_Ext_DebyeMaterial* m_Op_Deb;
	gpu_debye* m_debye;
};

#endif // ENGINE_GPU_EXT_DEBYE_H
