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

#ifndef ENGINE_GPU_EXT_CYLINDER_H
#define ENGINE_GPU_EXT_CYLINDER_H

#include "engine_gpu.h"
#include "FDTD/extensions/operator_ext_cylinder.h"

struct gpu_cyl;

//! Cylindrical boundary & r=0 axis extension on the device:
//! Engine_Ext_Cylinder for Engine_GPU.
class Engine_GPU_Ext_Cylinder : public Engine_GPU_Extension
{
public:
	Engine_GPU_Ext_Cylinder(Operator_Ext_Cylinder* op_ext);
	virtual ~Engine_GPU_Ext_Cylinder();

	virtual bool Upload(std::string& err);
	virtual void FreeDevice();
	virtual size_t GetDeviceBytes() const;
	virtual size_t GetDeviceBytesNeeded() const;

	// Cylindrical extension runs cleanly in split mode (global r=0 reduction
	// and periodic alpha wrap across y=0 and y=ny-2).
	virtual bool CollectVoltEdges(std::vector<VoltEdge>& out) const {(void)out; return false;}

	virtual void DoPostVoltageUpdates();
	virtual void DoPostCurrentUpdates();

protected:
	Operator_Ext_Cylinder* m_Op_Cyl_Ext;
	gpu_cyl* m_cyl;
};

#endif // ENGINE_GPU_EXT_CYLINDER_H
