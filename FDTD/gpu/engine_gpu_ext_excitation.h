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

#ifndef ENGINE_GPU_EXT_EXCITATION_H
#define ENGINE_GPU_EXT_EXCITATION_H

#include "engine_gpu.h"

class Operator_Ext_Excitation;
struct gpu_exc_list;

//! Soft E and H sources on the device: Engine_Ext_Excitation for Engine_GPU.
/*!
	Same priority and hooks as the CPU extension (Apply2Voltages,
	Apply2Current); the arithmetic is in kernels_ext.cu. Hard sources need
	nothing more: their zeroed coefficients are already in the operator.
*/
class Engine_GPU_Ext_Excitation : public Engine_GPU_Extension
{
public:
	Engine_GPU_Ext_Excitation(Operator_Ext_Excitation* op_ext);
	virtual ~Engine_GPU_Ext_Excitation();

	virtual bool Upload(std::string& err);
	virtual void FreeDevice();
	virtual size_t GetDeviceBytes() const;
	virtual size_t GetDeviceBytesNeeded() const;
	virtual bool CollectVoltEdges(std::vector<VoltEdge>& out) const;
	virtual bool CollectCurrEdges(std::vector<VoltEdge>& out) const;

	virtual void Apply2Voltages();
	virtual void Apply2Current();

protected:
	Operator_Ext_Excitation* m_Op_Exc;
	gpu_exc_list* m_volt;
	gpu_exc_list* m_curr;

	//! The modulus of the signal index, as Engine_Ext_Excitation computes it.
	int SignalModulus(int numTS) const;
};

#endif // ENGINE_GPU_EXT_EXCITATION_H
