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

#ifndef ENGINE_GPU_EXT_DISPERSIVE_H
#define ENGINE_GPU_EXT_DISPERSIVE_H

#include "engine_gpu.h"
#include "FDTD/extensions/operator_ext_lorentzmaterial.h"

struct gpu_disp;

//! The voltage ADE of a Lorentz/Drude material or a conducting sheet on the
//! device: Engine_Ext_LorentzMaterial (with Engine_Ext_Dispersive's apply)
//! for Engine_GPU.
/*!
	Same priority and hooks as the CPU extension (DoPreVoltageUpdates,
	Apply2Voltages); the arithmetic is in kernels_ext.cu (gpu_disp_*). The
	conducting sheet is an Operator_Ext_LorentzMaterial of order 2 without
	the pole term, so it runs through this class unchanged.

	Only the electric (voltage) ADE exists on the device. A material with a
	magnetic dispersion (mue_plasma > 0 in some order: the CPU's current
	ADE) is rejected by Engine_GPU::New, see HasCurrentADE.
*/
class Engine_GPU_Ext_Dispersive : public Engine_GPU_Extension
{
public:
	Engine_GPU_Ext_Dispersive(Operator_Ext_LorentzMaterial* op_ext);
	virtual ~Engine_GPU_Ext_Dispersive();

	//! True if some dispersion order of the operator extension has the
	//! current (magnetic, mu-dispersive) ADE on, which the GPU engine does
	//! not implement.
	static bool HasCurrentADE(const Operator_Ext_LorentzMaterial* op_ext);
	//! Elements (order, component, cell) of the voltage ADE.
	static unsigned Count(const Operator_Ext_LorentzMaterial* op_ext);

	virtual bool Upload(std::string& err);
	virtual void FreeDevice();
	virtual size_t GetDeviceBytes() const;
	virtual size_t GetDeviceBytesNeeded() const;
	virtual bool CollectVoltEdges(std::vector<VoltEdge>& out) const;

	virtual void DoPreVoltageUpdates();
	virtual void Apply2Voltages();

	//! The device side, for tests (NULL before Upload).
	const gpu_disp* GetDeviceData() const {return m_disp;}

protected:
	//! Does the operator extension have the pole term in some active order?
	bool HasLorentzPole() const;

	Operator_Ext_LorentzMaterial* m_Op_Lor;
	gpu_disp* m_disp;
};

#endif // ENGINE_GPU_EXT_DISPERSIVE_H
