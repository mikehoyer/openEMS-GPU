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

#ifndef ENGINE_GPU_EXT_LUMPEDRLC_H
#define ENGINE_GPU_EXT_LUMPEDRLC_H

#include "engine_gpu.h"
#include "FDTD/extensions/operator_ext_lumpedRLC.h"

struct gpu_rlc;

//! Series RLC and parallel RLC with L on the device: Engine_Ext_LumpedRLC
//! for Engine_GPU.
/*!
	Same priority and hooks as the CPU extension (DoPreVoltageUpdates,
	Apply2Voltages); the arithmetic is in kernels_ext.cu (gpu_rlc_*).

	openEMS adds an Operator_Ext_LumpedRLC to every model with a lumped
	element, but only series circuits and parallel ones with an inductance
	get entries; a lumped port or a parallel R/C is folded into the operator
	coefficients. With no entries the CPU engine extension does nothing, and
	the GPU engine creates no extension at all (Engine_GPU::InitExtensions).
*/
class Engine_GPU_Ext_LumpedRLC : public Engine_GPU_Extension
{
public:
	Engine_GPU_Ext_LumpedRLC(Operator_Ext_LumpedRLC* op_ext);
	virtual ~Engine_GPU_Ext_LumpedRLC();

	//! Number of RLC entries of the operator extension (0: nothing to run).
	static unsigned int Count(const Operator_Ext_LumpedRLC* op_ext) {return op_ext->RLC_count;}

	virtual bool Upload(std::string& err);
	virtual void FreeDevice();
	virtual size_t GetDeviceBytes() const;
	virtual size_t GetDeviceBytesNeeded() const;
	virtual bool CollectVoltEdges(std::vector<VoltEdge>& out) const;

	virtual void DoPreVoltageUpdates();
	virtual void Apply2Voltages();
	virtual unsigned int GraphPeriod() const {return 3;}
	virtual unsigned int GraphState() const {return m_vrot * 3u + m_jrot;}

	//! The device side, for tests (NULL before Upload).
	const gpu_rlc* GetDeviceData() const {return m_rlc;}

protected:
	Operator_Ext_LumpedRLC* m_Op_RLC;
	gpu_rlc* m_rlc;
	//! How often the CPU extension would have rotated its Vd and J pointer
	//! triples (once per DoPreVoltageUpdates / Apply2Voltages), mod 3.
	unsigned m_vrot, m_jrot;
};

#endif // ENGINE_GPU_EXT_LUMPEDRLC_H
