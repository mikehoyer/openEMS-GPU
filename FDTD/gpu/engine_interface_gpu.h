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

#ifndef ENGINE_INTERFACE_GPU_H
#define ENGINE_INTERFACE_GPU_H

#include "FDTD/engine_interface_fdtd.h"

class Operator_Multithread;
class Operator_Cylinder;
class Engine_GPU;

//! Engine interface of the GPU engine.
/*!
	Field reads go through Engine_Interface_FDTD, i.e. through the engine's
	GetVolt/GetCurr, which serve the host mirror. It must stay an
	Engine_Interface_FDTD: ProcessCurrent casts to it to read the engine
	directly. Only the end-criteria energy is the engine's own: a reduction
	of the device fields (Engine_GPU::CalcFastEnergy), the basic engine's
	formula to rounding, independent of how much the mirror holds.
	For cylindrical operators with closedAlpha, GetHField and
	GetRawInterpolatedField apply the same alpha wrap as
	Engine_Interface_Cylindrical_FDTD.
*/
class Engine_Interface_GPU : public Engine_Interface_FDTD
{
public:
	Engine_Interface_GPU(Operator_Multithread* op);
	virtual ~Engine_Interface_GPU();

	virtual double CalcFastEnergy() const;
	virtual double* GetHField(const unsigned int* pos, double* out) const;

	Engine_GPU* GetEngineGPU() const {return m_Eng_GPU;}

protected:
	virtual double* GetRawInterpolatedField(const unsigned int* pos, double* out, int type) const;

	Engine_GPU* m_Eng_GPU;
	Operator_Cylinder* m_Op_Cyl;
};

#endif // ENGINE_INTERFACE_GPU_H
