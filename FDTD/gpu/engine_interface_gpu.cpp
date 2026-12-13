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

#include "engine_interface_gpu.h"
#include "FDTD/operator_multithread.h"
#include "FDTD/operator_cylinder.h"
#include "engine_gpu.h"

#include <stdexcept>

Engine_Interface_GPU::Engine_Interface_GPU(Operator_Multithread* op) : Engine_Interface_FDTD(op)
{
	m_Eng_GPU = dynamic_cast<Engine_GPU*>(op->GetEngine());
	if (m_Eng_GPU == NULL)
		throw std::runtime_error("Engine_Interface_GPU::Engine_Interface_GPU: Error: GPU engine is not set!");
	m_Op_Cyl = dynamic_cast<Operator_Cylinder*>(op);
}

Engine_Interface_GPU::~Engine_Interface_GPU()
{
	m_Eng_GPU = NULL;
	m_Op_Cyl = NULL;
}

double Engine_Interface_GPU::CalcFastEnergy() const
{
	// Same combination as Engine_Interface_FDTD::CalcFastEnergy; the sums
	// come from the device (gpu_energy_sum).
	double e = 0, h = 0;
	m_Eng_GPU->CalcFastEnergy(&e, &h);
	return EPS0 * e + MUE0 * h;
}

double* Engine_Interface_GPU::GetHField(const unsigned int* pos, double* out) const
{
	if (!m_Op_Cyl || !m_Op_Cyl->GetClosedAlpha())
		return Engine_Interface_FDTD::GetHField(pos, out);

	unsigned int iPos[] = {pos[0], pos[1], pos[2]};
	if ((m_InterpolType == CELL_INTERPOLATE) && (pos[1] == m_Op->GetNumberOfLines(1)))
		iPos[1] = 0;
	if ((m_InterpolType == NODE_INTERPOLATE) && (iPos[1] == 0))
		iPos[1] = m_Op->GetNumberOfLines(1);
	return Engine_Interface_FDTD::GetHField(iPos, out);
}

double* Engine_Interface_GPU::GetRawInterpolatedField(const unsigned int* pos, double* out, int type) const
{
	if (!m_Op_Cyl || !m_Op_Cyl->GetClosedAlpha())
		return Engine_Interface_FDTD::GetRawInterpolatedField(pos, out, type);

	unsigned int iPos[] = {pos[0], pos[1], pos[2]};
	if ((m_InterpolType == NODE_INTERPOLATE) && (pos[1] == 0))
		iPos[1] = m_Op->GetNumberOfLines(1);
	if ((m_InterpolType == CELL_INTERPOLATE) && (pos[1] == m_Op->GetNumberOfLines(1)))
		iPos[1] = 0;
	return Engine_Interface_FDTD::GetRawInterpolatedField(iPos, out, type);
}
