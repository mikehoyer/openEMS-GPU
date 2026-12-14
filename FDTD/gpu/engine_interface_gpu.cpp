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
#include "operator_gpu.h"
#include "engine_gpu.h"

#include <stdexcept>

Engine_Interface_GPU::Engine_Interface_GPU(Operator_GPU* op) : Engine_Interface_FDTD(op)
{
	m_Eng_GPU = dynamic_cast<Engine_GPU*>(op->GetEngine());
	if (m_Eng_GPU == NULL)
		throw std::runtime_error("Engine_Interface_GPU::Engine_Interface_GPU: Error: GPU engine is not set!");
}

Engine_Interface_GPU::~Engine_Interface_GPU()
{
	m_Eng_GPU = NULL;
}

double Engine_Interface_GPU::CalcFastEnergy() const
{
	// Same combination as Engine_Interface_FDTD::CalcFastEnergy; the sums
	// come from the device (gpu_energy_sum).
	double e = 0, h = 0;
	m_Eng_GPU->CalcFastEnergy(&e, &h);
	return EPS0 * e + MUE0 * h;
}
