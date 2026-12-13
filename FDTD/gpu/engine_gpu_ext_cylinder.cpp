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

#include "engine_gpu_ext_cylinder.h"
#include "tools/global.h"

#include <iostream>

Engine_GPU_Ext_Cylinder::Engine_GPU_Ext_Cylinder(Operator_Ext_Cylinder* op_ext) : Engine_GPU_Extension(op_ext)
{
	m_Op_Cyl_Ext = op_ext;
	m_cyl = NULL;
	m_Priority = ENG_EXT_PRIO_CYLINDER;
}

Engine_GPU_Ext_Cylinder::~Engine_GPU_Ext_Cylinder()
{
	FreeDevice();
}

void Engine_GPU_Ext_Cylinder::FreeDevice()
{
	gpu_cyl_destroy(m_cyl);
	m_cyl = NULL;
}

size_t Engine_GPU_Ext_Cylinder::GetDeviceBytes() const
{
	return gpu_cyl_device_bytes(m_cyl);
}

size_t Engine_GPU_Ext_Cylinder::GetDeviceBytesNeeded() const
{
	if (!m_Eng_GPU || !m_Op_Cyl_Ext)
		return 0;
	return gpu_cyl_bytes_needed(m_Eng_GPU->GetGrid(), m_Op_Cyl_Ext->CC_R0_included);
}

bool Engine_GPU_Ext_Cylinder::Upload(std::string& err)
{
	const gpu_core_grid& g = m_Eng_GPU->GetGrid();
	m_cyl = gpu_cyl_create(g, m_Op_Cyl_Ext->CC_closedAlpha, m_Op_Cyl_Ext->CC_R0_included, m_Op_Cyl_Ext->vv_R0,
						   m_Op_Cyl_Ext->vi_R0, m_Eng_GPU->GetStream());
	if (!m_cyl)
	{
		err = std::string("uploading cylindrical extension failed: ") + gpu_status_message();
		return false;
	}
	if (g_settings.GetVerboseLevel() > 0)
		std::cout << "GPU engine: cylindrical coordinates (closedAlpha=" << (m_Op_Cyl_Ext->CC_closedAlpha ? "yes" : "no")
				  << ", R0=" << (m_Op_Cyl_Ext->CC_R0_included ? "yes" : "no") << ")" << std::endl;
	return true;
}

void Engine_GPU_Ext_Cylinder::DoPostVoltageUpdates()
{
	if (!m_cyl || m_Eng_GPU->Failed())
		return;
	if (!gpu_cyl_post_volt(m_cyl, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetDeviceCurr(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("cylindrical post-voltage update: ") + gpu_status_message());
}

void Engine_GPU_Ext_Cylinder::DoPostCurrentUpdates()
{
	if (!m_cyl || m_Eng_GPU->Failed())
		return;
	if (!gpu_cyl_post_curr(m_cyl, m_Eng_GPU->GetDeviceCurr(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(std::string("cylindrical post-current update: ") + gpu_status_message());
}
