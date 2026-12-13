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

#include "engine_gpu_ext_dispersive.h"
#include "tools/global.h"

#include <cmath>
#include <iostream>
#include <vector>

Engine_GPU_Ext_Dispersive::Engine_GPU_Ext_Dispersive(Operator_Ext_LorentzMaterial* op_ext)
	: Engine_GPU_Extension(op_ext)
{
	// Engine_Ext_LorentzMaterial keeps the default priority (Engine_Extension).
	m_Op_Lor = op_ext;
	m_disp = NULL;
	m_curr_disp = NULL;
}

Engine_GPU_Ext_Dispersive::~Engine_GPU_Ext_Dispersive()
{
	FreeDevice();
}

bool Engine_GPU_Ext_Dispersive::HasCurrentADE(const Operator_Ext_LorentzMaterial* op_ext)
{
	for (int o = 0; o < op_ext->m_Order; ++o)
		if (op_ext->m_curr_ADE_On && op_ext->m_curr_ADE_On[o])
			return true;
	return false;
}

unsigned Engine_GPU_Ext_Dispersive::Count(const Operator_Ext_LorentzMaterial* op_ext)
{
	size_t count = 0;
	for (int o = 0; o < op_ext->m_Order; ++o)
		if (op_ext->m_volt_ADE_On && op_ext->m_volt_ADE_On[o])
			count += 3 * (size_t)op_ext->m_LM_Count.at(o);
	return count > 0xFFFFFFFFu ? 0xFFFFFFFFu : (unsigned)count;
}

unsigned Engine_GPU_Ext_Dispersive::CountCurr(const Operator_Ext_LorentzMaterial* op_ext)
{
	size_t count = 0;
	for (int o = 0; o < op_ext->m_Order; ++o)
		if (op_ext->m_curr_ADE_On && op_ext->m_curr_ADE_On[o])
			count += 3 * (size_t)op_ext->m_LM_Count.at(o);
	return count > 0xFFFFFFFFu ? 0xFFFFFFFFu : (unsigned)count;
}

bool Engine_GPU_Ext_Dispersive::HasLorentzPole() const
{
	for (int o = 0; o < m_Op_Lor->m_Order; ++o)
		if (m_Op_Lor->m_volt_ADE_On && m_Op_Lor->m_volt_ADE_On[o]
			&& m_Op_Lor->m_volt_Lor_ADE_On && m_Op_Lor->m_volt_Lor_ADE_On[o]
			&& m_Op_Lor->m_LM_Count.at(o) > 0)
			return true;
	return false;
}

bool Engine_GPU_Ext_Dispersive::HasCurrLorentzPole() const
{
	for (int o = 0; o < m_Op_Lor->m_Order; ++o)
		if (m_Op_Lor->m_curr_ADE_On && m_Op_Lor->m_curr_ADE_On[o]
			&& m_Op_Lor->m_curr_Lor_ADE_On && m_Op_Lor->m_curr_Lor_ADE_On[o]
			&& m_Op_Lor->m_LM_Count.at(o) > 0)
			return true;
	return false;
}

void Engine_GPU_Ext_Dispersive::FreeDevice()
{
	gpu_disp_destroy(m_disp);
	gpu_disp_destroy(m_curr_disp);
	m_disp = NULL;
	m_curr_disp = NULL;
}

size_t Engine_GPU_Ext_Dispersive::GetDeviceBytes() const
{
	return gpu_disp_device_bytes(m_disp) + gpu_disp_device_bytes(m_curr_disp);
}

size_t Engine_GPU_Ext_Dispersive::GetDeviceBytesNeeded() const
{
	// at most one target per element
	const unsigned vcount = Count(m_Op_Lor);
	const unsigned ccount = CountCurr(m_Op_Lor);
	return gpu_disp_bytes_needed(vcount, vcount, HasLorentzPole())
		   + gpu_disp_bytes_needed(ccount, ccount, HasCurrLorentzPole());
}

bool Engine_GPU_Ext_Dispersive::CollectVoltEdges(std::vector<VoltEdge>& out) const
{
	const Operator_Ext_LorentzMaterial* op = m_Op_Lor;
	for (int o = 0; o < op->m_Order; ++o)
	{
		if (!op->m_volt_ADE_On || !op->m_volt_ADE_On[o])
			continue;
		const unsigned count = op->m_LM_Count.at(o);
		if (count == 0)
			continue;
		const bool pole = op->m_volt_Lor_ADE_On && op->m_volt_Lor_ADE_On[o];
		unsigned int** pos = op->m_LM_pos[o];
		for (unsigned int n = 0; n < 3; ++n)
		{
			for (unsigned int i = 0; i < count; ++i)
			{
				const float vi = op->v_int_ADE[o][n][i];
				const float ve = op->v_ext_ADE[o][n][i];
				if (!pole && ve == 0.0f && !std::signbit(ve) && vi >= 0.0f && !std::signbit(vi) && std::isfinite(vi))
					continue;
				VoltEdge e = {n, pos[0][i], pos[1][i], pos[2][i]};
				out.push_back(e);
			}
		}
	}
	return true;
}

bool Engine_GPU_Ext_Dispersive::CollectCurrEdges(std::vector<VoltEdge>& out) const
{
	const Operator_Ext_LorentzMaterial* op = m_Op_Lor;
	for (int o = 0; o < op->m_Order; ++o)
	{
		if (!op->m_curr_ADE_On || !op->m_curr_ADE_On[o])
			continue;
		const unsigned count = op->m_LM_Count.at(o);
		if (count == 0)
			continue;
		const bool pole = op->m_curr_Lor_ADE_On && op->m_curr_Lor_ADE_On[o];
		unsigned int** pos = op->m_LM_pos[o];
		for (unsigned int n = 0; n < 3; ++n)
		{
			for (unsigned int i = 0; i < count; ++i)
			{
				const float ii = op->i_int_ADE[o][n][i];
				const float ie = op->i_ext_ADE[o][n][i];
				if (!pole && ie == 0.0f && !std::signbit(ie) && ii >= 0.0f && !std::signbit(ii) && std::isfinite(ii))
					continue;
				VoltEdge e = {n, pos[0][i], pos[1][i], pos[2][i]};
				out.push_back(e);
			}
		}
	}
	return true;
}

bool Engine_GPU_Ext_Dispersive::Upload(std::string& err)
{
	FreeDevice();
	const gpu_core_grid& g = m_Eng_GPU->GetGrid();
	const Operator_Ext_LorentzMaterial* op = m_Op_Lor;

	auto upload_half = [&](bool curr, bool with_lor, gpu_disp*& dst, unsigned& orders, unsigned& lor_orders) -> bool {
		const bool* ade_on = curr ? op->m_curr_ADE_On : op->m_volt_ADE_On;
		const bool* lor_on = curr ? op->m_curr_Lor_ADE_On : op->m_volt_Lor_ADE_On;
		FDTD_FLOAT*** c_int = curr ? op->i_int_ADE : op->v_int_ADE;
		FDTD_FLOAT*** c_ext = curr ? op->i_ext_ADE : op->v_ext_ADE;
		FDTD_FLOAT*** c_lor = curr ? op->i_Lor_ADE : op->v_Lor_ADE;
		size_t total = 0;
		for (int o = 0; o < op->m_Order; ++o)
			if (ade_on && ade_on[o])
				total += 3 * (size_t)op->m_LM_Count.at(o);
		if (total > 0xFFFFFFFFu)
		{
			err = "too many dispersive cells for the GPU engine";
			return false;
		}
		std::vector<unsigned long long> target;
		std::vector<float> a_int, a_ext, a_lor;
		std::vector<unsigned char> lor;
		target.reserve(total);
		a_int.reserve(total);
		a_ext.reserve(total);
		if (with_lor)
		{
			a_lor.reserve(total);
			lor.reserve(total);
		}
		orders = 0;
		lor_orders = 0;
		for (int o = 0; o < op->m_Order; ++o)
		{
			if (!ade_on || !ade_on[o])
				continue;
			const unsigned count = op->m_LM_Count.at(o);
			if (count == 0)
				continue;
			++orders;
			const bool pole = lor_on && lor_on[o];
			lor_orders += pole;
			unsigned int** pos = op->m_LM_pos[o];
			for (int n = 0; n < 3; ++n)
			{
				for (unsigned i = 0; i < count; ++i)
				{
					const unsigned x = pos[0][i], y = pos[1][i], z = pos[2][i];
					if (!m_Eng_GPU->OwnsGlobalX(x))
						continue;
					const unsigned lx = m_Eng_GPU->GlobalToLocalX(x);
					if (lx >= g.nx || y >= g.ny || z >= g.nz)
					{
						err = "dispersive cell " + std::to_string(i) + " of order " + std::to_string(o)
							  + " lies outside the grid";
						return false;
					}
					const float ci = c_int[o][n][i];
					const float ce = c_ext[o][n][i];
					// Inactive component (e.g. normal component of a 2D conducting sheet):
					// ADE starts at +0 and stays +0 forever, and F - (+0) == F bit for bit.
					if (!pole && ce == 0.0f && !std::signbit(ce) && ci >= 0.0f && !std::signbit(ci) && std::isfinite(ci))
						continue;
					target.push_back(gpu_core_index(g, n, lx, y, z));
					a_int.push_back(ci);
					a_ext.push_back(ce);
					if (with_lor)
					{
						a_lor.push_back(pole ? c_lor[o][n][i] : 0.0f);
						lor.push_back(pole ? 1 : 0);
					}
				}
			}
		}
		const unsigned count = (unsigned)target.size();
		dst = gpu_disp_create(count, target.data(), a_int.data(), a_ext.data(), with_lor ? a_lor.data() : NULL,
							  with_lor ? lor.data() : NULL, m_Eng_GPU->GetStream());
		if (!dst)
		{
			err = std::string("uploading the ") + op->GetExtensionName() + " failed: " + gpu_status_message();
			return false;
		}
		return true;
	};

	unsigned v_orders = 0, v_lor_orders = 0, c_orders = 0, c_lor_orders = 0;
	if (!upload_half(false, HasLorentzPole(), m_disp, v_orders, v_lor_orders)
		|| !upload_half(true, HasCurrLorentzPole(), m_curr_disp, c_orders, c_lor_orders))
	{
		FreeDevice();
		return false;
	}
	if (g_settings.GetVerboseLevel() > 0)
	{
		std::cout << "GPU engine: " << op->GetExtensionName() << ": " << v_orders << " order"
				  << (v_orders == 1 ? "" : "s") << " with the voltage ADE, " << gpu_disp_count(m_disp)
				  << " values on " << gpu_disp_targets(m_disp) << " edges";
		if (v_lor_orders)
			std::cout << ", Lorentz pole term in " << v_lor_orders << " order" << (v_lor_orders == 1 ? "" : "s");
		if (c_orders)
		{
			std::cout << "; " << c_orders << " order" << (c_orders == 1 ? "" : "s") << " with the current ADE, "
					  << gpu_disp_count(m_curr_disp) << " values on " << gpu_disp_targets(m_curr_disp) << " edges";
			if (c_lor_orders)
				std::cout << ", Lorentz pole term in " << c_lor_orders << " order"
						  << (c_lor_orders == 1 ? "" : "s");
		}
		std::cout << std::endl;
	}
	return true;
}

void Engine_GPU_Ext_Dispersive::DoPreVoltageUpdates()
{
	if (gpu_disp_targets(m_disp) == 0 || m_Eng_GPU->Failed())
		return;
	if (!gpu_disp_pre(m_disp, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(m_Op_Lor->GetExtensionName() + " (pre voltage update): " + gpu_status_message());
}

void Engine_GPU_Ext_Dispersive::Apply2Voltages()
{
	if (gpu_disp_targets(m_disp) == 0 || m_Eng_GPU->Failed())
		return;
	if (!gpu_disp_apply(m_disp, m_Eng_GPU->GetDeviceVolt(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(m_Op_Lor->GetExtensionName() + " (voltage apply): " + gpu_status_message());
}

void Engine_GPU_Ext_Dispersive::DoPreCurrentUpdates()
{
	if (gpu_disp_targets(m_curr_disp) == 0 || m_Eng_GPU->Failed())
		return;
	if (!gpu_disp_pre(m_curr_disp, m_Eng_GPU->GetDeviceCurr(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(m_Op_Lor->GetExtensionName() + " (pre current update): " + gpu_status_message());
}

void Engine_GPU_Ext_Dispersive::Apply2Current()
{
	if (gpu_disp_targets(m_curr_disp) == 0 || m_Eng_GPU->Failed())
		return;
	if (!gpu_disp_apply(m_curr_disp, m_Eng_GPU->GetDeviceCurr(), m_Eng_GPU->GetStream()))
		m_Eng_GPU->Fail(m_Op_Lor->GetExtensionName() + " (current apply): " + gpu_status_message());
}
