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

#include "engine_gpu.h"
#include "engine_gpu_ext_excitation.h"
#include "engine_gpu_ext_tfsf.h"
#include "engine_gpu_ext_upml.h"
#include "engine_gpu_ext_lumpedrlc.h"
#include "engine_gpu_ext_mur.h"
#include "engine_gpu_ext_absorbing_bc.h"
#include "engine_gpu_ext_dispersive.h"
#include "engine_gpu_ext_debye.h"
#include "engine_gpu_ext_steadystate.h"
#include "engine_gpu_ext_cylinder.h"
#include "gpu_device_select.h"

#include "FDTD/operator_cylindermultigrid.h"

#include "FDTD/extensions/operator_extension.h"
#include "FDTD/extensions/operator_ext_excitation.h"
#include "FDTD/extensions/operator_ext_upml.h"
#include "FDTD/extensions/operator_ext_lumpedRLC.h"
#include "FDTD/extensions/operator_ext_mur_abc.h"
#include "FDTD/extensions/operator_ext_lorentzmaterial.h"
#include "FDTD/extensions/operator_ext_conductingsheet.h"
#include "FDTD/extensions/operator_ext_debyematerial.h"
#include "FDTD/extensions/operator_ext_tfsf.h"
#include "FDTD/extensions/operator_ext_steadystate.h"
#include "FDTD/extensions/operator_ext_absorbing_bc.h"
#include "FDTD/extensions/operator_ext_cylinder.h"
#include "tools/global.h"
#include "tools/denormal.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

using std::cout;
using std::cerr;
using std::endl;

namespace
{
// Device memory the engine leaves free for the runtime and other users.
const size_t GPU_VRAM_RESERVE = Engine_GPU::VRAMReserve();

std::string gib(size_t bytes)
{
	std::ostringstream s;
	s << std::fixed << std::setprecision(2) << bytes / 1073741824.0 << " GiB";
	return s.str();
}

double seconds_since(std::chrono::steady_clock::time_point t0)
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
}

void Engine_GPU_Extension::SetEngine(Engine* eng)
{
	Engine_Extension::SetEngine(eng);
	m_Eng_GPU = dynamic_cast<Engine_GPU*>(eng);
}

Engine_GPU::ExtSupport Engine_GPU::ClassifyExtension(const Operator_Extension* ext, std::string& tag)
{
	// Order matters where classes derive from each other: the conducting
	// sheet is a Lorentz material; Debye is a dispersive material but not a
	// Lorentz one.
	if (dynamic_cast<const Operator_Ext_Excitation*>(ext))
	{
		tag = "excitation";
		return EXT_SUPPORTED;
	}
	if (dynamic_cast<const Operator_Ext_UPML*>(ext))
	{
		tag = "UPML";
		return EXT_SUPPORTED;
	}
	if (const Operator_Ext_LumpedRLC* rlc = dynamic_cast<const Operator_Ext_LumpedRLC*>(ext))
	{
		// Every model with a lumped element has one; without series or
		// parallel-with-L entries it does nothing on any engine, and the GPU
		// engine creates no extension for it (InitExtensions).
		tag = Engine_GPU_Ext_LumpedRLC::Count(rlc) ? "lumped RLC" : "lumped RLC, no entries";
		return EXT_SUPPORTED;
	}
	if (dynamic_cast<const Operator_Ext_Mur_ABC*>(ext))
	{
		tag = "Mur ABC";
		return EXT_SUPPORTED;
	}
	if (const Operator_Ext_LorentzMaterial* lor = dynamic_cast<const Operator_Ext_LorentzMaterial*>(ext))
	{
		tag = dynamic_cast<const Operator_Ext_ConductingSheet*>(ext) ? "conducting sheet" : "Lorentz/Drude";
		return EXT_SUPPORTED;
	}
	if (dynamic_cast<const Operator_Ext_DebyeMaterial*>(ext))
	{
		tag = "Debye";
		return EXT_SUPPORTED;
	}
	if (const Operator_Ext_Absorbing_BC* abc = dynamic_cast<const Operator_Ext_Absorbing_BC*>(ext))
	{
		if (Engine_GPU_Ext_AbsorbingBC::IsSupportedType(abc))
		{
			tag = "AbsorbingBC";
			return EXT_SUPPORTED;
		}
		tag = "AbsorbingBC (unsupported type)";
		return EXT_UNSUPPORTED;
	}
	if (dynamic_cast<const Operator_Ext_TFSF*>(ext))
	{
		tag = "TFSF";
		return EXT_SUPPORTED;
	}
	if (dynamic_cast<const Operator_Ext_SteadyState*>(ext))
	{
		tag = "steady state";
		return EXT_SUPPORTED;
	}
	if (dynamic_cast<const Operator_Ext_Cylinder*>(ext))
	{
		tag = "cylindrical coordinates";
		return EXT_SUPPORTED;
	}
	tag = "unknown";
	return EXT_UNSUPPORTED;
}

Engine_GPU* Engine_GPU::New(const Operator_Multithread* op, gpu_stream_t shared_stream, int shared_device)
{
	Engine_GPU* e = NULL;
	try
	{
		// Reject an unsupported model before anything is allocated (including
		// inner cylindrical multigrid children).
		std::vector<std::string> unsupported;
		for (const Operator_Multithread* cur = op; cur != NULL;)
		{
			for (size_t n = 0; n < cur->GetNumberOfExtentions(); ++n)
			{
				const Operator_Extension* ext = cur->GetExtension(n);
				std::string tag;
				if (ClassifyExtension(ext, tag) == EXT_UNSUPPORTED)
					unsupported.push_back(ext->GetExtensionName() + " (" + tag + ")");
			}
			const Operator_CylinderMultiGrid* cmg = dynamic_cast<const Operator_CylinderMultiGrid*>(cur);
			cur = cmg ? cmg->GetInnerOperator() : NULL;
		}
		if (!unsupported.empty())
		{
			cerr << "Engine_GPU: Error: not supported by the GPU engine: ";
			for (size_t n = 0; n < unsupported.size(); ++n)
				cerr << (n ? ", " : "") << unsupported[n];
			cerr << "; run this model with a CPU engine (--engine=multithreaded)" << endl;
			return NULL;
		}

		if (shared_stream == NULL)
			gpu_status_clear();	// a failure of an earlier run in this process
		e = new Engine_GPU(op, shared_stream, shared_device);
		std::string err;
		if (!e->Setup(err))
		{
			cerr << "Engine_GPU: Error: " << err << endl;
			delete e;
			return NULL;
		}
		return e;
	}
	catch (std::exception& ex)
	{
		cerr << "Engine_GPU: Error: " << ex.what() << endl;
	}
	catch (...)
	{
		cerr << "Engine_GPU: Error: unknown exception during setup" << endl;
	}
	delete e;
	return NULL;
}

Engine_GPU* Engine_GPU::NewSlab(const Operator_Multithread* op, const SlabConfig& slab, std::string& err)
{
	Engine_GPU* e = new Engine_GPU(op, NULL, -1, &slab);
	if (!e->Setup(err))
	{
		delete e;
		return NULL;
	}
	return e;
}

Engine_GPU::Engine_GPU(const Operator_Multithread* op, gpu_stream_t shared_stream, int shared_device,
					   const SlabConfig* slab)
	: Engine(op)
{
	m_type = UNKNOWN;
	m_Op_MT = op;
	m_Op_CMG = dynamic_cast<const Operator_CylinderMultiGrid*>(op);
	m_cmg_inner = NULL;
	m_cmg = NULL;
	// The processing runs on this thread and reads the fields in float and
	// double as on the CPU engines, whose constructors set FTZ/DAZ here
	// (Engine_sse); so must this one, or host results differ from theirs
	// wherever a value gets subnormal.
	Denormal::Disable();
	m_slab_x0 = 0;
	m_slab_x1 = numLines[0];
	m_slab_left_halo = 0;
	m_slab_right_halo = 0;
	m_slab_x_offset = 0;
	m_is_mgpu_peer = false;
	m_has_slab_cfg = false;
	memset(&m_slab_cfg, 0, sizeof(m_slab_cfg));
	m_halo_stream = 0;
	m_halo_stream_valid = false;
	m_ev_v_ready = NULL;
	m_ev_i_ready = NULL;
	m_ev_v_halo_done = NULL;
	m_ev_i_halo_done = NULL;
	m_mgpu_fused2 = false;
	m_mgpu_stage_phase = 0;
	m_mgpu_i_halo_pending = false;
	m_mgpu_v_halo_pending = false;
	if (slab)
	{
		m_has_slab_cfg = true;
		m_slab_cfg = *slab;
		m_slab_x0 = slab->x0;
		m_slab_x1 = slab->x1;
		m_slab_left_halo = slab->left_halo;
		m_slab_right_halo = slab->right_halo;
		m_slab_x_offset = m_slab_x0 - m_slab_left_halo;
		m_is_mgpu_peer = slab->is_peer;
		m_mgpu_fused2 = slab->fused2;
	}
	m_grid.nx = (m_slab_x1 - m_slab_x0) + m_slab_left_halo + m_slab_right_halo;
	m_grid.ny = numLines[1];
	m_grid.nz = numLines[2];
	m_grid.nzp = gpu_core_padded_nz(numLines[2]);
	m_device = -1;
	m_shared_device = shared_device;
	m_stream = 0;
	m_shared_stream = shared_stream;
	m_stream_valid = false;
	m_owns_stream = (shared_stream == NULL);
	d_volt = NULL;
	d_curr = NULL;
	d_volt_alt = NULL;
	d_curr_alt = NULL;
	m_volt_buf0 = NULL;
	m_curr_buf0 = NULL;
	m_d_ts = NULL;
	m_graph_mode = GRAPH_AUTO;
	m_graph_block = 0;
	m_graph_capturing = false;
	m_graph_ts_offset = 0;
	for (int k = 0; k < 4; ++k)
		d_coeff[k] = NULL;
	for (int h = 0; h < 2; ++h)
	{
		d_cidx[h] = NULL;
		d_ctab[h] = NULL;
		m_coeff_distinct[h] = 0;
	}
	m_coeff = gpu_core_coeff();
	m_coeff_mode = COEFF_AUTO;
	m_fused_mode = FUSED_AUTO;
	m_fused = false;
	m_fused2 = false;
	m_dirty_in_upml = false;
	m_upml_vp = 0;
	m_upml_cp = 0;
	m_dirty_curr = NULL;
	m_vneed1 = NULL;
	m_hneed1 = NULL;
	m_v2 = NULL;
	m_h2 = NULL;
	m_has_ext2 = false;
	m_energy = NULL;
	m_upml = NULL;
	m_last_energy[0] = m_last_energy[1] = 0;
	m_device_bytes = 0;
	m_upload_s = 0;
	m_failed = false;
	m_mirror = MIRROR_FOOTPRINT;
	m_fd_mode = FD_DEVICE;
	for (int f = 0; f < 2; ++f)
	{
		m_mf[f].whole = false;
		m_mf[f].valid_ts = -1;
	}
	m_gather = NULL;
	m_mirror_ev[0] = m_mirror_ev[1] = NULL;
	m_chunk_bytes = 0;
	memset(&m_mstats, 0, sizeof(m_mstats));
	m_miss_warned = false;
	m_mstats_printed = false;
	m_fault_ts = -1;
	m_fault_energy = false;
	m_fault_fd_vram = false;
	m_fault_priority = false;
	m_fault_priority_value = 0;
}

Engine_GPU::~Engine_GPU()
{
	// ~Engine() runs only Engine::Reset(), not this class's.
	PrintMirrorStats();
	FreeDevice();
}

void Engine_GPU::Reset()
{
	PrintMirrorStats();
	FreeDevice();
	for (int f = 0; f < 2; ++f)
	{
		std::vector<unsigned long long>().swap(m_mf[f].bits);
		std::vector<unsigned int>().swap(m_mf[f].list);
		std::vector<unsigned int>().swap(m_mf[f].fresh);
		m_mf[f].whole = false;
		m_mf[f].valid_ts = -1;
	}
	m_last_energy[0] = m_last_energy[1] = 0;
	m_failed = false;
	m_miss_warned = false;
	m_mstats_printed = false;
	memset(&m_mstats, 0, sizeof(m_mstats));
	m_pending.clear();
	m_ss_periods.clear();
	Engine::Reset();
}

void Engine_GPU::DestroyGraphs()
{
	for (size_t i = 0; i < m_graphs.size(); ++i)
		gpu_graph_exec_destroy(m_graphs[i].exec);
	m_graphs.clear();
}

void Engine_GPU::FreeDevice()
{
	for (size_t i = 0; i < m_stage_v.size(); ++i)
		gpu_free_host(m_stage_v[i]);
	for (size_t i = 0; i < m_stage_i.size(); ++i)
		gpu_free_host(m_stage_i[i]);
	for (int b = 0; b < 2; ++b)
	{
		for (size_t i = 0; i < m_stage_lr[b].size(); ++i)
			gpu_free_host(m_stage_lr[b][i]);
		for (size_t i = 0; i < m_stage_rl[b].size(); ++i)
			gpu_free_host(m_stage_rl[b][i]);
		m_stage_lr[b].clear();
		m_stage_rl[b].clear();
	}
	m_mgpu_stage_phase = 0;
	m_stage_v.clear();
	m_stage_i.clear();
	m_upml_halo_pairs.clear();
	m_mgpu_cuts.clear();
	m_peer_p2p.clear();
	for (size_t i = 0; i < m_mgpu_peers.size(); ++i)
		delete m_mgpu_peers[i];
	m_mgpu_peers.clear();
	if (m_cmg_inner)
	{
		delete m_cmg_inner;
		m_cmg_inner = NULL;
	}
	if (m_device < 0)
		return;
	gpu_set_device(m_device);
	gpu_event_destroy(m_ev_v_ready);
	gpu_event_destroy(m_ev_i_ready);
	gpu_event_destroy(m_ev_v_halo_done);
	gpu_event_destroy(m_ev_i_halo_done);
	m_ev_v_ready = m_ev_i_ready = m_ev_v_halo_done = m_ev_i_halo_done = NULL;
	if (m_halo_stream_valid)
		gpu_stream_destroy(m_halo_stream);
	m_halo_stream = 0;
	m_halo_stream_valid = false;
	m_mgpu_i_halo_pending = false;
	m_mgpu_v_halo_pending = false;
	gpu_cmg_destroy(m_cmg);
	m_cmg = NULL;
	DestroyGraphs();
	gpu_free(m_d_ts);
	m_d_ts = NULL;
	m_graph_block = 0;
	m_graph_capturing = false;
	m_graph_ts_offset = 0;
	for (size_t n = 0; n < m_Eng_exts.size(); ++n)
	{
		Engine_GPU_Extension* ext = dynamic_cast<Engine_GPU_Extension*>(m_Eng_exts[n]);
		if (ext)
			ext->FreeDevice();
	}
	gpu_energy_destroy(m_energy);
	m_energy = NULL;
	gpu_upml_destroy(m_upml);
	m_upml = NULL;
	gpu_dirty_curr_destroy(m_dirty_curr);
	m_dirty_curr = NULL;
	gpu_dirty_curr_destroy(m_vneed1);
	gpu_dirty_curr_destroy(m_hneed1);
	gpu_dirty_curr_destroy(m_v2);
	gpu_dirty_curr_destroy(m_h2);
	m_vneed1 = m_hneed1 = m_v2 = m_h2 = NULL;
	m_has_ext2 = false;
	m_vneed1_h.clear();
	m_hneed1_h.clear();
	m_v2_h.clear();
	m_h2_h.clear();
	gpu_gather_destroy(m_gather);
	m_gather = NULL;
	for (int k = 0; k < 2; ++k)
	{
		gpu_event_destroy(m_mirror_ev[k]);
		m_mirror_ev[k] = NULL;
	}
	gpu_free(d_volt);
	gpu_free(d_curr);
	gpu_free(d_volt_alt);
	gpu_free(d_curr_alt);
	d_volt = d_curr = d_volt_alt = d_curr_alt = NULL;
	m_volt_buf0 = m_curr_buf0 = NULL;
	m_fused = false;
	m_fused2 = false;
	m_dirty_in_upml = false;
	m_upml_vp = m_upml_cp = 0;
	std::vector<unsigned int>().swap(m_dirty_ci);
	std::vector<unsigned int>().swap(m_dirty_cj);
	std::vector<unsigned int>().swap(m_dirty_ck);
	for (int k = 0; k < 4; ++k)
	{
		gpu_free(d_coeff[k]);
		d_coeff[k] = NULL;
	}
	for (int h = 0; h < 2; ++h)
	{
		gpu_free(d_cidx[h]);
		gpu_free(d_ctab[h]);
		d_cidx[h] = NULL;
		d_ctab[h] = NULL;
	}
	m_coeff = gpu_core_coeff();
	if (m_stream_valid && m_owns_stream)
		gpu_stream_destroy(m_stream);
	m_stream = 0;
	m_stream_valid = false;
	m_device_bytes = 0;
}

void Engine_GPU::Fail(const std::string& msg) const
{
	if (!m_failed)
		cerr << "Engine_GPU: Error: " << msg << endl;
	m_failed = true;
}

void Engine_GPU::InitExtensions()
{
	// No CPU engine extension is ever created (they would act on the host
	// mirror). Each active operator extension maps to a GPU one; until its
	// device update exists it is recorded as pending.
	m_pending.clear();
	m_ss_periods.clear();
	for (size_t n = 0; n < Op->GetNumberOfExtentions(); ++n)
	{
		Operator_Extension* op_ext = Op->GetExtension(n);
		std::string tag;
		ExtSupport kind = ClassifyExtension(op_ext, tag);
		Engine_GPU_Extension* eng_ext = NULL;
		if (kind == EXT_SUPPORTED)
		{
			if (Operator_Ext_Excitation* exc = dynamic_cast<Operator_Ext_Excitation*>(op_ext))
				eng_ext = new Engine_GPU_Ext_Excitation(exc);
			else if (Operator_Ext_UPML* upml = dynamic_cast<Operator_Ext_UPML*>(op_ext))
				eng_ext = new Engine_GPU_Ext_UPML(upml);
			else if (Operator_Ext_LumpedRLC* rlc = dynamic_cast<Operator_Ext_LumpedRLC*>(op_ext))
			{
				if (Engine_GPU_Ext_LumpedRLC::Count(rlc) > 0)
					eng_ext = new Engine_GPU_Ext_LumpedRLC(rlc);
			}
			else if (Operator_Ext_Mur_ABC* mur = dynamic_cast<Operator_Ext_Mur_ABC*>(op_ext))
				eng_ext = new Engine_GPU_Ext_Mur(mur, m_is_mgpu_peer);
			else if (Operator_Ext_LorentzMaterial* lor = dynamic_cast<Operator_Ext_LorentzMaterial*>(op_ext))
				eng_ext = new Engine_GPU_Ext_Dispersive(lor);	// also the conducting sheet
			else if (Operator_Ext_DebyeMaterial* deb = dynamic_cast<Operator_Ext_DebyeMaterial*>(op_ext))
				eng_ext = new Engine_GPU_Ext_Debye(deb);
			else if (Operator_Ext_Absorbing_BC* abc = dynamic_cast<Operator_Ext_Absorbing_BC*>(op_ext))
				eng_ext = new Engine_GPU_Ext_AbsorbingBC(abc);
			else if (Operator_Ext_TFSF* tfsf = dynamic_cast<Operator_Ext_TFSF*>(op_ext))
				eng_ext = new Engine_GPU_Ext_TFSF(tfsf);
			else if (Operator_Ext_SteadyState* ss = dynamic_cast<Operator_Ext_SteadyState*>(op_ext))
			{
				Engine_GPU_Ext_SteadyState* gss = new Engine_GPU_Ext_SteadyState(ss, m_is_mgpu_peer);
				if (gss->GetPeriodTS() > 0)
					m_ss_periods.push_back(gss->GetPeriodTS());
				eng_ext = gss;
			}
			else if (Operator_Ext_Cylinder* cyl = dynamic_cast<Operator_Ext_Cylinder*>(op_ext))
				eng_ext = new Engine_GPU_Ext_Cylinder(cyl);
		}
		if (eng_ext && m_fault_priority && !dynamic_cast<Engine_GPU_Ext_UPML*>(eng_ext))
			eng_ext->SetPriority(m_fault_priority_value);
		if (eng_ext)
		{
			eng_ext->SetEngine(this);
			m_Eng_exts.push_back(eng_ext);
		}
		else if (kind == EXT_PENDING && std::find(m_pending.begin(), m_pending.end(), tag) == m_pending.end())
			m_pending.push_back(tag);
	}
}

bool Engine_GPU::IsSteadyStateEval(unsigned int ts) const
{
	for (size_t i = 0; i < m_ss_periods.size(); ++i)
	{
		const unsigned int p = m_ss_periods[i];
		if (p > 0 && ts >= 2 * p && (ts % p == 0))
			return true;
	}
	return false;
}

bool Engine_GPU::ReadEnvironment(std::string& err)
{
	// OPENEMS_GPU_MIRROR: how the host mirror is refreshed (see MirrorMode).
	const char* mirror = getenv("OPENEMS_GPU_MIRROR");
	m_mirror = MIRROR_FOOTPRINT;
	if (mirror && std::string(mirror) == "full")
		m_mirror = MIRROR_FULL;
	else if (mirror && *mirror && std::string(mirror) != "footprint")
	{
		err = std::string("OPENEMS_GPU_MIRROR=") + mirror + ": expected 'footprint' (the default) or 'full'";
		return false;
	}

	// OPENEMS_GPU_FD: where the E/H frequency-domain dumps accumulate.
	const char* fd = getenv("OPENEMS_GPU_FD");
	m_fd_mode = FD_DEVICE;
	if (fd && std::string(fd) == "host")
		m_fd_mode = FD_HOST;
	else if (fd && *fd && std::string(fd) != "device")
	{
		err = std::string("OPENEMS_GPU_FD=") + fd + ": expected 'device' (the default) or 'host'";
		return false;
	}

	// OPENEMS_GPU_COEFF: how the core coefficients are kept (see CoeffMode).
	const char* coeff = getenv("OPENEMS_GPU_COEFF");
	m_coeff_mode = COEFF_AUTO;
	if (coeff && std::string(coeff) == "arrays")
		m_coeff_mode = COEFF_ARRAYS;
	else if (coeff && std::string(coeff) == "compressed")
		m_coeff_mode = COEFF_COMPRESSED;
	else if (coeff && *coeff && std::string(coeff) != "auto")
	{
		err = std::string("OPENEMS_GPU_COEFF=") + coeff + ": expected 'auto' (the default), 'arrays' or 'compressed'";
		return false;
	}

	// OPENEMS_GPU_FUSED: fused E+H stepping vs split UpdateVoltages/UpdateCurrents.
	const char* fused = getenv("OPENEMS_GPU_FUSED");
	m_fused_mode = FUSED_AUTO;
	if (fused && std::string(fused) == "on")
		m_fused_mode = FUSED_ON;
	else if (fused && std::string(fused) == "1")
		m_fused_mode = FUSED_ONE;
	else if (fused && std::string(fused) == "off")
		m_fused_mode = FUSED_OFF;
	else if (fused && *fused && std::string(fused) != "auto")
	{
		err = std::string("OPENEMS_GPU_FUSED=") + fused + ": expected 'auto' (the default), 'on', '1' or 'off'";
		return false;
	}

	// OPENEMS_GPU_GRAPH: HIP/CUDA graph capture for the FDTD time loop.
	const char* graph = getenv("OPENEMS_GPU_GRAPH");
	m_graph_mode = GRAPH_AUTO;
	if (graph && std::string(graph) == "on")
		m_graph_mode = GRAPH_ON;
	else if (graph && std::string(graph) == "off")
		m_graph_mode = GRAPH_OFF;
	else if (graph && *graph && std::string(graph) != "auto")
	{
		err = std::string("OPENEMS_GPU_GRAPH=") + graph + ": expected 'auto' (the default), 'on' or 'off'";
		return false;
	}

	// OPENEMS_GPU_FAULT=1: test hook, a device error at timestep 100
	// (OPENEMS_GPU_FAULT_STEP moves it). OPENEMS_GPU_FAULT=energy: the
	// first energy reduction for the end criteria fails instead.
	// OPENEMS_GPU_FAULT=fd-vram: the frequency-domain dumps find no free
	// device memory and accumulate on the host.
	// OPENEMS_GPU_FAULT=priority:P: the GPU extensions other than the UPML
	// get priority P, e.g. above ENG_EXT_PRIO_UPML (1e6) to see the UPML
	// order check refuse the model.
	m_fault_ts = -1;
	m_fault_energy = false;
	m_fault_fd_vram = false;
	m_fault_priority = false;
	const char* fault = m_is_mgpu_peer ? NULL : getenv("OPENEMS_GPU_FAULT");
	if (fault && *fault && std::string(fault) == "energy")
	{
		m_fault_energy = true;
		cerr << "Engine_GPU: Warning: OPENEMS_GPU_FAULT=energy is set, the first energy reduction will fail" << endl;
	}
	else if (fault && std::string(fault) == "fd-vram")
	{
		m_fault_fd_vram = true;
		cerr << "Engine_GPU: Warning: OPENEMS_GPU_FAULT=fd-vram is set, the frequency-domain dumps see no free "
			 << "device memory" << endl;
	}
	else if (fault && std::string(fault).compare(0, 9, "priority:") == 0)
	{
		char* end = NULL;
		long p = strtol(fault + 9, &end, 10);
		if (end == fault + 9 || *end || p < -2000000000L || p > 2000000000L)
		{
			err = std::string("OPENEMS_GPU_FAULT=") + fault + ": expected priority:<integer>";
			return false;
		}
		m_fault_priority = true;
		m_fault_priority_value = (int)p;
		cerr << "Engine_GPU: Warning: OPENEMS_GPU_FAULT is set, every extension but the UPML gets priority " << p
			 << endl;
	}
	else if (fault && *fault && std::string(fault) != "0")
	{
		if (std::string(fault) != "1")
		{
			err = std::string("OPENEMS_GPU_FAULT=") + fault + ": expected 0, 1, energy, fd-vram or priority:<integer>";
			return false;
		}
		m_fault_ts = 100;
		const char* step = getenv("OPENEMS_GPU_FAULT_STEP");
		if (step && *step)
		{
			char* end = NULL;
			long long ts = strtoll(step, &end, 10);
			if (*end || ts < 0)
			{
				err = std::string("OPENEMS_GPU_FAULT_STEP=") + step + ": expected a timestep";
				return false;
			}
			m_fault_ts = ts;
		}
		cerr << "Engine_GPU: Warning: OPENEMS_GPU_FAULT is set, a device error will be injected at timestep "
			 << m_fault_ts << endl;
	}
	return true;
}

bool Engine_GPU::Setup(std::string& err)
{
	if (!ReadEnvironment(err))
		return false;

	// Host mirror (zeroed), InitExtensions, priority sort.
	// Multi-GPU peer ranks skip allocating a duplicate host mirror.
	if (!m_is_mgpu_peer)
		Engine::Init();
	else
	{
		numTS = 0;
		InitExtensions();
		SortExtensionByPriority();
	}
	if (!Engine_GPU_Ext_UPML::CheckOrder(m_Eng_exts, err))
		return false;

	if (m_grid.nx >= 65536 || m_grid.ny == 0 || m_grid.nz == 0)
	{
		err = "grid shape not supported by the GPU kernels (needs fewer than 65536 x-lines)";
		return false;
	}
	std::vector<int> mgpu_chosen;
	std::vector<gpu_device_info> mgpu_devs;
	if (!SetupDevice(err, &mgpu_chosen, &mgpu_devs) || !UploadCoefficients(err) || !UploadExtensions(err)
		|| !SetupMirror(err) || !SetupCMG(err))
		return false;

	const unsigned int global_energy_end = numLines[0] > 0 ? (numLines[0] - 1) : 0;
	const unsigned int owned_energy_end = std::min(m_slab_x1, global_energy_end);
	const unsigned int e_begin = m_slab_left_halo;
	const unsigned int e_end = (owned_energy_end > m_slab_x0) ? (e_begin + (owned_energy_end - m_slab_x0)) : e_begin;
	m_energy = gpu_energy_create_range(m_grid, e_begin, e_end);
	if (!m_energy)
	{
		err = std::string("allocating the energy reduction buffers failed: ") + gpu_status_message();
		return false;
	}
	m_device_bytes += gpu_energy_device_bytes(m_energy);

	// Fields start at zero, padding included.
	size_t bytes = gpu_core_array_size(m_grid) * sizeof(float);
	if (!gpu_memset(d_volt, 0, bytes, m_stream) || !gpu_memset(d_curr, 0, bytes, m_stream)
		|| (m_fused && (!gpu_memset(d_volt_alt, 0, bytes, m_stream) || !gpu_memset(d_curr_alt, 0, bytes, m_stream)))
		|| !gpu_stream_sync(m_stream))
	{
		err = std::string("clearing the device fields failed: ") + gpu_status_message();
		return false;
	}
	if (mgpu_chosen.size() > 1 && !SetupMultiGPU(mgpu_chosen, mgpu_devs, err))
		return false;
	if (g_settings.GetVerboseLevel() > 0 && !m_is_mgpu_peer)
	{
		std::ostringstream msg;	// leaves cout's format alone
		const size_t core = (m_fused ? 4 : 2) * bytes + CoeffBytes();
		msg << "GPU engine: device memory: " << std::fixed << std::setprecision(1) << m_device_bytes / 1048576.0
			<< " MiB held by the engine (fields and coefficients " << core / 1048576.0
			<< " MiB, rows of " << m_grid.nzp << " values for " << m_grid.nz
			<< " z lines); frequency-domain dumps report their own";
		cout << msg.str() << endl;
	}
	return true;
}

bool Engine_GPU::SetupDevice(std::string& err, std::vector<int>* mgpu_chosen,
							 std::vector<gpu_device_info>* mgpu_devs)
{
	int dev = m_shared_device;
	gpu_device_info info;
	memset(&info, 0, sizeof(info));
	bool fallback = false;
	bool mgpu_mode = m_has_slab_cfg;
	if (m_shared_stream != NULL && dev >= 0)
	{
		if (!gpu_device_query(dev, &info))
		{
			err = std::string("cannot query shared GPU device: ") + gpu_status_message();
			return false;
		}
		m_device = dev;
	}
	else if (m_has_slab_cfg)
	{
		dev = m_slab_cfg.device;
		if (!gpu_device_query(dev, &info))
		{
			err = std::string("cannot query GPU device ") + std::to_string(dev) + ": " + gpu_status_message();
			return false;
		}
		m_device = dev;
	}
	else
	{
		std::string want = "auto";
		try
		{
			const boost::program_options::variable_value& v = g_settings.getOption("gpu-device");
			if (!v.empty())
				want = v.as<std::string>();
		}
		catch (...)
		{
		}

		std::vector<int> chosen;
		std::vector<gpu_device_info> devs;
		if (!gpu_select_devices(want, chosen, devs, err, &fallback))
			return false;
		if (chosen.size() > 1)
		{
			if (dynamic_cast<const Operator_Cylinder*>(m_Op_MT) != NULL)
			{
				err = "multi-GPU domain decomposition is only supported for Cartesian grids; select a single device "
					  "with --gpu-device=N";
				return false;
			}
			const size_t max_ranks = numLines[0] / 4;
			if (max_ranks < chosen.size())
			{
				const size_t keep = max_ranks >= 1 ? max_ranks : 1;
				cerr << "Engine_GPU: Warning: grid has only " << numLines[0] << " x-lines; using " << keep << " of "
					 << chosen.size() << " requested GPUs" << endl;
				chosen.resize(keep);
			}
		}
		if (chosen.size() > 1)
		{
			mgpu_mode = true;
			const size_t D = chosen.size();
			m_mgpu_cuts.resize(D + 1);
			m_mgpu_cuts[0] = 0;
			m_mgpu_cuts[D] = numLines[0];
			for (size_t r = 1; r < D; ++r)
				m_mgpu_cuts[r] = (unsigned int)((size_t)numLines[0] * r / D);

			// Check if 2-step temporally blocked fused stepping can run on all
			// ranks (needs 2-plane halos and interior cuts with a 4-cell margin
			// from all non-UPML extension cells so causal light cones stay local).
			bool try_mgpu_f2 = (m_fused_mode != FUSED_OFF && m_fused_mode != FUSED_ONE && m_pending.empty()
								&& numLines[0] >= 12 * D);
			if (try_mgpu_f2)
			{
				std::vector<Engine_GPU_Extension::VoltEdge> ge, gce, gvr, gcr;
				for (size_t n = 0; try_mgpu_f2 && n < m_Eng_exts.size(); ++n)
				{
					const Engine_GPU_Extension* ext = dynamic_cast<const Engine_GPU_Extension*>(m_Eng_exts[n]);
					if (!ext || !ext->CollectVoltEdges(ge) || !ext->CollectCurrEdges(gce)
						|| !ext->CollectVoltReadEdges(gvr) || !ext->CollectCurrReadEdges(gcr))
						try_mgpu_f2 = false;
				}
				if (try_mgpu_f2)
				{
					std::vector<unsigned char> ext_x(numLines[0], 0);
					auto mark = [&](const std::vector<Engine_GPU_Extension::VoltEdge>& v) {
						for (size_t i = 0; i < v.size(); ++i)
							if (v[i].x < numLines[0])
								ext_x[v[i].x] = 1;
					};
					mark(ge);
					mark(gce);
					mark(gvr);
					mark(gcr);
					std::vector<unsigned int> adj_cuts = m_mgpu_cuts;
					for (size_t r = 1; try_mgpu_f2 && r < D; ++r)
					{
						const int target = (int)m_mgpu_cuts[r];
						const int lo_lim = (int)adj_cuts[r - 1] + 6;
						const int hi_lim = (int)numLines[0] - (int)(D - r) * 6;
						int found = -1;
						for (int d = 0; d <= 24 && found < 0; ++d)
						{
							for (int sgn = 0; sgn < (d == 0 ? 1 : 2) && found < 0; ++sgn)
							{
								const int cx = target + (sgn == 0 ? d : -d);
								if (cx < lo_lim || cx > hi_lim)
									continue;
								bool clean = true;
								for (int dx = -4; dx <= 3; ++dx)
									if (cx + dx >= 0 && cx + dx < (int)numLines[0] && ext_x[cx + dx])
									{
										clean = false;
										break;
									}
								if (clean)
									found = cx;
							}
						}
						if (found < 0)
							try_mgpu_f2 = false;
						else
							adj_cuts[r] = (unsigned int)found;
					}
					if (try_mgpu_f2)
					{
						// Also check global working-set cutoff in FUSED_AUTO so small grids
						// (like 60^3 pml_box) stay in split mode without needing to re-compress.
						const size_t max_slab_nx = (numLines[0] / D) + 28;
						const size_t est_cells = max_slab_nx * (size_t)numLines[1] * numLines[2];
						const size_t est_arr = 3 * est_cells * sizeof(float);
						const size_t llc_b = devs[chosen[0]].llc_bytes > 0 ? devs[chosen[0]].llc_bytes : ((size_t)32 << 20);
						const bool has_upml = !Engine_GPU_Ext_UPML::Slabs(m_Eng_exts).empty();
						if (m_fused_mode == FUSED_AUTO)
						{
							const bool big_enough = has_upml ? (2 * est_arr + est_cells * 4 > llc_b)
															 : (est_cells >= (size_t)500000);
							if (!big_enough)
								try_mgpu_f2 = false;
						}
					}
					if (try_mgpu_f2)
					{
						m_mgpu_cuts.swap(adj_cuts);
						m_mgpu_fused2 = true;
					}
				}
			}

			m_slab_x0 = m_mgpu_cuts[0];
			m_slab_x1 = m_mgpu_cuts[1];
			m_slab_left_halo = 0;
			m_slab_right_halo = m_mgpu_fused2 ? 2u : 1u;
			m_slab_x_offset = 0;
			m_grid.nx = (m_slab_x1 - m_slab_x0) + m_slab_right_halo;
			if (mgpu_chosen)
				*mgpu_chosen = chosen;
			if (mgpu_devs)
				*mgpu_devs = devs;
		}
		dev = chosen[0];
		if (!gpu_set_device(dev))
		{
			err = std::string("cannot use GPU device: ") + gpu_status_message();
			return false;
		}
		m_device = dev;
		info = devs[dev];
	}
	size_t free_b = 0, total_b = 0;
	if (!gpu_mem_info(&free_b, &total_b))
	{
		err = std::string("cannot query device memory: ") + gpu_status_message();
		return false;
	}

	if (m_shared_stream == NULL && !m_is_mgpu_peer)
	{
		cout << "Create FDTD engine (GPU: " << gpu_backend_info() << ", device " << dev << ": " << info.name
			 << " " << info.arch << ", pci " << gpu_pci_addr(info) << ", " << gib(free_b) << " free)" << endl;
		if (fallback)
			cerr << "Engine_GPU: Warning: every GPU drives a display; using device 0 (choose one with --gpu-device)" << endl;
	}

	// The core kernels' launch shape follows this device's architecture
	// (or OPENEMS_GPU_CORE_LAUNCH); resolve it again for this device.
	gpu_core_reset_launch();
	gpu_core_get_launch(NULL);

	size_t array_bytes = gpu_core_array_size(m_grid) * sizeof(float);
	// Compress the coefficients on the host first: the device memory
	// needed depends on it.
	bool compress = false;
	double compress_s = 0;
	if (m_coeff_mode != COEFF_ARRAYS)
	{
		auto t0 = std::chrono::steady_clock::now();
		const size_t max_rows = m_coeff_mode == COEFF_AUTO ? CoeffMaxRows() : (size_t)0xffffffffu;
		compress = Operator_GPU::CompressOperatorCoefficients(m_Op_MT, m_ctab_rows, m_ctab_idx, m_grid.nzp, max_rows,
															  m_coeff_distinct, m_slab_x_offset, m_grid.nx);
		compress_s = seconds_since(t0);
		if (!compress && m_coeff_mode == COEFF_COMPRESSED)
		{
			err = "OPENEMS_GPU_COEFF=compressed: the operator has no compressed store to build the tables from";
			return false;
		}
	}
	for (int h = 0; h < 2; ++h)
	{
		m_coeff.rows[h] = compress ? (unsigned)(m_ctab_rows[h].size() / 6) : 0;
		m_coeff.idx16[h] = compress && m_coeff.rows[h] <= 65536u;
	}
	const size_t coeff_bytes = CoeffBytes();
	if (g_settings.GetVerboseLevel() > 0 && !m_is_mgpu_peer)
	{
		if (compress)
			cout << "GPU engine: coefficients compressed: " << m_coeff.rows[0] << " + " << m_coeff.rows[1]
				 << " distinct sets (voltage + current), " << (m_coeff.idx16[0] ? 16 : 32) << "/"
				 << (m_coeff.idx16[1] ? 16 : 32) << "-bit indices, " << gib(coeff_bytes) << " instead of "
				 << gib(4 * array_bytes) << " (" << compress_s << " s)" << endl;
		else if (m_coeff_mode == COEFF_ARRAYS)
			cout << "GPU engine: coefficients as arrays (OPENEMS_GPU_COEFF=arrays)" << endl;
		else
			cout << "GPU engine: coefficients as arrays: more than " << CoeffMaxRows() << " distinct sets in a "
				 << "half step (" << m_coeff_distinct[0] << " voltage, " << m_coeff_distinct[1] << " current sets "
				 << "when counting stopped; " << compress_s << " s)" << endl;
	}
	const unsigned int upml_x0 = m_mgpu_fused2 ? m_slab_x_offset : m_slab_x0;
	const unsigned int upml_x1 = m_mgpu_fused2 ? (m_slab_x_offset + m_grid.nx) : m_slab_x1;
	std::vector<gpu_upml_slab> slabs =
		Engine_GPU_Ext_UPML::Slabs(m_Eng_exts, upml_x0, mgpu_mode ? upml_x1 : 0u, m_slab_x_offset);
	size_t upml_need = gpu_upml_bytes_needed((unsigned)slabs.size(), slabs.data());
	size_t ext_need = 0;
	bool overflow = false;
	for (size_t n = 0; !overflow && n < m_Eng_exts.size(); ++n)
		if (const Engine_GPU_Extension* ext = dynamic_cast<const Engine_GPU_Extension*>(m_Eng_exts[n]))
		{
			const size_t eb = ext->GetDeviceBytesNeeded();
			if (eb > std::numeric_limits<size_t>::max() - ext_need)
				overflow = true;
			else
				ext_need += eb;
		}

	// Decide whether to use fused E+H stepping (needs ping-pong field buffers,
	// double-buffered UPML volt flux, and dirty H-cell patching after
	// Apply2Voltages).
	m_fused = false;
	m_fused2 = false;
	m_dirty_in_upml = false;
	m_dirty_ci.clear();
	m_dirty_cj.clear();
	m_dirty_ck.clear();
	const bool allow_fused = (!mgpu_mode || m_mgpu_fused2) && m_fused_mode != FUSED_OFF && m_pending.empty();
	if (!overflow && allow_fused)
	{
		bool can_fuse = true;
		std::vector<Engine_GPU_Extension::VoltEdge> edges;
		for (size_t n = 0; can_fuse && n < m_Eng_exts.size(); ++n)
		{
			const Engine_GPU_Extension* ext = dynamic_cast<const Engine_GPU_Extension*>(m_Eng_exts[n]);
			if (!ext || !ext->CollectVoltEdges(edges))
				can_fuse = false;
		}
		if (mgpu_mode && can_fuse)
		{
			std::vector<Engine_GPU_Extension::VoltEdge> local_edges;
			local_edges.reserve(edges.size());
			for (size_t e = 0; e < edges.size(); ++e)
				if (OwnsGlobalX(edges[e].x))
				{
					Engine_GPU_Extension::VoltEdge le = edges[e];
					le.x = GlobalToLocalX(le.x);
					local_edges.push_back(le);
				}
			edges.swap(local_edges);
		}
		if (!can_fuse && m_fused_mode == FUSED_ON)
		{
			err = "OPENEMS_GPU_FUSED=on: one or more extensions are not compatible with fused E+H stepping";
			return false;
		}
		if (can_fuse)
		{
			const size_t ny_s = m_grid.ny, nz_s = m_grid.nz;
			const size_t cells = (size_t)m_grid.nx * ny_s * nz_s;
			std::vector<unsigned long long> keys;
			keys.reserve(edges.size() * 3);
			auto add_h = [&](unsigned int hi, unsigned int hj, unsigned int hk) {
				// Non-core H-cells (i == nx-1 or j == ny-1) never read volt.
				if (hi + 1 < m_grid.nx && hj + 1 < m_grid.ny && hk < m_grid.nz)
					keys.push_back(((unsigned long long)hi * ny_s + hj) * nz_s + hk);
			};
			for (size_t e = 0; e < edges.size(); ++e)
			{
				const unsigned int d = edges[e].dir;
				const unsigned int x = edges[e].x, y = edges[e].y, z = edges[e].z;
				add_h(x, y, z);
				if (d == 0)
				{
					if (y > 0)
						add_h(x, y - 1, z);
					if (z > 0)
						add_h(x, y, z - 1);
				}
				else if (d == 1)
				{
					if (x > 0)
						add_h(x - 1, y, z);
					if (z > 0)
						add_h(x, y, z - 1);
				}
				else
				{
					if (x > 0)
						add_h(x - 1, y, z);
					if (y > 0)
						add_h(x, y - 1, z);
				}
			}
			std::sort(keys.begin(), keys.end());
			keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

			bool dirty_upml = false;
			const size_t upml_need_split = upml_need;
			const size_t llc_bytes = info.llc_bytes > 0 ? info.llc_bytes : ((size_t)32 << 20);
			const size_t split_ws = 2 * array_bytes + coeff_bytes
									+ (upml_need_split == std::numeric_limits<size_t>::max() ? 0 : upml_need_split);
			const bool size_auto_ok = slabs.empty() ? (cells >= (size_t)500000) : (split_ws > llc_bytes);
			const bool count_ok = keys.size() <= std::numeric_limits<unsigned int>::max();
			const bool auto_ok = count_ok && size_auto_ok
								 && (!compress || (m_coeff.rows[0] <= 524288u && m_coeff.rows[1] <= 524288u))
								 && (keys.size() <= cells / 10);
			if ((m_fused_mode == FUSED_ON || m_fused_mode == FUSED_ONE || (m_is_mgpu_peer && m_mgpu_fused2))
					? count_ok
					: auto_ok)
			{
				for (size_t q = 0; !dirty_upml && q < keys.size(); ++q)
				{
					const unsigned long long k = keys[q];
					const unsigned int hk = (unsigned int)(k % nz_s);
					const unsigned long long xy = k / nz_s;
					const unsigned int hj = (unsigned int)(xy % ny_s);
					const unsigned int hi = (unsigned int)(xy / ny_s);
					for (size_t s = 0; s < slabs.size(); ++s)
						if (hi >= slabs[s].start[0] && hi < slabs[s].start[0] + slabs[s].num[0]
							&& hj >= slabs[s].start[1] && hj < slabs[s].start[1] + slabs[s].num[1]
							&& hk >= slabs[s].start[2] && hk < slabs[s].start[2] + slabs[s].num[2])
						{
							dirty_upml = true;
							break;
						}
				}
				size_t extra_upml = 0;
				if (!slabs.empty())
				{
					size_t flux_bytes = 0;
					for (size_t s = 0; s < slabs.size(); ++s)
						flux_bytes += (size_t)3 * slabs[s].num[0] * slabs[s].num[1] * slabs[s].num[2] * sizeof(float);
					extra_upml = (dirty_upml ? 2 : 1) * flux_bytes;
				}
				const size_t upml_need_fused =
					(upml_need == std::numeric_limits<size_t>::max()
					 || extra_upml > std::numeric_limits<size_t>::max() - upml_need)
						? std::numeric_limits<size_t>::max()
						: upml_need + extra_upml;
				const size_t dirty_bytes = keys.size() * 3 * sizeof(unsigned int);
				size_t need_f = 4 * array_bytes + coeff_bytes + ext_need + dirty_bytes;
				const bool f_ov = (upml_need_fused == std::numeric_limits<size_t>::max())
								  || (upml_need_fused > std::numeric_limits<size_t>::max() - need_f);
				if (!f_ov)
					need_f += upml_need_fused;
				// In auto mode leave an extra 512 MiB of headroom so fused
				// ping-pong buffers never push FD dumps onto the host.
				const size_t reserve = GPU_VRAM_RESERVE + (m_fused_mode == FUSED_AUTO ? ((size_t)512 << 20) : 0);
				if (!f_ov && free_b > reserve && need_f <= free_b - reserve)
				{
					m_fused = true;
					m_dirty_in_upml = dirty_upml;
					upml_need = upml_need_fused;
					m_dirty_ci.resize(keys.size());
					m_dirty_cj.resize(keys.size());
					m_dirty_ck.resize(keys.size());
					for (size_t q = 0; q < keys.size(); ++q)
					{
						const unsigned long long k = keys[q];
						m_dirty_ck[q] = (unsigned int)(k % nz_s);
						const unsigned long long xy = k / nz_s;
						m_dirty_cj[q] = (unsigned int)(xy % ny_s);
						m_dirty_ci[q] = (unsigned int)(xy / ny_s);
					}

					// Try upgrading to 2-step temporal blocking (T=2) with exact
					// causal light-cone replay when the light cone is small and
					// disjoint from UPML slabs.
					if (m_fused_mode != FUSED_ONE)
					{
						bool can_f2 = true;
						std::vector<Engine_GPU_Extension::VoltEdge> cedges;
						std::vector<Engine_GPU_Extension::VoltEdge> vread_edges;
						std::vector<Engine_GPU_Extension::VoltEdge> cread_edges;
						for (size_t n = 0; can_f2 && n < m_Eng_exts.size(); ++n)
						{
							const Engine_GPU_Extension* ext = dynamic_cast<const Engine_GPU_Extension*>(m_Eng_exts[n]);
							if (!ext || !ext->CollectCurrEdges(cedges) || !ext->CollectVoltReadEdges(vread_edges)
								|| !ext->CollectCurrReadEdges(cread_edges))
								can_f2 = false;
						}
						if (mgpu_mode && can_f2)
						{
							auto filter_shift = [&](std::vector<Engine_GPU_Extension::VoltEdge>& v) {
								std::vector<Engine_GPU_Extension::VoltEdge> out;
								out.reserve(v.size());
								for (size_t i = 0; i < v.size(); ++i)
									if (OwnsGlobalX(v[i].x))
									{
										Engine_GPU_Extension::VoltEdge le = v[i];
										le.x = GlobalToLocalX(le.x);
										out.push_back(le);
									}
								v.swap(out);
							};
							filter_shift(cedges);
							filter_shift(vread_edges);
							filter_shift(cread_edges);
						}
						if (can_f2)
						{
							auto pack_key = [&](unsigned int hi, unsigned int hj, unsigned int hk) -> unsigned long long {
								return ((unsigned long long)hi * ny_s + hj) * nz_s + hk;
							};
							auto dedup = [](std::vector<unsigned long long>& v) {
								std::sort(v.begin(), v.end());
								v.erase(std::unique(v.begin(), v.end()), v.end());
							};
							auto in_any_slab = [&](const std::vector<unsigned long long>& v) -> bool {
								if (slabs.empty())
									return false;
								for (size_t q = 0; q < v.size(); ++q)
								{
									const unsigned long long kk = v[q];
									const unsigned int hk = (unsigned int)(kk % nz_s);
									const unsigned long long xy = kk / nz_s;
									const unsigned int hj = (unsigned int)(xy % ny_s);
									const unsigned int hi = (unsigned int)(xy / ny_s);
									for (size_t s = 0; s < slabs.size(); ++s)
										if (hi >= slabs[s].start[0] && hi < slabs[s].start[0] + slabs[s].num[0]
											&& hj >= slabs[s].start[1] && hj < slabs[s].start[1] + slabs[s].num[1]
											&& hk >= slabs[s].start[2] && hk < slabs[s].start[2] + slabs[s].num[2])
											return true;
								}
								return false;
							};

							std::vector<unsigned long long> h1_keys = keys;
							for (size_t e = 0; e < cedges.size(); ++e)
								h1_keys.push_back(pack_key(cedges[e].x, cedges[e].y, cedges[e].z));
							dedup(h1_keys);

							std::vector<unsigned long long> v2_keys;
							v2_keys.reserve(edges.size() + h1_keys.size() * 4);
							for (size_t e = 0; e < edges.size(); ++e)
								v2_keys.push_back(pack_key(edges[e].x, edges[e].y, edges[e].z));
							for (size_t q = 0; q < h1_keys.size(); ++q)
							{
								const unsigned long long kk = h1_keys[q];
								const unsigned int hk = (unsigned int)(kk % nz_s);
								const unsigned long long xy = kk / nz_s;
								const unsigned int hj = (unsigned int)(xy % ny_s);
								const unsigned int hi = (unsigned int)(xy / ny_s);
								v2_keys.push_back(pack_key(hi, hj, hk));
								if (hi + 1 < m_grid.nx)
									v2_keys.push_back(pack_key(hi + 1, hj, hk));
								if (hj + 1 < m_grid.ny)
									v2_keys.push_back(pack_key(hi, hj + 1, hk));
								if (hk + 1 < m_grid.nz)
									v2_keys.push_back(pack_key(hi, hj, hk + 1));
							}
							dedup(v2_keys);

							std::vector<unsigned long long> h2_keys = h1_keys;
							std::vector<unsigned long long> hneed1_keys = h1_keys;
							h2_keys.reserve(h1_keys.size() + v2_keys.size() * 4);
							hneed1_keys.reserve(h1_keys.size() + cread_edges.size() + v2_keys.size() * 4);
							for (size_t e = 0; e < cread_edges.size(); ++e)
								hneed1_keys.push_back(pack_key(cread_edges[e].x, cread_edges[e].y, cread_edges[e].z));
							for (size_t q = 0; q < v2_keys.size(); ++q)
							{
								const unsigned long long kk = v2_keys[q];
								const unsigned int vk = (unsigned int)(kk % nz_s);
								const unsigned long long xy = kk / nz_s;
								const unsigned int vj = (unsigned int)(xy % ny_s);
								const unsigned int vi = (unsigned int)(xy / ny_s);
								auto push_h = [&](unsigned int hi, unsigned int hj, unsigned int hk) {
									const unsigned long long k2 = pack_key(hi, hj, hk);
									hneed1_keys.push_back(k2);
									if (hi + 1 < m_grid.nx && hj + 1 < m_grid.ny)
										h2_keys.push_back(k2);
								};
								push_h(vi, vj, vk);
								if (vi > 0)
									push_h(vi - 1, vj, vk);
								if (vj > 0)
									push_h(vi, vj - 1, vk);
								if (vk > 0)
									push_h(vi, vj, vk - 1);
							}
							dedup(h2_keys);
							dedup(hneed1_keys);

							std::vector<unsigned long long> vneed1_keys = v2_keys;
							vneed1_keys.reserve(v2_keys.size() + vread_edges.size() + hneed1_keys.size() * 4);
							for (size_t e = 0; e < vread_edges.size(); ++e)
								vneed1_keys.push_back(pack_key(vread_edges[e].x, vread_edges[e].y, vread_edges[e].z));
							for (size_t q = 0; q < hneed1_keys.size(); ++q)
							{
								const unsigned long long kk = hneed1_keys[q];
								const unsigned int hk = (unsigned int)(kk % nz_s);
								const unsigned long long xy = kk / nz_s;
								const unsigned int hj = (unsigned int)(xy % ny_s);
								const unsigned int hi = (unsigned int)(xy / ny_s);
								vneed1_keys.push_back(pack_key(hi, hj, hk));
								if (hi + 1 < m_grid.nx)
									vneed1_keys.push_back(pack_key(hi + 1, hj, hk));
								if (hj + 1 < m_grid.ny)
									vneed1_keys.push_back(pack_key(hi, hj + 1, hk));
								if (hk + 1 < m_grid.nz)
									vneed1_keys.push_back(pack_key(hi, hj, hk + 1));
							}
							dedup(vneed1_keys);

							const size_t lim = cells / 10;
							const bool cone_ok = vneed1_keys.size() <= lim && hneed1_keys.size() <= lim
												 && vneed1_keys.size() <= std::numeric_limits<unsigned int>::max()
												 && hneed1_keys.size() <= std::numeric_limits<unsigned int>::max()
												 && !in_any_slab(vneed1_keys) && !in_any_slab(hneed1_keys);
							if (cone_ok)
							{
								size_t extra_curr_flux = 0;
								if (!slabs.empty() && !dirty_upml)
									for (size_t s = 0; s < slabs.size(); ++s)
										extra_curr_flux += (size_t)3 * slabs[s].num[0] * slabs[s].num[1]
														   * slabs[s].num[2] * sizeof(float);
								const size_t cone_bytes =
									(vneed1_keys.size() + hneed1_keys.size() + v2_keys.size() + h2_keys.size()) * 3
									* sizeof(unsigned int);
								const size_t extra_f2 = extra_curr_flux + cone_bytes;
								if (extra_f2 <= std::numeric_limits<size_t>::max() - need_f
									&& need_f + extra_f2 <= free_b - reserve)
								{
									m_fused2 = true;
									m_has_ext2 = !edges.empty() || !cedges.empty() || !vread_edges.empty()
												 || !cread_edges.empty();
									upml_need += extra_curr_flux;
									auto unpack = [&](const std::vector<unsigned long long>& src, DirtyHostList& dst) {
										dst.ci.resize(src.size());
										dst.cj.resize(src.size());
										dst.ck.resize(src.size());
										for (size_t q = 0; q < src.size(); ++q)
										{
											const unsigned long long kk = src[q];
											dst.ck[q] = (unsigned int)(kk % nz_s);
											const unsigned long long xy = kk / nz_s;
											dst.cj[q] = (unsigned int)(xy % ny_s);
											dst.ci[q] = (unsigned int)(xy / ny_s);
										}
									};
									unpack(vneed1_keys, m_vneed1_h);
									unpack(hneed1_keys, m_hneed1_h);
									unpack(v2_keys, m_v2_h);
									unpack(h2_keys, m_h2_h);
								}
							}
						}
					}
					// When the split working set is near or inside the device's
					// last-level cache, 1-step fused E+H has higher launch/buffer
					// overhead than split stepping; only keep fused in auto mode
					// there if 2-step temporal blocking activated.
					if (m_fused_mode == FUSED_AUTO && !m_fused2 && split_ws <= llc_bytes + llc_bytes / 3)
					{
						m_fused = false;
						m_dirty_in_upml = false;
						upml_need = upml_need_split;
						m_dirty_ci.clear();
						m_dirty_cj.clear();
						m_dirty_ck.clear();
					}
					// In multi-GPU mode we only use fused when 2-step temporal blocking activated.
					if (mgpu_mode && !m_fused2)
					{
						m_fused = false;
						m_dirty_in_upml = false;
						upml_need = upml_need_split;
						m_dirty_ci.clear();
						m_dirty_cj.clear();
						m_dirty_ck.clear();
					}
				}
				else if (m_fused_mode == FUSED_ON || m_fused_mode == FUSED_ONE)
				{
					err = "OPENEMS_GPU_FUSED=on: the model needs " + gib(need_f) + " of device memory, device "
						  + std::to_string(dev) + " has " + gib(free_b) + " free";
					return false;
				}
			}
		}
	}
	if (mgpu_mode && m_mgpu_fused2 && !m_fused2)
	{
		// Rank 0 could not activate 2-step fused (e.g. dirty cell in UPML or tight VRAM);
		// fall back cleanly to split multi-GPU with 1-plane halo.
		m_mgpu_fused2 = false;
		if (!m_is_mgpu_peer)
		{
			m_slab_right_halo = 1u;
			m_grid.nx = (m_slab_x1 - m_slab_x0) + m_slab_right_halo;
			array_bytes = gpu_core_array_size(m_grid) * sizeof(float);
			if (compress)
			{
				const size_t max_rows = m_coeff_mode == COEFF_AUTO ? CoeffMaxRows() : (size_t)0xffffffffu;
				compress = Operator_GPU::CompressOperatorCoefficients(m_Op_MT, m_ctab_rows, m_ctab_idx, m_grid.nzp,
																	  max_rows, m_coeff_distinct, m_slab_x_offset,
																	  m_grid.nx);
				for (int h = 0; h < 2; ++h)
				{
					m_coeff.rows[h] = compress ? (unsigned)(m_ctab_rows[h].size() / 6) : 0;
					m_coeff.idx16[h] = compress && m_coeff.rows[h] <= 65536u;
				}
			}
			slabs = Engine_GPU_Ext_UPML::Slabs(m_Eng_exts, m_slab_x0, m_slab_x1, m_slab_x_offset);
			upml_need = gpu_upml_bytes_needed((unsigned)slabs.size(), slabs.data());
		}
	}

	const size_t field_copies = m_fused ? 4 : 2;
	const size_t dirty_need = m_fused
								  ? (m_dirty_ci.size() + m_vneed1_h.ci.size() + m_hneed1_h.ci.size()
									 + m_v2_h.ci.size() + m_h2_h.ci.size())
										* 3 * sizeof(unsigned int)
								  : 0;
	size_t need = field_copies * array_bytes + coeff_bytes;
	overflow = overflow || (upml_need == std::numeric_limits<size_t>::max())
			   || (upml_need > std::numeric_limits<size_t>::max() - need)
			   || (ext_need > std::numeric_limits<size_t>::max() - need - upml_need)
			   || (dirty_need > std::numeric_limits<size_t>::max() - need - upml_need - ext_need);
	if (!overflow)
		need += upml_need + ext_need + dirty_need;
	if (overflow || free_b <= GPU_VRAM_RESERVE || need > free_b - GPU_VRAM_RESERVE)
	{
		err = "the model needs " + gib(need) + " of device memory, device " + std::to_string(dev) + " has "
			  + gib(free_b) + " free";
		return false;
	}

	if (m_shared_stream != NULL)
	{
		m_stream = m_shared_stream;
		m_owns_stream = false;
	}
	else
	{
		if (!gpu_stream_create(&m_stream))
		{
			err = std::string("cannot create a stream: ") + gpu_status_message();
			return false;
		}
		m_owns_stream = true;
	}
	m_stream_valid = true;

	bool ok = gpu_malloc((void**)&d_volt, array_bytes) && gpu_malloc((void**)&d_curr, array_bytes)
			  && gpu_malloc((void**)&m_d_ts, sizeof(unsigned int));
	if (ok && m_fused)
		ok = gpu_malloc((void**)&d_volt_alt, array_bytes) && gpu_malloc((void**)&d_curr_alt, array_bytes);
	if (compress)
		for (int h = 0; ok && h < 2; ++h)
			ok = gpu_malloc(&d_cidx[h], CoeffIndexBytes(h))
				 && gpu_malloc((void**)&d_ctab[h], m_ctab_rows[h].size() * sizeof(float));
	else
		for (int k = 0; ok && k < 4; ++k)
			ok = gpu_malloc((void**)&d_coeff[k], array_bytes);
	if (!ok)
	{
		err = "allocating " + gib(need) + " of device memory failed: " + gpu_status_message();
		return false;
	}
	m_volt_buf0 = d_volt;
	m_curr_buf0 = d_curr;
	// On CUDA, graphs eliminate ~5-8 us host launch latency per kernel. On HIP
	// (ROCm AQL user-mode queues), direct launches are already hidden behind
	// GPU execution and hipGraphLaunch adds per-node barrier overhead (~3-8%
	// slower on gfx1100), so auto enables graphs on CUDA and keeps them opt-in
	// (OPENEMS_GPU_GRAPH=on) on HIP.
	const bool graph_on = (m_Op_CMG == NULL && m_shared_stream == NULL && !mgpu_mode)
						  && ((m_graph_mode == GRAPH_ON)
							  || (m_graph_mode == GRAPH_AUTO && strcmp(gpu_backend_name(), "CUDA") == 0));
	m_graph_block = graph_on ? ComputeGraphBlock() : 0;
	m_device_bytes = field_copies * array_bytes + coeff_bytes + sizeof(unsigned int);
	return true;
}

size_t Engine_GPU::CoeffIndexBytes(int h) const
{
	return (size_t)m_grid.nx * m_grid.ny * m_grid.nzp
		   * (m_coeff.idx16[h] ? sizeof(unsigned short) : sizeof(unsigned));
}

size_t Engine_GPU::CoeffBytes() const
{
	if (!m_coeff.rows[0])
		return 4 * gpu_core_array_size(m_grid) * sizeof(float);
	return CoeffIndexBytes(0) + CoeffIndexBytes(1) + ((size_t)m_coeff.rows[0] + m_coeff.rows[1]) * 6 * sizeof(float);
}

bool Engine_GPU::UploadCompressed(std::string& err)
{
	auto t0 = std::chrono::steady_clock::now();
	bool ok = true;
	for (int h = 0; ok && h < 2; ++h)
	{
		if (m_coeff.idx16[h])
		{
			std::vector<unsigned short> idx16(m_ctab_idx[h].begin(), m_ctab_idx[h].end());
			ok = gpu_memcpy_h2d(d_cidx[h], idx16.data(), idx16.size() * sizeof(unsigned short), m_stream)
				 && gpu_stream_sync(m_stream);	// before idx16 goes
		}
		else
			ok = gpu_memcpy_h2d(d_cidx[h], m_ctab_idx[h].data(), m_ctab_idx[h].size() * sizeof(unsigned), m_stream);
		ok = ok && gpu_memcpy_h2d(d_ctab[h], m_ctab_rows[h].data(), m_ctab_rows[h].size() * sizeof(float), m_stream)
			 && gpu_stream_sync(m_stream);
	}
	if (!ok)
	{
		err = std::string("uploading the operator failed: ") + gpu_status_message();
		return false;
	}
	for (int h = 0; h < 2; ++h)
	{
		std::vector<float>().swap(m_ctab_rows[h]);
		std::vector<unsigned int>().swap(m_ctab_idx[h]);
		m_coeff.idx[h] = d_cidx[h];
		m_coeff.tab[h] = d_ctab[h];
	}
	m_upload_s = seconds_since(t0);
	if (g_settings.GetVerboseLevel() > 0)
		cout << "GPU engine: uploaded the compressed coefficients in " << m_upload_s << " s" << endl;
	return true;
}

bool Engine_GPU::UploadCoefficients(std::string& err)
{
	if (d_cidx[0])
		return UploadCompressed(err);
	auto t0 = std::chrono::steady_clock::now();

	// One component of one coefficient at a time, through two staging
	// buffers: flattening the next component overlaps the upload of the
	// previous one, and the host peak stays at two components.
	const size_t comp = (size_t)m_grid.nx * m_grid.ny * m_grid.nzp;
	const size_t comp_bytes = comp * sizeof(float);
	float* stage[2] = {NULL, NULL};
	std::vector<float> pageable[2];
	const bool was_ok = gpu_status_ok();
	bool pinned = gpu_malloc_host((void**)&stage[0], comp_bytes) && gpu_malloc_host((void**)&stage[1], comp_bytes);
	if (!pinned)
	{
		// Pinned memory is an optimisation; fall back to synchronous copies.
		gpu_free_host(stage[0]);
		gpu_free_host(stage[1]);
		if (was_ok)
			gpu_status_clear();
		for (int b = 0; b < 2; ++b)
		{
			pageable[b].resize(comp);
			stage[b] = pageable[b].data();
		}
	}

	bool ok = true;
	unsigned int threads = Operator_GPU::GetOperatorNumThreads(m_Op_MT);
	int t = 0;
	for (int kind = 0; ok && kind < 4; ++kind)
		for (unsigned int n = 0; ok && n < 3; ++n, ++t)
		{
			float* buf = stage[t % 2];
			Operator_GPU::FlattenOperatorCoefficients(m_Op_MT, n, (Operator_GPU::CoeffKind)kind, buf, m_grid.nzp,
													  threads, m_slab_x_offset, m_grid.nx);
			// the upload of t-1 must be done before t-1's buffer is reused at t+1
			ok = gpu_stream_sync(m_stream)
				 && gpu_memcpy_h2d(d_coeff[kind] + n * comp, buf, comp_bytes, m_stream);
			if (ok && !pinned)
				ok = gpu_stream_sync(m_stream);
		}
	ok = gpu_stream_sync(m_stream) && ok;
	if (pinned)
	{
		gpu_free_host(stage[0]);
		gpu_free_host(stage[1]);
	}
	if (!ok)
	{
		err = std::string("uploading the operator failed: ") + gpu_status_message();
		return false;
	}
	m_upload_s = seconds_since(t0);
	m_coeff.vv = d_coeff[Operator_GPU::COEFF_VV];
	m_coeff.vi = d_coeff[Operator_GPU::COEFF_VI];
	m_coeff.ii = d_coeff[Operator_GPU::COEFF_II];
	m_coeff.iv = d_coeff[Operator_GPU::COEFF_IV];
	if (g_settings.GetVerboseLevel() > 0)
		cout << "GPU engine: flattened and uploaded " << gib(4 * 3 * comp_bytes) << " of coefficients in "
			 << m_upload_s << " s (" << (pinned ? "pinned" : "pageable") << " staging, " << threads
			 << " threads)" << endl;
	return true;
}

bool Engine_GPU::UploadExtensions(std::string& err)
{
	for (size_t n = 0; n < m_Eng_exts.size(); ++n)
	{
		Engine_GPU_Extension* ext = dynamic_cast<Engine_GPU_Extension*>(m_Eng_exts[n]);
		if (!ext)
		{
			err = "a CPU engine extension (" + m_Eng_exts[n]->GetExtensionName() + ") is attached to the GPU engine";
			return false;
		}
		if (!ext->Upload(err))
		{
			err = ext->GetExtensionName() + ": " + err;
			return false;
		}
		m_device_bytes += ext->GetDeviceBytes();
	}

	// The UPML slabs of all faces go to the core kernels together.
	const bool upml_db_curr = m_fused && (m_dirty_in_upml || m_fused2);
	const bool clip_upml = (m_slab_x0 != 0 || m_slab_x1 != numLines[0] || m_slab_x_offset != 0);
	const unsigned int ux0 = m_mgpu_fused2 ? m_slab_x_offset : m_slab_x0;
	const unsigned int ux1 = m_mgpu_fused2 ? (m_slab_x_offset + m_grid.nx) : m_slab_x1;
	m_upml = Engine_GPU_Ext_UPML::Upload(m_Eng_exts, m_grid, m_stream, err, m_fused, upml_db_curr,
										 ux0, clip_upml ? ux1 : 0u, m_slab_x_offset);
	if (!m_upml && !err.empty())
		return false;
	m_device_bytes += gpu_upml_device_bytes(m_upml);
	if (m_fused && !m_dirty_ci.empty())
	{
		m_dirty_curr = gpu_dirty_curr_create((unsigned)m_dirty_ci.size(), m_dirty_ci.data(), m_dirty_cj.data(),
											 m_dirty_ck.data(), m_stream);
		if (!m_dirty_curr)
		{
			err = std::string("uploading the fused dirty-cell list failed: ") + gpu_status_message();
			return false;
		}
		m_device_bytes += gpu_dirty_curr_device_bytes(m_dirty_curr);
	}
	if (m_fused2)
	{
		auto upload_list = [&](DirtyHostList& src, gpu_dirty_curr*& dst) -> bool {
			if (src.ci.empty())
				return true;
			dst = gpu_dirty_curr_create((unsigned)src.ci.size(), src.ci.data(), src.cj.data(), src.ck.data(), m_stream);
			if (!dst)
				return false;
			m_device_bytes += gpu_dirty_curr_device_bytes(dst);
			return true;
		};
		if (!upload_list(m_vneed1_h, m_vneed1) || !upload_list(m_hneed1_h, m_hneed1)
			|| !upload_list(m_v2_h, m_v2) || !upload_list(m_h2_h, m_h2))
		{
			err = std::string("uploading the 2-step causal light-cone lists failed: ") + gpu_status_message();
			return false;
		}
	}
	std::vector<unsigned int>().swap(m_dirty_ci);
	std::vector<unsigned int>().swap(m_dirty_cj);
	std::vector<unsigned int>().swap(m_dirty_ck);
	m_vneed1_h.clear();
	m_hneed1_h.clear();
	m_v2_h.clear();
	m_h2_h.clear();
	if (m_upml && g_settings.GetVerboseLevel() > 0)
		cout << "GPU engine: UPML: " << gpu_upml_count(m_upml) << " slabs fused into the core updates, "
			 << gib(gpu_upml_device_bytes(m_upml)) << " (" << gpu_upml_rows(m_upml, 0) << " + "
			 << gpu_upml_rows(m_upml, 1) << " distinct coefficient sets)" << endl;
	if (g_settings.GetVerboseLevel() > 0)
	{
		const char* src = "";
		const gpu_core_launch l = gpu_core_get_launch(&src);
		cout << "GPU engine: core launch shape " << l.bx << "x" << l.by << " (" << src << ")" << endl;
		if (m_fused)
		{
			cout << "GPU engine: fused E+H stepping active (" << gpu_dirty_curr_count(m_dirty_curr)
				 << " dirty H-cells";
			if (m_fused2)
				cout << ", 2-step temporal blocking: light-cone V1=" << gpu_dirty_curr_count(m_vneed1)
					 << " H1=" << gpu_dirty_curr_count(m_hneed1) << " V2=" << gpu_dirty_curr_count(m_v2)
					 << " H2=" << gpu_dirty_curr_count(m_h2);
			if (upml_db_curr)
				cout << ", double-buffered UPML curr flux";
			cout << ")" << endl;
		}
		if (m_graph_block > 0)
			cout << "GPU engine: graph capture active (base period " << m_graph_block << " steps)" << endl;
	}
	return true;
}

unsigned int Engine_GPU::ComputeGraphBlock() const
{
	unsigned int period = m_fused2 ? 4u : (m_fused ? 2u : 1u);
	for (size_t i = 0; i < m_Eng_exts.size(); ++i)
	{
		if (const Engine_GPU_Extension* ext = dynamic_cast<const Engine_GPU_Extension*>(m_Eng_exts[i]))
		{
			unsigned int ep = ext->GraphPeriod();
			if (ep > 1)
			{
				unsigned int a = period, b = ep;
				while (b)
				{
					unsigned int t = a % b;
					a = b;
					b = t;
				}
				period = (period / a) * ep;
			}
		}
	}
	return period;
}

unsigned long long Engine_GPU::CurrentGraphKey() const
{
	unsigned long long h = 14695981039346656037ULL;
	auto mix = [&](unsigned int v) {
		h ^= (unsigned long long)v;
		h *= 1099511628211ULL;
	};
	mix(d_volt == m_volt_buf0 ? 0u : 1u);
	mix(d_curr == m_curr_buf0 ? 0u : 1u);
	mix((unsigned int)m_upml_vp);
	mix((unsigned int)m_upml_cp);
	for (size_t i = 0; i < m_Eng_exts.size(); ++i)
		if (const Engine_GPU_Extension* ext = dynamic_cast<const Engine_GPU_Extension*>(m_Eng_exts[i]))
			mix(ext->GraphState());
	return h;
}

unsigned int Engine_GPU::NextGraphBarrier(unsigned int cur_ts) const
{
	unsigned int barrier = ~0u;
	if (m_fault_ts >= (long long)cur_ts && (unsigned long long)m_fault_ts < (unsigned long long)barrier)
		barrier = (unsigned int)m_fault_ts;
	for (size_t i = 0; i < m_Eng_exts.size(); ++i)
	{
		if (const Engine_GPU_Extension* ext = dynamic_cast<const Engine_GPU_Extension*>(m_Eng_exts[i]))
		{
			const unsigned int b = ext->NextGraphBarrier(cur_ts);
			if (b < barrier)
				barrier = b;
		}
	}
	return barrier;
}

bool Engine_GPU::StepFused2(bool capturing)
{
	const unsigned int ts = numTS;
	if (m_has_ext2)
	{
		DoPreVoltageUpdates();
		if (!m_failed)
			DoPreCurrentUpdates();
	}
	if (!m_failed)
	{
		if (!gpu_core_step_fused2(m_grid, d_volt, d_volt_alt, d_curr, d_curr_alt, m_coeff, m_stream, m_upml, m_upml_vp,
								  m_upml_cp))
			Fail(std::string("fused2 core step: ") + gpu_status_message());
	}
	if (!m_failed && m_has_ext2)
	{
		if (m_vneed1 && !gpu_core_patch_volt(m_grid, m_vneed1, d_volt, d_volt, d_curr, m_coeff, m_stream))
			Fail(std::string("fused2 V1 patch: ") + gpu_status_message());
		if (!m_failed)
		{
			DoPostVoltageUpdates();
			Apply2Voltages();
		}
		if (!m_failed && m_hneed1
			&& !gpu_core_patch_curr(m_grid, m_hneed1, d_curr, d_curr, d_volt, m_coeff, m_stream, NULL, 0))
			Fail(std::string("fused2 H1 patch: ") + gpu_status_message());
		if (!m_failed)
		{
			DoPostCurrentUpdates();
			Apply2Current();
		}
		if (!m_failed)
		{
			if (capturing)
				++m_graph_ts_offset;
			else
				++numTS;
			DoPreVoltageUpdates();
			if (!m_failed)
				DoPreCurrentUpdates();
		}
		if (!m_failed && m_v2 && !gpu_core_patch_volt(m_grid, m_v2, d_volt, d_volt_alt, d_curr, m_coeff, m_stream))
			Fail(std::string("fused2 V2 patch: ") + gpu_status_message());
		if (!m_failed)
		{
			std::swap(d_volt, d_volt_alt);
			DoPostVoltageUpdates();
			Apply2Voltages();
		}
		if (!m_failed && m_h2 && !gpu_core_patch_curr(m_grid, m_h2, d_curr, d_curr_alt, d_volt, m_coeff, m_stream, NULL, 0))
			Fail(std::string("fused2 H2 patch: ") + gpu_status_message());
		if (!m_failed)
		{
			std::swap(d_curr, d_curr_alt);
			DoPostCurrentUpdates();
			Apply2Current();
		}
		if (!m_failed)
		{
			if (m_upml)
			{
				m_upml_vp ^= 1;
				m_upml_cp ^= 1;
			}
			if (capturing)
				++m_graph_ts_offset;
			else
				++numTS;
			return true;
		}
		if (!capturing)
			numTS = ts;
		return false;
	}
	if (!m_failed)
	{
		std::swap(d_volt, d_volt_alt);
		std::swap(d_curr, d_curr_alt);
		if (m_upml)
		{
			m_upml_vp ^= 1;
			m_upml_cp ^= 1;
		}
		if (capturing)
			m_graph_ts_offset += 2;
		else
			numTS += 2;
		return true;
	}
	if (!capturing)
		numTS = ts;
	return false;
}

bool Engine_GPU::StepFused1(bool capturing)
{
	const bool upml_db_curr = m_dirty_in_upml || m_fused2;
	const unsigned int ts = numTS;
	DoPreVoltageUpdates();
	if (!m_failed)
		DoPreCurrentUpdates();
	if (!capturing && !m_failed && (long long)numTS == m_fault_ts)
	{
		gpu_inject_fault(m_stream);
		Fail(std::string("injected device error (OPENEMS_GPU_FAULT) at timestep ") + std::to_string(numTS) + ": "
			 + gpu_status_message());
	}
	if (!m_failed)
	{
		if (!gpu_core_step_fused(m_grid, d_volt, d_volt_alt, d_curr, d_curr_alt, m_coeff, m_stream, m_upml, m_upml_vp,
								 m_upml_cp))
			Fail(std::string("fused core step: ") + gpu_status_message());
		else
		{
			std::swap(d_volt, d_volt_alt);
			if (m_upml)
				m_upml_vp ^= 1;
		}
	}
	if (!m_failed)
	{
		DoPostVoltageUpdates();
		Apply2Voltages();
	}
	if (!m_failed)
	{
		if (m_dirty_curr
			&& !gpu_core_patch_curr(m_grid, m_dirty_curr, d_curr, d_curr_alt, d_volt, m_coeff, m_stream,
									m_dirty_in_upml ? m_upml : NULL, m_upml_cp))
			Fail(std::string("current patch-up: ") + gpu_status_message());
		else
		{
			std::swap(d_curr, d_curr_alt);
			if (m_upml && upml_db_curr)
				m_upml_cp ^= 1;
		}
	}
	if (!m_failed)
	{
		DoPostCurrentUpdates();
		Apply2Current();
	}
	if (m_failed)
	{
		if (!capturing)
			numTS = ts;
		return false;
	}
	if (capturing)
		++m_graph_ts_offset;
	else
		++numTS;
	return true;
}

bool Engine_GPU::SetupMultiGPU(const std::vector<int>& chosen, const std::vector<gpu_device_info>& devs,
							   std::string& err)
{
	const size_t D = chosen.size();
	auto init_sync_objs = [&](Engine_GPU* r) -> bool {
		if (!gpu_set_device(r->m_device))
			return false;
		if (!gpu_stream_create_nonblocking(&r->m_halo_stream))
			return false;
		r->m_halo_stream_valid = true;
		return gpu_event_create_fast(&r->m_ev_v_ready) && gpu_event_create_fast(&r->m_ev_i_ready)
			   && gpu_event_create_fast(&r->m_ev_v_halo_done) && gpu_event_create_fast(&r->m_ev_i_halo_done);
	};
	if (!init_sync_objs(this))
	{
		err = std::string("creating multi-GPU sync objects on rank 0 failed: ") + gpu_status_message();
		return false;
	}
	m_mgpu_peers.reserve(D - 1);
	for (size_t r = 1; r < D; ++r)
	{
		SlabConfig sc;
		sc.device = chosen[r];
		sc.x0 = m_mgpu_cuts[r];
		sc.x1 = m_mgpu_cuts[r + 1];
		sc.left_halo = m_mgpu_fused2 ? 2u : 1u;
		sc.right_halo = (r + 1 < D) ? (m_mgpu_fused2 ? 2u : 1u) : 0u;
		sc.is_peer = true;
		sc.fused2 = m_mgpu_fused2;
		Engine_GPU* peer = NewSlab(m_Op_MT, sc, err);
		if (!peer)
		{
			err = "multi-GPU rank " + std::to_string(r) + " (device " + std::to_string(chosen[r]) + "): " + err;
			return false;
		}
		if (m_mgpu_fused2 && !peer->m_fused2)
		{
			delete peer;
			err = "multi-GPU rank " + std::to_string(r) + " could not activate 2-step fused stepping "
				  "(rerun with OPENEMS_GPU_FUSED=off)";
			return false;
		}
		if (!init_sync_objs(peer))
		{
			delete peer;
			err = std::string("creating multi-GPU sync objects on rank ") + std::to_string(r) + " failed: "
				  + gpu_status_message();
			return false;
		}
		m_mgpu_peers.push_back(peer);
		m_device_bytes += peer->GetDeviceBytes();
	}

	// Probe and enable P2P between adjacent ranks; fall back to pinned host staging where unavailable.
	m_peer_p2p.assign(D - 1, false);
	m_stage_v.assign(D - 1, (float*)NULL);
	m_stage_i.assign(D - 1, (float*)NULL);
	for (int b = 0; b < 2; ++b)
	{
		m_stage_lr[b].assign(D - 1, (float*)NULL);
		m_stage_rl[b].assign(D - 1, (float*)NULL);
	}
	m_mgpu_stage_phase = 0;
	m_upml_halo_pairs.assign(D - 1, std::vector<UPMLHaloPair>());
	const size_t plane_elems = (size_t)m_grid.ny * m_grid.nzp;
	const size_t stage_bytes = 2 * plane_elems * sizeof(float);
	bool any_p2p = false, any_staged = false;
	for (size_t r = 0; r + 1 < D; ++r)
	{
		const int d0 = chosen[r], d1 = chosen[r + 1];
		bool c01 = false, c10 = false;
		bool p2p = gpu_peer_can_access(d0, d1, &c01) && gpu_peer_can_access(d1, d0, &c10) && c01 && c10
				   && gpu_peer_enable(d0, d1) && gpu_peer_enable(d1, d0);
		if (!p2p)
			gpu_status_clear();
		m_peer_p2p[r] = p2p;
		if (p2p)
			any_p2p = true;
		else
			any_staged = true;

		if (m_mgpu_fused2)
		{
			Engine_GPU* L = (r == 0) ? this : m_mgpu_peers[r - 1];
			Engine_GPU* R = m_mgpu_peers[r];
			const unsigned int cx = m_mgpu_cuts[r + 1];
			size_t lr_upml_elems = 0, rl_upml_elems = 0;
			if (L->m_upml && R->m_upml)
			{
				const unsigned int lc = gpu_upml_count(L->m_upml);
				const unsigned int rc = gpu_upml_count(R->m_upml);
				for (unsigned int ls = 0; ls < lc; ++ls)
				{
					unsigned int ls_st[3], ls_nm[3];
					gpu_upml_slab_box(L->m_upml, ls, ls_st, ls_nm);
					const unsigned int lx0 = ls_st[0] + L->m_slab_x_offset;
					const unsigned int lx1 = lx0 + ls_nm[0];
					for (unsigned int rs = 0; rs < rc; ++rs)
					{
						unsigned int rs_st[3], rs_nm[3];
						gpu_upml_slab_box(R->m_upml, rs, rs_st, rs_nm);
						if (rs_st[1] != ls_st[1] || rs_nm[1] != ls_nm[1]
							|| rs_st[2] != ls_st[2] || rs_nm[2] != ls_nm[2])
							continue;
						const unsigned int rx0 = rs_st[0] + R->m_slab_x_offset;
						const unsigned int rx1 = rx0 + rs_nm[0];
						const unsigned int lr_lo = std::max(std::max(lx0, rx0), cx - 2);
						const unsigned int lr_hi = std::min(std::min(lx1, rx1), cx);
						const unsigned int rl_lo = std::max(std::max(lx0, rx0), cx);
						const unsigned int rl_hi = std::min(std::min(lx1, rx1), cx + 2);
						if (lr_lo >= lr_hi && rl_lo >= rl_hi)
							continue;
						UPMLHaloPair hp;
						hp.l_slab = ls;
						hp.r_slab = rs;
						hp.lr_nx = (lr_lo < lr_hi) ? (lr_hi - lr_lo) : 0u;
						hp.lr_l_x = (lr_lo < lr_hi) ? (lr_lo - lx0) : 0u;
						hp.lr_r_x = (lr_lo < lr_hi) ? (lr_lo - rx0) : 0u;
						hp.rl_nx = (rl_lo < rl_hi) ? (rl_hi - rl_lo) : 0u;
						hp.rl_r_x = (rl_lo < rl_hi) ? (rl_lo - rx0) : 0u;
						hp.rl_l_x = (rl_lo < rl_hi) ? (rl_lo - lx0) : 0u;
						hp.plane_elems = (size_t)ls_nm[1] * ls_nm[2];
						m_upml_halo_pairs[r].push_back(hp);
						lr_upml_elems += (size_t)6 * hp.lr_nx * hp.plane_elems;
						rl_upml_elems += (size_t)6 * hp.rl_nx * hp.plane_elems;
						break;
					}
				}
			}
			if (!p2p)
			{
				const size_t lr_bytes = (12 * plane_elems + lr_upml_elems) * sizeof(float);
				const size_t rl_bytes = (12 * plane_elems + rl_upml_elems) * sizeof(float);
				if (!gpu_set_device(d0))
				{
					err = std::string("cannot use GPU device: ") + gpu_status_message();
					return false;
				}
				for (int b = 0; b < 2; ++b)
				{
					if (!gpu_malloc_host((void**)&m_stage_lr[b][r], lr_bytes)
						|| !gpu_malloc_host((void**)&m_stage_rl[b][r], rl_bytes))
					{
						err = std::string("allocating pinned host fused halo buffers failed: ") + gpu_status_message();
						return false;
					}
				}
			}
		}
		else if (!p2p)
		{
			if (!gpu_set_device(d0) || !gpu_malloc_host((void**)&m_stage_v[r], stage_bytes)
				|| !gpu_malloc_host((void**)&m_stage_i[r], stage_bytes))
			{
				err = std::string("allocating pinned host halo staging buffers failed: ") + gpu_status_message();
				return false;
			}
		}
	}
	gpu_set_device(m_device);

	std::ostringstream info;
	info << "GPU engine: multi-GPU x-slab decomposition across " << D << " devices (";
	for (size_t r = 0; r < D; ++r)
	{
		const Engine_GPU* rk = (r == 0) ? this : m_mgpu_peers[r - 1];
		if (r > 0)
			info << ", ";
		info << "dev " << chosen[r] << " [" << rk->m_slab_x0 << ".." << rk->m_slab_x1 << ") "
			 << devs[chosen[r]].arch;
	}
	info << "; " << (m_mgpu_fused2 ? "2-step fused, " : "split, ")
		 << "halo: " << (any_p2p && any_staged ? "P2P+host-staged" : (any_p2p ? "P2P" : "host-staged")) << ")";
	cout << info.str() << endl;
	return true;
}

void Engine_GPU::ExchangeVHalo()
{
	const size_t D = 1 + m_mgpu_peers.size();
	const size_t plane_elems = (size_t)m_grid.ny * m_grid.nzp;
	const size_t plane_bytes = plane_elems * sizeof(float);
	for (size_t r = 0; r + 1 < D && !m_failed; ++r)
	{
		Engine_GPU* left = (r == 0) ? this : m_mgpu_peers[r - 1];
		Engine_GPU* right = m_mgpu_peers[r];
		const size_t comp_l = (size_t)left->m_grid.nx * plane_elems;
		const size_t comp_r = (size_t)right->m_grid.nx * plane_elems;
		// Send Vy (comp 1) and Vz (comp 2) from right's local_x = 1 to left's local_x = left->nx - 1.
		const size_t dst_off = (size_t)(left->m_grid.nx - 1) * plane_elems;
		const size_t src_off = plane_elems;	// local_x = 1
		float* dst_vy = left->d_volt + comp_l + dst_off;
		float* dst_vz = left->d_volt + 2 * comp_l + dst_off;
		const float* src_vy = right->d_volt + comp_r + src_off;
		const float* src_vz = right->d_volt + 2 * comp_r + src_off;
		if (m_peer_p2p[r])
		{
			if (!gpu_set_device(left->m_device)
				|| !gpu_stream_wait_event(left->m_halo_stream, left->m_ev_v_ready)
				|| !gpu_stream_wait_event(left->m_halo_stream, right->m_ev_v_ready)
				|| !gpu_memcpy_peer_async(dst_vy, left->m_device, src_vy, right->m_device, plane_bytes,
										  left->m_halo_stream)
				|| !gpu_memcpy_peer_async(dst_vz, left->m_device, src_vz, right->m_device, plane_bytes,
										  left->m_halo_stream)
				|| !gpu_event_record(left->m_ev_v_halo_done, left->m_halo_stream))
				Fail(std::string("multi-GPU V-halo P2P exchange: ") + gpu_status_message());
		}
		else
		{
			if (!gpu_set_device(right->m_device)
				|| !gpu_memcpy_d2h(m_stage_v[r], src_vy, plane_bytes, right->m_stream)
				|| !gpu_memcpy_d2h(m_stage_v[r] + plane_elems, src_vz, plane_bytes, right->m_stream)
				|| !gpu_stream_sync(right->m_stream)
				|| !gpu_set_device(left->m_device)
				|| !gpu_stream_wait_event(left->m_halo_stream, left->m_ev_v_ready)
				|| !gpu_memcpy_h2d(dst_vy, m_stage_v[r], plane_bytes, left->m_halo_stream)
				|| !gpu_memcpy_h2d(dst_vz, m_stage_v[r] + plane_elems, plane_bytes, left->m_halo_stream)
				|| !gpu_event_record(left->m_ev_v_halo_done, left->m_halo_stream))
				Fail(std::string("multi-GPU V-halo host-staged exchange: ") + gpu_status_message());
		}
	}
	m_mgpu_v_halo_pending = true;
}

void Engine_GPU::ExchangeIHalo()
{
	const size_t D = 1 + m_mgpu_peers.size();
	const size_t plane_elems = (size_t)m_grid.ny * m_grid.nzp;
	const size_t plane_bytes = plane_elems * sizeof(float);
	for (size_t r = 0; r + 1 < D && !m_failed; ++r)
	{
		Engine_GPU* left = (r == 0) ? this : m_mgpu_peers[r - 1];
		Engine_GPU* right = m_mgpu_peers[r];
		const size_t comp_l = (size_t)left->m_grid.nx * plane_elems;
		const size_t comp_r = (size_t)right->m_grid.nx * plane_elems;
		// Send Iy (comp 1) and Iz (comp 2) from left's local_x = left->nx - 2 to right's local_x = 0.
		const size_t src_off = (size_t)(left->m_grid.nx - 2) * plane_elems;
		float* dst_iy = right->d_curr + comp_r;
		float* dst_iz = right->d_curr + 2 * comp_r;
		const float* src_iy = left->d_curr + comp_l + src_off;
		const float* src_iz = left->d_curr + 2 * comp_l + src_off;
		if (m_peer_p2p[r])
		{
			if (!gpu_set_device(right->m_device)
				|| !gpu_stream_wait_event(right->m_halo_stream, right->m_ev_i_ready)
				|| !gpu_stream_wait_event(right->m_halo_stream, left->m_ev_i_ready)
				|| !gpu_memcpy_peer_async(dst_iy, right->m_device, src_iy, left->m_device, plane_bytes,
										  right->m_halo_stream)
				|| !gpu_memcpy_peer_async(dst_iz, right->m_device, src_iz, left->m_device, plane_bytes,
										  right->m_halo_stream)
				|| !gpu_event_record(right->m_ev_i_halo_done, right->m_halo_stream))
				Fail(std::string("multi-GPU I-halo P2P exchange: ") + gpu_status_message());
		}
		else
		{
			if (!gpu_set_device(left->m_device)
				|| !gpu_memcpy_d2h(m_stage_i[r], src_iy, plane_bytes, left->m_stream)
				|| !gpu_memcpy_d2h(m_stage_i[r] + plane_elems, src_iz, plane_bytes, left->m_stream)
				|| !gpu_stream_sync(left->m_stream)
				|| !gpu_set_device(right->m_device)
				|| !gpu_stream_wait_event(right->m_halo_stream, right->m_ev_i_ready)
				|| !gpu_memcpy_h2d(dst_iy, m_stage_i[r], plane_bytes, right->m_halo_stream)
				|| !gpu_memcpy_h2d(dst_iz, m_stage_i[r] + plane_elems, plane_bytes, right->m_halo_stream)
				|| !gpu_event_record(right->m_ev_i_halo_done, right->m_halo_stream))
				Fail(std::string("multi-GPU I-halo host-staged exchange: ") + gpu_status_message());
		}
	}
	m_mgpu_i_halo_pending = true;
}

bool Engine_GPU::StepMultiGPU()
{
	const size_t D = 1 + m_mgpu_peers.size();
	auto rank_at = [&](size_t r) -> Engine_GPU* { return (r == 0) ? this : m_mgpu_peers[r - 1]; };

	// Fault injection hook on rank 0.
	if ((long long)numTS == m_fault_ts)
	{
		gpu_set_device(m_device);
		gpu_inject_fault(m_stream);
		Fail(std::string("injected device error (OPENEMS_GPU_FAULT) at timestep ") + std::to_string(numTS) + ": "
			 + gpu_status_message());
		return false;
	}

	// 1. Voltage half-step on every rank (iterate peers before rank 0 so
	// SteadyState probe records on peers are queued before rank 0's eval).
	for (size_t idx = D; idx > 0 && !m_failed; --idx)
	{
		const size_t r = idx - 1;
		Engine_GPU* rk = rank_at(r);
		if (!gpu_set_device(rk->m_device))
		{
			Fail(std::string("cannot use GPU device: ") + gpu_status_message());
			return false;
		}
		if (r > 0 && m_mgpu_v_halo_pending && m_peer_p2p[r - 1])
		{
			if (!gpu_stream_wait_event(rk->m_stream, rank_at(r - 1)->m_ev_v_halo_done))
			{
				Fail(std::string("multi-GPU V-halo WAR wait: ") + gpu_status_message());
				return false;
			}
		}
		rk->DoPreVoltageUpdates();
		const unsigned int i_start = rk->m_slab_left_halo;
		const unsigned int i_end = i_start + (rk->m_slab_x1 - rk->m_slab_x0);
		if (!rk->m_failed)
		{
			if (r > 0 && m_mgpu_i_halo_pending && (i_start + 1 < i_end))
			{
				// Overlap interior V update with incoming left I-halo transfer.
				if (!gpu_core_update_volt_range(rk->m_grid, i_start + 1, i_end, rk->d_volt, rk->d_curr, rk->m_coeff,
												rk->m_stream, rk->m_upml)
					|| !gpu_stream_wait_event(rk->m_stream, rk->m_ev_i_halo_done)
					|| !gpu_core_update_volt_range(rk->m_grid, i_start, i_start + 1, rk->d_volt, rk->d_curr,
												   rk->m_coeff, rk->m_stream, rk->m_upml))
					rk->Fail(std::string("voltage update: ") + gpu_status_message());
			}
			else
			{
				if (r > 0 && m_mgpu_i_halo_pending && !gpu_stream_wait_event(rk->m_stream, rk->m_ev_i_halo_done))
					rk->Fail(std::string("multi-GPU I-halo wait: ") + gpu_status_message());
				if (!rk->m_failed
					&& !gpu_core_update_volt_range(rk->m_grid, i_start, i_end, rk->d_volt, rk->d_curr, rk->m_coeff,
												   rk->m_stream, rk->m_upml))
					rk->Fail(std::string("voltage update: ") + gpu_status_message());
			}
		}
		if (!rk->m_failed)
		{
			rk->DoPostVoltageUpdates();
			rk->Apply2Voltages();
		}
		if (!rk->m_failed && !gpu_event_record(rk->m_ev_v_ready, rk->m_stream))
			rk->Fail(std::string("multi-GPU V-ready event: ") + gpu_status_message());
		if (rk->m_failed)
			Fail("multi-GPU rank " + std::to_string(r) + " failed during voltage update");
	}
	if (m_failed)
		return false;

	// 2. Exchange right V-halo (Vy, Vz) from rank r+1 to rank r.
	ExchangeVHalo();
	if (m_failed)
		return false;

	// 3. Current half-step on every rank (overlapped with incoming V-halo).
	for (size_t r = 0; r < D && !m_failed; ++r)
	{
		Engine_GPU* rk = rank_at(r);
		if (!gpu_set_device(rk->m_device))
		{
			Fail(std::string("cannot use GPU device: ") + gpu_status_message());
			return false;
		}
		if (r + 1 < D && m_mgpu_i_halo_pending && m_peer_p2p[r])
		{
			if (!gpu_stream_wait_event(rk->m_stream, rank_at(r + 1)->m_ev_i_halo_done))
			{
				Fail(std::string("multi-GPU I-halo WAR wait: ") + gpu_status_message());
				return false;
			}
		}
		rk->DoPreCurrentUpdates();
		const unsigned int i_start = rk->m_slab_left_halo;
		const unsigned int i_end = i_start + (rk->m_slab_x1 - rk->m_slab_x0);
		if (!rk->m_failed)
		{
			if (r + 1 < D && (i_start + 1 < i_end))
			{
				// Overlap interior I update with incoming right V-halo transfer.
				if (!gpu_core_update_curr_range(rk->m_grid, i_start, i_end - 1, rk->d_curr, rk->d_volt, rk->m_coeff,
												rk->m_stream, rk->m_upml)
					|| !gpu_stream_wait_event(rk->m_stream, rk->m_ev_v_halo_done)
					|| !gpu_core_update_curr_range(rk->m_grid, i_end - 1, i_end, rk->d_curr, rk->d_volt, rk->m_coeff,
												   rk->m_stream, rk->m_upml))
					rk->Fail(std::string("current update: ") + gpu_status_message());
			}
			else
			{
				if (r + 1 < D && !gpu_stream_wait_event(rk->m_stream, rk->m_ev_v_halo_done))
					rk->Fail(std::string("multi-GPU V-halo wait: ") + gpu_status_message());
				if (!rk->m_failed
					&& !gpu_core_update_curr_range(rk->m_grid, i_start, i_end, rk->d_curr, rk->d_volt, rk->m_coeff,
												   rk->m_stream, rk->m_upml))
					rk->Fail(std::string("current update: ") + gpu_status_message());
			}
		}
		if (!rk->m_failed)
		{
			rk->DoPostCurrentUpdates();
			rk->Apply2Current();
		}
		if (!rk->m_failed && !gpu_event_record(rk->m_ev_i_ready, rk->m_stream))
			rk->Fail(std::string("multi-GPU I-ready event: ") + gpu_status_message());
		if (rk->m_failed)
			Fail("multi-GPU rank " + std::to_string(r) + " failed during current update");
	}
	if (m_failed)
		return false;

	// 4. Exchange left I-halo (Iy, Iz) from rank r to rank r+1.
	ExchangeIHalo();
	if (m_failed)
		return false;

	// 5. Advance timestep counter on all ranks.
	++numTS;
	for (size_t i = 0; i < m_mgpu_peers.size(); ++i)
		++m_mgpu_peers[i]->numTS;
	return true;
}

void Engine_GPU::ExchangeFusedHalo()
{
	const size_t D = 1 + m_mgpu_peers.size();
	const size_t plane_elems = (size_t)m_grid.ny * m_grid.nzp;
	const size_t two_plane_bytes = 2 * plane_elems * sizeof(float);
	const int buf = m_mgpu_stage_phase;
	m_mgpu_stage_phase ^= 1;
	auto rank_at = [&](size_t r) -> Engine_GPU* { return (r == 0) ? this : m_mgpu_peers[r - 1]; };

	// Phase 1: Queue all D2H copies (for host-staged boundaries) or peer-ready events (for P2P).
	bool need_host_sync = false;
	for (size_t r = 0; r + 1 < D && !m_failed; ++r)
	{
		Engine_GPU* L = rank_at(r);
		Engine_GPU* R = rank_at(r + 1);
		const size_t comp_l = (size_t)L->m_grid.nx * plane_elems;
		const size_t comp_r = (size_t)R->m_grid.nx * plane_elems;
		const size_t l_send_off = (size_t)(L->m_grid.nx - 4) * plane_elems;
		const size_t l_recv_off = (size_t)(L->m_grid.nx - 2) * plane_elems;
		const size_t r_send_off = (size_t)2 * plane_elems;
		const size_t r_recv_off = 0;
		const std::vector<UPMLHaloPair>& pairs = m_upml_halo_pairs[r];

		if (m_peer_p2p[r])
		{
			// Record completion on both ranks, then peer-copy directly between GPUs.
			if (!gpu_set_device(L->m_device) || !gpu_event_record(L->m_ev_v_ready, L->m_stream)
				|| !gpu_set_device(R->m_device) || !gpu_event_record(R->m_ev_v_ready, R->m_stream))
			{
				Fail(std::string("multi-GPU fused halo event: ") + gpu_status_message());
				return;
			}
			// L -> R on R->m_stream (wait for L->m_ev_v_ready)
			if (!gpu_stream_wait_event(R->m_stream, L->m_ev_v_ready))
			{
				Fail(std::string("multi-GPU fused halo wait: ") + gpu_status_message());
				return;
			}
			for (unsigned int c = 0; c < 3 && !m_failed; ++c)
			{
				if (!gpu_memcpy_peer_async(R->d_volt + c * comp_r + r_recv_off, R->m_device,
										   L->d_volt + c * comp_l + l_send_off, L->m_device, two_plane_bytes,
										   R->m_stream)
					|| !gpu_memcpy_peer_async(R->d_curr + c * comp_r + r_recv_off, R->m_device,
											  L->d_curr + c * comp_l + l_send_off, L->m_device, two_plane_bytes,
											  R->m_stream))
					Fail(std::string("multi-GPU fused L->R P2P: ") + gpu_status_message());
			}
			for (size_t p = 0; p < pairs.size() && !m_failed; ++p)
			{
				const UPMLHaloPair& hp = pairs[p];
				if (hp.lr_nx == 0)
					continue;
				const size_t ub = (size_t)hp.lr_nx * hp.plane_elems * sizeof(float);
				for (unsigned int c = 0; c < 3 && !m_failed; ++c)
				{
					if (!gpu_memcpy_peer_async(
							gpu_upml_flux_ptr(R->m_upml, 0, R->m_upml_vp, hp.r_slab, c, hp.lr_r_x), R->m_device,
							gpu_upml_flux_ptr(L->m_upml, 0, L->m_upml_vp, hp.l_slab, c, hp.lr_l_x), L->m_device,
							ub, R->m_stream)
						|| !gpu_memcpy_peer_async(
							gpu_upml_flux_ptr(R->m_upml, 1, R->m_upml_cp, hp.r_slab, c, hp.lr_r_x), R->m_device,
							gpu_upml_flux_ptr(L->m_upml, 1, L->m_upml_cp, hp.l_slab, c, hp.lr_l_x), L->m_device,
							ub, R->m_stream))
						Fail(std::string("multi-GPU fused UPML L->R P2P: ") + gpu_status_message());
				}
			}
			// R -> L on L->m_stream (wait for R->m_ev_v_ready)
			if (!m_failed
				&& (!gpu_set_device(L->m_device) || !gpu_stream_wait_event(L->m_stream, R->m_ev_v_ready)))
			{
				Fail(std::string("multi-GPU fused halo wait: ") + gpu_status_message());
				return;
			}
			for (unsigned int c = 0; c < 3 && !m_failed; ++c)
			{
				if (!gpu_memcpy_peer_async(L->d_volt + c * comp_l + l_recv_off, L->m_device,
										   R->d_volt + c * comp_r + r_send_off, R->m_device, two_plane_bytes,
										   L->m_stream)
					|| !gpu_memcpy_peer_async(L->d_curr + c * comp_l + l_recv_off, L->m_device,
											  R->d_curr + c * comp_r + r_send_off, R->m_device, two_plane_bytes,
											  L->m_stream))
					Fail(std::string("multi-GPU fused R->L P2P: ") + gpu_status_message());
			}
			for (size_t p = 0; p < pairs.size() && !m_failed; ++p)
			{
				const UPMLHaloPair& hp = pairs[p];
				if (hp.rl_nx == 0)
					continue;
				const size_t ub = (size_t)hp.rl_nx * hp.plane_elems * sizeof(float);
				for (unsigned int c = 0; c < 3 && !m_failed; ++c)
				{
					if (!gpu_memcpy_peer_async(
							gpu_upml_flux_ptr(L->m_upml, 0, L->m_upml_vp, hp.l_slab, c, hp.rl_l_x), L->m_device,
							gpu_upml_flux_ptr(R->m_upml, 0, R->m_upml_vp, hp.r_slab, c, hp.rl_r_x), R->m_device,
							ub, L->m_stream)
						|| !gpu_memcpy_peer_async(
							gpu_upml_flux_ptr(L->m_upml, 1, L->m_upml_cp, hp.l_slab, c, hp.rl_l_x), L->m_device,
							gpu_upml_flux_ptr(R->m_upml, 1, R->m_upml_cp, hp.r_slab, c, hp.rl_r_x), R->m_device,
							ub, L->m_stream))
						Fail(std::string("multi-GPU fused UPML R->L P2P: ") + gpu_status_message());
				}
			}
		}
		else
		{
			need_host_sync = true;
			// Queue D2H on BOTH L and R simultaneously so both PCIe links run in parallel.
			float* p_lr = m_stage_lr[buf][r];
			if (!gpu_set_device(L->m_device))
			{
				Fail(std::string("cannot use GPU device: ") + gpu_status_message());
				return;
			}
			for (unsigned int c = 0; c < 3 && !m_failed; ++c)
			{
				if (!gpu_memcpy_d2h(p_lr, L->d_volt + c * comp_l + l_send_off, two_plane_bytes, L->m_stream))
					Fail(std::string("multi-GPU fused L->R D2H: ") + gpu_status_message());
				p_lr += 2 * plane_elems;
				if (!m_failed && !gpu_memcpy_d2h(p_lr, L->d_curr + c * comp_l + l_send_off, two_plane_bytes, L->m_stream))
					Fail(std::string("multi-GPU fused L->R D2H: ") + gpu_status_message());
				p_lr += 2 * plane_elems;
			}
			for (size_t p = 0; p < pairs.size() && !m_failed; ++p)
			{
				const UPMLHaloPair& hp = pairs[p];
				if (hp.lr_nx == 0)
					continue;
				const size_t ue = (size_t)hp.lr_nx * hp.plane_elems;
				const size_t ub = ue * sizeof(float);
				for (unsigned int c = 0; c < 3 && !m_failed; ++c)
				{
					if (!gpu_memcpy_d2h(p_lr, gpu_upml_flux_ptr(L->m_upml, 0, L->m_upml_vp, hp.l_slab, c, hp.lr_l_x),
										ub, L->m_stream))
						Fail(std::string("multi-GPU fused UPML L->R D2H: ") + gpu_status_message());
					p_lr += ue;
					if (!m_failed
						&& !gpu_memcpy_d2h(p_lr,
										   gpu_upml_flux_ptr(L->m_upml, 1, L->m_upml_cp, hp.l_slab, c, hp.lr_l_x), ub,
										   L->m_stream))
						Fail(std::string("multi-GPU fused UPML L->R D2H: ") + gpu_status_message());
					p_lr += ue;
				}
			}

			float* p_rl = m_stage_rl[buf][r];
			if (!m_failed && !gpu_set_device(R->m_device))
			{
				Fail(std::string("cannot use GPU device: ") + gpu_status_message());
				return;
			}
			for (unsigned int c = 0; c < 3 && !m_failed; ++c)
			{
				if (!gpu_memcpy_d2h(p_rl, R->d_volt + c * comp_r + r_send_off, two_plane_bytes, R->m_stream))
					Fail(std::string("multi-GPU fused R->L D2H: ") + gpu_status_message());
				p_rl += 2 * plane_elems;
				if (!m_failed && !gpu_memcpy_d2h(p_rl, R->d_curr + c * comp_r + r_send_off, two_plane_bytes, R->m_stream))
					Fail(std::string("multi-GPU fused R->L D2H: ") + gpu_status_message());
				p_rl += 2 * plane_elems;
			}
			for (size_t p = 0; p < pairs.size() && !m_failed; ++p)
			{
				const UPMLHaloPair& hp = pairs[p];
				if (hp.rl_nx == 0)
					continue;
				const size_t ue = (size_t)hp.rl_nx * hp.plane_elems;
				const size_t ub = ue * sizeof(float);
				for (unsigned int c = 0; c < 3 && !m_failed; ++c)
				{
					if (!gpu_memcpy_d2h(p_rl, gpu_upml_flux_ptr(R->m_upml, 0, R->m_upml_vp, hp.r_slab, c, hp.rl_r_x),
										ub, R->m_stream))
						Fail(std::string("multi-GPU fused UPML R->L D2H: ") + gpu_status_message());
					p_rl += ue;
					if (!m_failed
						&& !gpu_memcpy_d2h(p_rl,
										   gpu_upml_flux_ptr(R->m_upml, 1, R->m_upml_cp, hp.r_slab, c, hp.rl_r_x), ub,
										   R->m_stream))
						Fail(std::string("multi-GPU fused UPML R->L D2H: ") + gpu_status_message());
					p_rl += ue;
				}
			}
		}
	}

	if (!need_host_sync || m_failed)
		return;

	// Phase 2: Wait for D2H on all ranks participating in host-staged boundaries.
	for (size_t r = 0; r < D && !m_failed; ++r)
	{
		Engine_GPU* rk = rank_at(r);
		if (!gpu_set_device(rk->m_device) || !gpu_stream_sync(rk->m_stream))
			Fail(std::string("multi-GPU fused halo sync: ") + gpu_status_message());
	}

	// Phase 3: Queue all H2D copies simultaneously across all GPUs (next StepFused2
	// runs in-order on the same stream with zero extra sync).
	for (size_t r = 0; r + 1 < D && !m_failed; ++r)
	{
		if (m_peer_p2p[r])
			continue;
		Engine_GPU* L = rank_at(r);
		Engine_GPU* R = rank_at(r + 1);
		const size_t comp_l = (size_t)L->m_grid.nx * plane_elems;
		const size_t comp_r = (size_t)R->m_grid.nx * plane_elems;
		const size_t l_recv_off = (size_t)(L->m_grid.nx - 2) * plane_elems;
		const size_t r_recv_off = 0;
		const std::vector<UPMLHaloPair>& pairs = m_upml_halo_pairs[r];

		const float* p_lr = m_stage_lr[buf][r];
		if (!gpu_set_device(R->m_device))
		{
			Fail(std::string("cannot use GPU device: ") + gpu_status_message());
			return;
		}
		for (unsigned int c = 0; c < 3 && !m_failed; ++c)
		{
			if (!gpu_memcpy_h2d(R->d_volt + c * comp_r + r_recv_off, p_lr, two_plane_bytes, R->m_stream))
				Fail(std::string("multi-GPU fused L->R H2D: ") + gpu_status_message());
			p_lr += 2 * plane_elems;
			if (!m_failed && !gpu_memcpy_h2d(R->d_curr + c * comp_r + r_recv_off, p_lr, two_plane_bytes, R->m_stream))
				Fail(std::string("multi-GPU fused L->R H2D: ") + gpu_status_message());
			p_lr += 2 * plane_elems;
		}
		for (size_t p = 0; p < pairs.size() && !m_failed; ++p)
		{
			const UPMLHaloPair& hp = pairs[p];
			if (hp.lr_nx == 0)
				continue;
			const size_t ue = (size_t)hp.lr_nx * hp.plane_elems;
			const size_t ub = ue * sizeof(float);
			for (unsigned int c = 0; c < 3 && !m_failed; ++c)
			{
				if (!gpu_memcpy_h2d(gpu_upml_flux_ptr(R->m_upml, 0, R->m_upml_vp, hp.r_slab, c, hp.lr_r_x), p_lr, ub,
									R->m_stream))
					Fail(std::string("multi-GPU fused UPML L->R H2D: ") + gpu_status_message());
				p_lr += ue;
				if (!m_failed
					&& !gpu_memcpy_h2d(gpu_upml_flux_ptr(R->m_upml, 1, R->m_upml_cp, hp.r_slab, c, hp.lr_r_x), p_lr, ub,
									   R->m_stream))
					Fail(std::string("multi-GPU fused UPML L->R H2D: ") + gpu_status_message());
				p_lr += ue;
			}
		}

		const float* p_rl = m_stage_rl[buf][r];
		if (!m_failed && !gpu_set_device(L->m_device))
		{
			Fail(std::string("cannot use GPU device: ") + gpu_status_message());
			return;
		}
		for (unsigned int c = 0; c < 3 && !m_failed; ++c)
		{
			if (!gpu_memcpy_h2d(L->d_volt + c * comp_l + l_recv_off, p_rl, two_plane_bytes, L->m_stream))
				Fail(std::string("multi-GPU fused R->L H2D: ") + gpu_status_message());
			p_rl += 2 * plane_elems;
			if (!m_failed && !gpu_memcpy_h2d(L->d_curr + c * comp_l + l_recv_off, p_rl, two_plane_bytes, L->m_stream))
				Fail(std::string("multi-GPU fused R->L H2D: ") + gpu_status_message());
			p_rl += 2 * plane_elems;
		}
		for (size_t p = 0; p < pairs.size() && !m_failed; ++p)
		{
			const UPMLHaloPair& hp = pairs[p];
			if (hp.rl_nx == 0)
				continue;
			const size_t ue = (size_t)hp.rl_nx * hp.plane_elems;
			const size_t ub = ue * sizeof(float);
			for (unsigned int c = 0; c < 3 && !m_failed; ++c)
			{
				if (!gpu_memcpy_h2d(gpu_upml_flux_ptr(L->m_upml, 0, L->m_upml_vp, hp.l_slab, c, hp.rl_l_x), p_rl, ub,
									L->m_stream))
					Fail(std::string("multi-GPU fused UPML R->L H2D: ") + gpu_status_message());
				p_rl += ue;
				if (!m_failed
					&& !gpu_memcpy_h2d(gpu_upml_flux_ptr(L->m_upml, 1, L->m_upml_cp, hp.l_slab, c, hp.rl_l_x), p_rl, ub,
									   L->m_stream))
					Fail(std::string("multi-GPU fused UPML R->L H2D: ") + gpu_status_message());
				p_rl += ue;
			}
		}
	}
}

bool Engine_GPU::StepMultiGPUFused(bool two_step)
{
	const size_t D = 1 + m_mgpu_peers.size();
	auto rank_at = [&](size_t r) -> Engine_GPU* { return (r == 0) ? this : m_mgpu_peers[r - 1]; };

	// Launch StepFused2 or StepFused1 on every rank in parallel (peers before rank 0
	// so SteadyState probe records on peers are queued before rank 0's eval).
	for (size_t idx = D; idx > 0 && !m_failed; --idx)
	{
		const size_t r = idx - 1;
		Engine_GPU* rk = rank_at(r);
		if (!gpu_set_device(rk->m_device))
		{
			Fail(std::string("cannot use GPU device: ") + gpu_status_message());
			return false;
		}
		bool ok = two_step ? rk->StepFused2(false) : rk->StepFused1(false);
		if (!ok || rk->m_failed)
			Fail("multi-GPU rank " + std::to_string(r) + " failed during fused step");
	}
	if (m_failed)
		return false;

	ExchangeFusedHalo();
	return !m_failed;
}

bool Engine_GPU::SetupCMG(std::string& err)
{
	if (!m_Op_CMG)
		return true;
	const unsigned base_ny = numLines[1];
	std::vector<float> w_v_2p[2], w_v_2pp[2], w_i_2p[2], w_i_2pp[2];
	for (int d = 0; d < 2; ++d)
	{
		w_v_2p[d].resize(base_ny);
		w_v_2pp[d].resize(base_ny);
		w_i_2p[d].resize(base_ny);
		w_i_2pp[d].resize(base_ny);
		for (unsigned j = 0; j < base_ny; ++j)
		{
			w_v_2p[d][j] = m_Op_CMG->f4_interpol_v_2p[d][j].f[0];
			w_v_2pp[d][j] = m_Op_CMG->f4_interpol_v_2pp[d][j].f[0];
			w_i_2p[d][j] = m_Op_CMG->f4_interpol_i_2p[d][j].f[0];
			w_i_2pp[d][j] = m_Op_CMG->f4_interpol_i_2pp[d][j].f[0];
		}
	}
	m_cmg = gpu_cmg_create(base_ny,
						   m_Op_CMG->m_interpol_pos_v_2p[0], w_v_2p[0].data(),
						   m_Op_CMG->m_interpol_pos_v_2pp[0], w_v_2pp[0].data(),
						   m_Op_CMG->m_interpol_pos_v_2p[1], w_v_2p[1].data(),
						   m_Op_CMG->m_interpol_pos_v_2pp[1], w_v_2pp[1].data(),
						   m_Op_CMG->m_interpol_pos_i_2p[0], w_i_2p[0].data(),
						   m_Op_CMG->m_interpol_pos_i_2pp[0], w_i_2pp[0].data(),
						   m_Op_CMG->m_interpol_pos_i_2p[1], w_i_2p[1].data(),
						   m_Op_CMG->m_interpol_pos_i_2pp[1], w_i_2pp[1].data(),
						   m_stream);
	if (!m_cmg)
	{
		err = std::string("uploading cylindrical multigrid tables failed: ") + gpu_status_message();
		return false;
	}
	m_device_bytes += gpu_cmg_device_bytes(m_cmg);

	Operator_Cylinder* innerOp = m_Op_CMG->GetInnerOperator();
	m_cmg_inner = Engine_GPU::New(innerOp, m_stream, m_device);
	if (!m_cmg_inner)
	{
		err = "creating inner cylindrical multigrid GPU engine failed";
		return false;
	}
	innerOp->SetEngine(m_cmg_inner);
	if (g_settings.GetVerboseLevel() > 0)
		cout << "GPU engine: cylindrical multigrid level " << m_Op_CMG->GetMultiGridLevel()
			 << " coupled at split r=" << m_Op_CMG->GetSplitPos() << endl;
	return true;
}

bool Engine_GPU::StepVoltHalf(bool capturing)
{
	(void)capturing;
	DoPreVoltageUpdates();
	if (!m_failed)
		UpdateVoltages(0, numLines[0]);
	if (!m_failed)
	{
		DoPostVoltageUpdates();
		Apply2Voltages();
	}
	if (!m_failed && m_cmg_inner)
	{
		if (!m_cmg_inner->StepVoltHalf(capturing))
			Fail("inner cylindrical multigrid voltage step failed");
		else if (!gpu_cmg_sync_volt(m_grid, d_volt, m_cmg_inner->m_grid, m_cmg_inner->d_volt,
									m_Op_CMG->GetSplitPos() - 1, m_stream))
			Fail(std::string("cylindrical multigrid voltage sync: ") + gpu_status_message());
	}
	return !m_failed;
}

bool Engine_GPU::StepCurrHalf(bool capturing)
{
	(void)capturing;
	DoPreCurrentUpdates();
	if (!m_failed)
		UpdateCurrents(0, numLines[0] - 1);
	if (!m_failed)
	{
		DoPostCurrentUpdates();
		Apply2Current();
	}
	if (!m_failed && m_cmg_inner)
	{
		if (!m_cmg_inner->StepCurrHalf(capturing))
			Fail("inner cylindrical multigrid current step failed");
		else if (!gpu_cmg_interp_curr(m_cmg, m_grid, d_curr, m_cmg_inner->m_grid, m_cmg_inner->d_curr,
									  m_Op_CMG->GetSplitPos() - 2, m_Op_CMG->GetSplitPos() - 1, m_stream))
			Fail(std::string("cylindrical multigrid current sync: ") + gpu_status_message());
	}
	return !m_failed;
}

void Engine_GPU::AdvanceTSRecursive(unsigned int delta)
{
	numTS += delta;
	if (m_cmg_inner)
		m_cmg_inner->AdvanceTSRecursive(delta);
}

void Engine_GPU::SyncCMGToBase()
{
	if (!m_cmg_inner || m_failed)
		return;
	m_cmg_inner->SyncCMGToBase();
	if (m_cmg_inner->Failed())
	{
		Fail("inner cylindrical multigrid sync failed");
		return;
	}
	const unsigned int sp = m_Op_CMG->GetSplitPos();
	if (sp > 1 && !gpu_cmg_interp_volt(m_cmg, m_grid, d_volt, m_cmg_inner->m_grid, m_cmg_inner->d_volt, 0, sp - 1, m_stream))
		Fail(std::string("cylindrical multigrid volt interpolation: ") + gpu_status_message());
	if (!m_failed && sp > 2
		&& !gpu_cmg_interp_curr(m_cmg, m_grid, d_curr, m_cmg_inner->m_grid, m_cmg_inner->d_curr, 0, sp - 2, m_stream))
		Fail(std::string("cylindrical multigrid curr interpolation: ") + gpu_status_message());
}

bool Engine_GPU::UpdateFootprintRecursive()
{
	if (!UpdateFootprint())
		return false;
	if (m_cmg_inner && !m_cmg_inner->UpdateFootprintRecursive())
		return false;
	return true;
}

bool Engine_GPU::QueueMirrorRefreshRecursive()
{
	bool ok = QueueMirrorRefresh();
	if (ok && m_cmg_inner)
		ok = m_cmg_inner->QueueMirrorRefreshRecursive();
	return ok;
}

void Engine_GPU::FinishMirrorRefreshRecursive()
{
	FinishMirrorRefresh();
	if (m_cmg_inner)
		m_cmg_inner->FinishMirrorRefreshRecursive();
}

bool Engine_GPU::StepSplit(bool capturing)
{
	if (m_cmg_inner)
	{
		if (!StepVoltHalf(capturing) || !StepCurrHalf(capturing))
			return false;
		if (capturing)
			++m_graph_ts_offset;
		else
			AdvanceTSRecursive(1);
		return true;
	}
	if (capturing)
	{
		DoPreVoltageUpdates();
		if (!m_failed)
			UpdateVoltages(0, numLines[0]);
		if (!m_failed)
		{
			DoPostVoltageUpdates();
			Apply2Voltages();
		}
		if (!m_failed)
			DoPreCurrentUpdates();
		if (!m_failed)
			UpdateCurrents(0, numLines[0] - 1);
		if (!m_failed)
		{
			DoPostCurrentUpdates();
			Apply2Current();
		}
		if (m_failed)
			return false;
		++m_graph_ts_offset;
		return true;
	}
	const unsigned int ts = numTS;
	Engine::IterateTS(1);
	if (m_failed)
	{
		numTS = ts;
		return false;
	}
	return true;
}

gpu_graph_exec_t Engine_GPU::GetOrCaptureGraph(unsigned long long key, unsigned int block_steps)
{
	for (size_t i = 0; i < m_graphs.size(); ++i)
		if (m_graphs[i].key == key && m_graphs[i].steps == block_steps)
			return m_graphs[i].exec;

	if (!gpu_stream_begin_capture(m_stream))
	{
		Fail(std::string("begin graph capture: ") + gpu_status_message());
		return NULL;
	}
	m_graph_capturing = true;
	m_graph_ts_offset = 0;
	for (unsigned int s = 0; s < block_steps && !m_failed;)
	{
		if (m_fused2)
		{
			StepFused2(true);
			s += 2;
		}
		else if (m_fused)
		{
			StepFused1(true);
			++s;
		}
		else
		{
			StepSplit(true);
			++s;
		}
	}
	if (!m_failed && !gpu_ts_add(m_d_ts, block_steps, m_stream))
		Fail(std::string("graph timestep increment: ") + gpu_status_message());
	m_graph_capturing = false;
	m_graph_ts_offset = 0;

	gpu_graph_t g = NULL;
	if (!gpu_stream_end_capture(m_stream, &g))
	{
		Fail(std::string("end graph capture: ") + gpu_status_message());
		return NULL;
	}
	if (m_failed)
	{
		gpu_graph_destroy(g);
		return NULL;
	}
	gpu_graph_exec_t exec = NULL;
	if (!gpu_graph_instantiate(&exec, g))
	{
		gpu_graph_destroy(g);
		Fail(std::string("instantiate graph: ") + gpu_status_message());
		return NULL;
	}
	gpu_graph_destroy(g);

	if (m_graphs.size() >= 12)
	{
		gpu_graph_exec_destroy(m_graphs.front().exec);
		m_graphs.erase(m_graphs.begin());
	}
	GraphEntry entry = {key, block_steps, exec};
	m_graphs.push_back(entry);
	return exec;
}

bool Engine_GPU::IterateTS(unsigned int iterTS)
{
	if (iterTS > 0 && !m_failed && !m_pending.empty())
	{
		std::string list;
		for (size_t n = 0; n < m_pending.size(); ++n)
			list += (n ? ", " : "") + m_pending[n];
		Fail("this build of the GPU engine has no device update for: " + list + "; stopping at timestep "
			 + std::to_string(numTS));
	}
	if (!m_failed && !gpu_set_device(m_device))
		Fail(std::string("cannot use GPU device: ") + gpu_status_message());
	if (!m_failed && !UpdateFootprintRecursive())
		Fail(std::string("uploading the mirror footprint failed: ") + gpu_status_message());

	for (unsigned int n = 0; n < iterTS && !m_failed;)
	{
		const unsigned int rem = iterTS - n;
		if (!m_mgpu_peers.empty())
		{
			if (m_mgpu_fused2)
			{
				const bool do2 = (rem >= 2) && (long long)numTS != m_fault_ts && (long long)(numTS + 1) != m_fault_ts
								 && !IsSteadyStateEval(numTS) && !IsSteadyStateEval(numTS + 1);
				if (StepMultiGPUFused(do2))
					n += do2 ? 2u : 1u;
			}
			else if (StepMultiGPU())
				++n;
			continue;
		}
		if (m_graph_mode != GRAPH_OFF && m_graph_block > 0 && rem >= std::max(2u, m_graph_block))
		{
			const unsigned int barrier = NextGraphBarrier(numTS);
			const unsigned int safe = (barrier > numTS) ? (barrier - numTS) : 0u;
			const unsigned int avail = std::min(rem, safe);
			if (avail >= std::max(2u, m_graph_block))
			{
				const unsigned int max_block = std::max(24u, m_graph_block);
				const unsigned int block_steps = (std::min(avail, max_block) / m_graph_block) * m_graph_block;
				const unsigned int blocks = avail / block_steps;
				if (blocks > 0 && block_steps >= 2u)
				{
					const unsigned long long key = CurrentGraphKey();
					gpu_graph_exec_t exec = GetOrCaptureGraph(key, block_steps);
					if (exec && !m_failed)
					{
						if (!gpu_ts_set(m_d_ts, numTS, m_stream))
							Fail(std::string("setting device timestep: ") + gpu_status_message());
						for (unsigned int b = 0; b < blocks && !m_failed; ++b)
							if (!gpu_graph_launch(exec, m_stream))
								Fail(std::string("launching captured graph: ") + gpu_status_message());
						if (!m_failed)
						{
							const unsigned int adv = blocks * block_steps;
							numTS += adv;
							n += adv;
						}
					}
					continue;
				}
			}
		}

		if (m_fused)
		{
			if (m_fused2 && (rem >= 2) && (long long)numTS != m_fault_ts && (long long)(numTS + 1) != m_fault_ts
				&& !IsSteadyStateEval(numTS) && !IsSteadyStateEval(numTS + 1))
			{
				if (StepFused2(false))
					n += 2;
			}
			else
			{
				if (StepFused1(false))
					++n;
			}
		}
		else
		{
			if (StepSplit(false))
				++n;
		}
	}
	return ChunkEnd();
}

bool Engine_GPU::ChunkEnd()
{
	if (m_failed)
		return false;
	if (m_cmg_inner)
	{
		SyncCMGToBase();
		if (m_failed)
			return false;
	}
	bool queued = QueueMirrorRefreshRecursive();
	// Execution errors of the kernels surface here.
	bool sync_ok = true;
	if (!m_mgpu_peers.empty())
	{
		const size_t D = 1 + m_mgpu_peers.size();
		for (size_t r = 0; r < D; ++r)
		{
			Engine_GPU* rk = (r == 0) ? this : m_mgpu_peers[r - 1];
			if (!gpu_set_device(rk->m_device) || !gpu_stream_sync(rk->m_stream)
				|| (rk->m_halo_stream_valid && !gpu_stream_sync(rk->m_halo_stream)))
				sync_ok = false;
		}
		gpu_set_device(m_device);
		m_mgpu_i_halo_pending = false;
		m_mgpu_v_halo_pending = false;
	}
	else
		sync_ok = gpu_stream_sync(m_stream);
	if (!sync_ok)
	{
		Fail(std::string("the device failed before timestep ") + std::to_string(numTS) + ": "
			 + gpu_status_message());
		return false;
	}
	if (!queued)
	{
		Fail(std::string("reading the fields back failed at timestep ") + std::to_string(numTS) + ": "
			 + gpu_status_message());
		return false;
	}
	FinishMirrorRefreshRecursive();
	return true;
}

bool Engine_GPU::SetupMirror(std::string& err)
{
	if (m_is_mgpu_peer)
	{
		if (m_mirror == MIRROR_FOOTPRINT)
		{
			m_gather = gpu_gather_create();
			if (!m_gather)
			{
				err = std::string("setting up peer mirror gather failed: ") + gpu_status_message();
				return false;
			}
			m_device_bytes += gpu_gather_device_bytes(m_gather);
		}
		return true;
	}
	// The mirror equals the device at timestep 0 (both are zero), so the
	// processing at timestep 0 reads current values wherever it reads.
	for (int f = 0; f < 2; ++f)
	{
		MirrorField& m = m_mf[f];
		m.valid_ts = numTS;
		m.whole = (m_mirror == MIRROR_FULL);
		m.list.clear();
		m.fresh.clear();
		m.bits.clear();
	}
	if (!gpu_event_create(&m_mirror_ev[0]) || !gpu_event_create(&m_mirror_ev[1]))
	{
		err = std::string("creating the mirror timing events failed: ") + gpu_status_message();
		return false;
	}
	if (m_mirror == MIRROR_FULL)
		return true;

	size_t values = (size_t)3 * numLines[0] * numLines[1] * numLines[2];
	for (int f = 0; f < 2; ++f)
	{
		MirrorField& m = m_mf[f];
		m.bits.assign((values + 63) / 64, 0);
		// The gather indexes the device array with 32 bits.
		if (gpu_core_array_size(m_grid) > std::numeric_limits<unsigned int>::max())
			m.whole = true;
	}
	// Run the gather kernel once, so that the first chunk end does not pay
	// for loading it.
	unsigned int zero = 0;
	m_gather = gpu_gather_create();
	if (!m_gather || !gpu_gather_set(m_gather, &zero, 1, 0, 1, m_stream)
		|| !gpu_gather_launch(m_gather, d_volt, d_curr, m_stream) || !gpu_stream_sync(m_stream)
		|| !gpu_gather_set(m_gather, NULL, 0, 0, 1, m_stream))
	{
		err = std::string("setting up the mirror gather failed: ") + gpu_status_message();
		return false;
	}
	m_device_bytes += gpu_gather_device_bytes(m_gather);
	m_mstats.bitmap_bytes = 2 * m_mf[0].bits.size() * sizeof(unsigned long long);
	if (g_settings.GetVerboseLevel() > 0)
	{
		std::ostringstream msg;	// leaves cout's format alone
		msg << "GPU engine: host mirror: footprint mode, bitmap " << m_mstats.bitmap_bytes << " bytes ("
			<< std::fixed << std::setprecision(2) << m_mstats.bitmap_bytes / 1048576.0 << " MiB) for "
			<< 2 * values << " values";
		cout << msg.str() << endl;
	}
	return true;
}

bool Engine_GPU::UpdateFootprint()
{
	if (m_mirror != MIRROR_FOOTPRINT || (m_mf[0].fresh.empty() && m_mf[1].fresh.empty()))
		return true;
	const size_t values = (size_t)3 * numLines[0] * numLines[1] * numLines[2];
	for (int f = 0; f < 2; ++f)
	{
		MirrorField& m = m_mf[f];
		if (m.fresh.empty())
			continue;
		// fresh holds each value once (the bitmap filters repeats).
		std::sort(m.fresh.begin(), m.fresh.end());
		std::vector<unsigned int> merged(m.list.size() + m.fresh.size());
		std::merge(m.list.begin(), m.list.end(), m.fresh.begin(), m.fresh.end(), merged.begin());
		m.list.swap(merged);
		std::vector<unsigned int>().swap(m.fresh);
		if (!m.whole && m.list.size() > values / 4)
			m.whole = true;	// cheaper to copy the field than to gather and scatter it
		if (m.whole)
			std::vector<unsigned int>().swap(m.list);	// the footprint only grows: stays whole
	}

	if (!m_mgpu_peers.empty())
	{
		const size_t D = 1 + m_mgpu_peers.size();
		const size_t nyz = (size_t)numLines[1] * numLines[2];
		for (size_t r = 0; r < D; ++r)
		{
			Engine_GPU* rk = (r == 0) ? this : m_mgpu_peers[r - 1];
			rk->m_rank_list[0].clear();
			rk->m_rank_list[1].clear();
		}
		for (int f = 0; f < 2; ++f)
		{
			for (size_t t = 0; t < m_mf[f].list.size(); ++t)
			{
				const unsigned int idx = m_mf[f].list[t];
				const unsigned int gx = (unsigned int)((idx / nyz) % numLines[0]);
				for (size_t r = 0; r < D; ++r)
				{
					Engine_GPU* rk = (r == 0) ? this : m_mgpu_peers[r - 1];
					if (rk->OwnsGlobalX(gx))
					{
						rk->m_rank_list[f].push_back(idx);
						break;
					}
				}
			}
		}
		for (size_t r = 0; r < D; ++r)
		{
			Engine_GPU* rk = (r == 0) ? this : m_mgpu_peers[r - 1];
			std::vector<unsigned int> dev;
			dev.reserve(rk->m_rank_list[0].size() + rk->m_rank_list[1].size());
			for (int f = 0; f < 2; ++f)
				for (size_t t = 0; t < rk->m_rank_list[f].size(); ++t)
				{
					const size_t idx = rk->m_rank_list[f][t];
					const unsigned int k = (unsigned int)(idx % numLines[2]);
					const size_t q0 = idx / numLines[2];
					const unsigned int j = (unsigned int)(q0 % numLines[1]);
					const size_t q1 = q0 / numLines[1];
					const unsigned int gx = (unsigned int)(q1 % numLines[0]);
					const unsigned int n = (unsigned int)(q1 / numLines[0]);
					const unsigned int lx = rk->GlobalToLocalX(gx);
					dev.push_back((unsigned int)gpu_core_index(rk->m_grid, n, lx, j, k));
				}
			if (!gpu_set_device(rk->m_device))
				return false;
			m_device_bytes -= gpu_gather_device_bytes(rk->m_gather);
			if (!gpu_gather_set(rk->m_gather, dev.empty() ? NULL : dev.data(), rk->m_rank_list[0].size(),
								rk->m_rank_list[1].size(), gpu_core_array_size(rk->m_grid), rk->m_stream))
				return false;
			m_device_bytes += gpu_gather_device_bytes(rk->m_gather);
		}
		gpu_set_device(m_device);
		m_mstats.list_bytes = (m_mf[0].list.capacity() + m_mf[1].list.capacity()) * sizeof(unsigned int);
		m_mstats.whole[0] = m_mf[0].whole;
		m_mstats.whole[1] = m_mf[1].whole;
		return true;
	}

	// mirror index ((n*nx + i)*ny + j)*nz + k -> device index row*nzp + k
	std::vector<unsigned int> dev;
	dev.reserve(m_mf[0].list.size() + m_mf[1].list.size());
	for (int f = 0; f < 2; ++f)
		for (size_t t = 0; t < m_mf[f].list.size(); ++t)
		{
			unsigned int idx = m_mf[f].list[t];
			dev.push_back((idx / numLines[2]) * m_grid.nzp + idx % numLines[2]);
		}
	m_device_bytes -= gpu_gather_device_bytes(m_gather);
	if (!gpu_gather_set(m_gather, dev.data(), m_mf[0].list.size(), m_mf[1].list.size(), gpu_core_array_size(m_grid),
						m_stream))
		return false;
	m_device_bytes += gpu_gather_device_bytes(m_gather);
	m_mstats.list_bytes = (m_mf[0].list.capacity() + m_mf[1].list.capacity()) * sizeof(unsigned int);
	m_mstats.whole[0] = m_mf[0].whole;
	m_mstats.whole[1] = m_mf[1].whole;
	return true;
}

bool Engine_GPU::QueueFieldCopyRank(int f, float* host_dst) const
{
	if (!gpu_set_device(m_device))
		return false;
	const unsigned int owned_nx = m_slab_x1 - m_slab_x0;
	const size_t rows = (size_t)owned_nx * m_grid.ny;
	const size_t width = (size_t)m_grid.nz * sizeof(float);
	const size_t spitch = (size_t)m_grid.nzp * sizeof(float);
	const float* dev_base = f ? d_curr : d_volt;
	const size_t dev_comp = (size_t)m_grid.nx * m_grid.ny * m_grid.nzp;
	const size_t host_comp = (size_t)numLines[0] * numLines[1] * numLines[2];
	const size_t dev_xoff = (size_t)m_slab_left_halo * m_grid.ny * m_grid.nzp;
	const size_t host_xoff = (size_t)m_slab_x0 * numLines[1] * numLines[2];
	for (unsigned int n = 0; n < 3; ++n)
	{
		float* dst = host_dst + n * host_comp + host_xoff;
		const float* src = dev_base + n * dev_comp + dev_xoff;
		bool ok = (m_grid.nzp == m_grid.nz)
					  ? gpu_memcpy_d2h(dst, src, rows * width, m_stream)
					  : gpu_memcpy2d_d2h(dst, width, src, spitch, width, rows, m_stream);
		if (!ok)
			return false;
	}
	return true;
}

bool Engine_GPU::QueueFieldCopy(int f) const
{
	if (!m_mgpu_peers.empty())
	{
		float* host_dst = (f ? curr_ptr : volt_ptr)->data();
		const size_t D = 1 + m_mgpu_peers.size();
		for (size_t r = 0; r < D; ++r)
		{
			const Engine_GPU* rk = (r == 0) ? this : m_mgpu_peers[r - 1];
			if (!rk->QueueFieldCopyRank(f, host_dst))
				return false;
		}
		return gpu_set_device(m_device);
	}
	// When rows are unpadded (nzp == nz), a single contiguous 1D copy avoids
	// 2D pitch overhead over hundreds of thousands of rows.
	size_t rows = (size_t)3 * m_grid.nx * m_grid.ny;
	size_t width = (size_t)m_grid.nz * sizeof(float);
	if (m_grid.nzp == m_grid.nz)
		return gpu_memcpy_d2h((f ? curr_ptr : volt_ptr)->data(), f ? d_curr : d_volt, rows * width, m_stream);
	size_t spitch = (size_t)m_grid.nzp * sizeof(float);
	return gpu_memcpy2d_d2h((f ? curr_ptr : volt_ptr)->data(), width, f ? d_curr : d_volt, spitch, width, rows,
							m_stream);
}

bool Engine_GPU::QueueMirrorRefresh()
{
	m_chunk_bytes = 0;
	const size_t field_bytes = (size_t)3 * numLines[0] * numLines[1] * numLines[2] * sizeof(float);
	if (!gpu_set_device(m_device) || !gpu_event_record(m_mirror_ev[0], m_stream))
		return false;
	for (int f = 0; f < 2; ++f)
		if (m_mf[f].whole)
		{
			if (!QueueFieldCopy(f))
				return false;
			m_chunk_bytes += field_bytes;
		}
	if (!m_mgpu_peers.empty())
	{
		const size_t D = 1 + m_mgpu_peers.size();
		for (size_t r = 0; r < D; ++r)
		{
			Engine_GPU* rk = (r == 0) ? this : m_mgpu_peers[r - 1];
			if (rk->m_gather)
			{
				if (!gpu_set_device(rk->m_device)
					|| !gpu_gather_launch(rk->m_gather, rk->d_volt, rk->d_curr, rk->m_stream))
					return false;
				m_chunk_bytes += (gpu_gather_count(rk->m_gather, 0) + gpu_gather_count(rk->m_gather, 1))
								 * sizeof(float);
			}
		}
		if (!gpu_set_device(m_device))
			return false;
	}
	else if (m_gather)
	{
		if (!gpu_gather_launch(m_gather, d_volt, d_curr, m_stream))
			return false;
		m_chunk_bytes += (gpu_gather_count(m_gather, 0) + gpu_gather_count(m_gather, 1)) * sizeof(float);
	}
	return gpu_event_record(m_mirror_ev[1], m_stream);
}

void Engine_GPU::FinishMirrorRefresh()
{
	// The stream is synchronized: the copies and the gather are done.
	auto t0 = std::chrono::steady_clock::now();
	if (!m_mgpu_peers.empty())
	{
		for (int f = 0; f < 2; ++f)
			if (m_mf[f].whole)
				m_mf[f].valid_ts = numTS;
		const size_t D = 1 + m_mgpu_peers.size();
		for (size_t r = 0; r < D; ++r)
		{
			const Engine_GPU* rk = (r == 0) ? this : m_mgpu_peers[r - 1];
			const float* src = gpu_gather_result(rk->m_gather);
			for (int f = 0; f < 2; ++f)
			{
				float* dst = (f ? curr_ptr : volt_ptr)->data();
				const unsigned int* idx = rk->m_rank_list[f].data();
				for (size_t t = 0, n = rk->m_rank_list[f].size(); t < n; ++t)
					dst[idx[t]] = src[t];
				src += rk->m_rank_list[f].size();
			}
		}
	}
	else
	{
		const float* src = gpu_gather_result(m_gather);
		for (int f = 0; f < 2; ++f)
		{
			MirrorField& m = m_mf[f];
			if (m.whole)
				m.valid_ts = numTS;
			// scatter the gathered values into the mirror
			float* dst = (f ? curr_ptr : volt_ptr)->data();
			const unsigned int* idx = m.list.data();
			for (size_t t = 0, n = m.list.size(); t < n; ++t)
				dst[idx[t]] = src[t];
			src += m.list.size();
		}
	}

	float dev_ms = 0;
	if (!gpu_event_elapsed_ms(m_mirror_ev[0], m_mirror_ev[1], &dev_ms))
	{
		gpu_status_clear();	// timing only; not worth failing the run
		dev_ms = 0;
	}
	double host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
	double ms = dev_ms + host_ms;
	++m_mstats.chunks;
	m_mstats.last_bytes = m_chunk_bytes;
	m_mstats.max_bytes = std::max(m_mstats.max_bytes, m_chunk_bytes);
	m_mstats.sum_ms += ms;
	m_mstats.max_ms = std::max(m_mstats.max_ms, ms);
	m_mstats.sum_device_ms += dev_ms;
	m_mstats.sum_host_ms += host_ms;
	if (g_settings.GetVerboseLevel() > 1)
	{
		std::ostringstream msg;
		msg << "GPU engine: chunk end at timestep " << numTS << ": mirror D2H " << m_chunk_bytes << " bytes (";
		for (int f = 0; f < 2; ++f)
		{
			const MirrorField& m = m_mf[f];
			msg << (f ? ", curr " : "volt ");
			if (m.whole)
				msg << "whole field";
			else
				msg << m.list.size() << " gathered";
		}
		msg << ") in " << std::fixed << std::setprecision(3) << ms << " ms (device " << dev_ms << ", host "
			<< host_ms << ")";
		cout << msg.str() << endl;
	}
}

void Engine_GPU::FootprintMiss(int f, unsigned int idx) const
{
	MirrorField& m = m_mf[f];
	if (m.valid_ts != (long long)numTS)
	{
		// The mirror is not current here: copy the whole field now (the
		// device is idle between chunks).
		bool ok = !m_failed && gpu_set_device(m_device) && QueueFieldCopy(f);
		if (ok)
		{
			if (!m_mgpu_peers.empty())
			{
				const size_t D = 1 + m_mgpu_peers.size();
				for (size_t r = 0; ok && r < D; ++r)
				{
					const Engine_GPU* rk = (r == 0) ? this : m_mgpu_peers[r - 1];
					ok = gpu_set_device(rk->m_device) && gpu_stream_sync(rk->m_stream);
				}
				gpu_set_device(m_device);
			}
			else
				ok = gpu_stream_sync(m_stream);
		}
		if (!m_failed && !ok)
			Fail(std::string("reading the fields back failed at timestep ") + std::to_string(numTS) + ": "
				 + gpu_status_message());
		m.valid_ts = numTS;
		++m_mstats.miss_copies;
		if (!m_miss_warned)
		{
			m_miss_warned = true;
			cerr << "Engine_GPU: Warning: at timestep " << numTS << " the processing read "
				 << (f ? "current" : "voltage") << " values outside the footprint it read at timestep 0"
				 << " (a probe or dump with a start time?); the whole field was copied to the host for it,"
				 << " and the values are gathered from now on. Further misses are only counted." << endl;
		}
	}
	m.bits[idx >> 6] |= 1ULL << (idx & 63);
	m.fresh.push_back(idx);
	++m_mstats.footprint[f];
}

void Engine_GPU::PrintMirrorStats() const
{
	if (m_mstats_printed || m_mstats.chunks == 0)
		return;
	if (g_settings.GetVerboseLevel() < 1 && m_mstats.miss_copies == 0)
		return;
	m_mstats_printed = true;
	std::ostringstream s;
	s << std::fixed << std::setprecision(3);
	s << "GPU engine: host mirror (" << (m_mirror == MIRROR_FULL ? "full" : "footprint") << "): "
	  << m_mstats.chunks << " chunk ends, D2H up to " << m_mstats.max_bytes << " bytes, chunk-end mean "
	  << m_mstats.sum_ms / m_mstats.chunks << " ms, max " << m_mstats.max_ms << " ms (device mean "
	  << m_mstats.sum_device_ms / m_mstats.chunks << " ms, host mean " << m_mstats.sum_host_ms / m_mstats.chunks
	  << " ms)";
	if (m_mirror == MIRROR_FOOTPRINT)
	{
		s << "; footprint " << m_mstats.footprint[0] << (m_mstats.whole[0] ? " (whole field)" : "")
		  << " volt + " << m_mstats.footprint[1] << (m_mstats.whole[1] ? " (whole field)" : "")
		  << " curr values, bitmap " << m_mstats.bitmap_bytes << " bytes, lists " << m_mstats.list_bytes
		  << " bytes; " << m_mstats.miss_copies << " whole-field copies after footprint misses";
	}
	cout << s.str() << endl;
}

void Engine_GPU::UpdateVoltages(unsigned int startX, unsigned int numX)
{
	UNUSED(startX);
	UNUSED(numX);
	if (m_failed)
		return;
	if ((long long)numTS == m_fault_ts)
	{
		gpu_inject_fault(m_stream);
		Fail(std::string("injected device error (OPENEMS_GPU_FAULT) at timestep ") + std::to_string(numTS) + ": "
			 + gpu_status_message());
		return;
	}
	if (!gpu_core_update_volt(m_grid, d_volt, d_curr, m_coeff, m_stream, m_upml))
		Fail(std::string("voltage update: ") + gpu_status_message());
}

void Engine_GPU::UpdateCurrents(unsigned int startX, unsigned int numX)
{
	UNUSED(startX);
	UNUSED(numX);
	if (m_failed)
		return;
	if (!gpu_core_update_curr(m_grid, d_curr, d_volt, m_coeff, m_stream, m_upml))
		Fail(std::string("current update: ") + gpu_status_message());
}

void Engine_GPU::SetVolt(unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value)
{
	UNUSED(n); UNUSED(x); UNUSED(y); UNUSED(z); UNUSED(value);
	Fail("SetVolt called on the GPU engine (a CPU extension or processing tried to write a field)");
}

void Engine_GPU::SetVolt(unsigned int n, const unsigned int pos[3], FDTD_FLOAT value)
{
	SetVolt(n, pos[0], pos[1], pos[2], value);
}

void Engine_GPU::SetCurr(unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value)
{
	UNUSED(n); UNUSED(x); UNUSED(y); UNUSED(z); UNUSED(value);
	Fail("SetCurr called on the GPU engine (a CPU extension or processing tried to write a field)");
}

void Engine_GPU::SetCurr(unsigned int n, const unsigned int pos[3], FDTD_FLOAT value)
{
	SetCurr(n, pos[0], pos[1], pos[2], value);
}

void Engine_GPU::CalcFastEnergy(double* e, double* h) const
{
	// Called between chunks (IterateTS has synchronised the stream), so the
	// device fields are those of timestep numTS.
	if (!m_failed && !gpu_set_device(m_device))
		Fail(std::string("cannot use GPU device: ") + gpu_status_message());
	if (!m_failed && m_fault_energy)
	{
		m_fault_energy = false;
		gpu_inject_fault(m_stream);
		Fail(std::string("injected device error (OPENEMS_GPU_FAULT=energy) in the energy reduction at timestep ")
			 + std::to_string(numTS) + ": " + gpu_status_message());
	}
	double E = 0, H = 0;
	if (!m_failed)
	{
		if (!m_mgpu_peers.empty())
		{
			const size_t D = 1 + m_mgpu_peers.size();
			for (size_t r = 0; r < D && !m_failed; ++r)
			{
				const Engine_GPU* rk = (r == 0) ? this : m_mgpu_peers[r - 1];
				double er = 0, hr = 0;
				if (!gpu_set_device(rk->m_device)
					|| !gpu_energy_sum(rk->m_energy, rk->d_volt, rk->d_curr, &er, &hr, rk->m_stream))
					Fail(std::string("energy reduction at timestep ") + std::to_string(numTS) + ": "
						 + gpu_status_message());
				else
				{
					E += er;
					H += hr;
				}
			}
			gpu_set_device(m_device);
		}
		else if (!gpu_energy_sum(m_energy, d_volt, d_curr, &E, &H, m_stream))
			Fail(std::string("energy reduction at timestep ") + std::to_string(numTS) + ": " + gpu_status_message());
	}
	if (!m_failed)
	{
		m_last_energy[0] = E;
		m_last_energy[1] = H;
	}
	*e = m_last_energy[0];
	*h = m_last_energy[1];
}

bool Engine_GPU::DownloadCoefficients(Operator_GPU::CoeffKind kind, float* dst) const
{
	if (m_device >= 0 && d_cidx[0] && gpu_set_device(m_device))
	{
		// expand the table of the kind's half step: rows of a[3], b[3]
		const int h = (kind == Operator_GPU::COEFF_VV || kind == Operator_GPU::COEFF_VI) ? 0 : 1;
		const int col = (kind == Operator_GPU::COEFF_VV || kind == Operator_GPU::COEFF_II) ? 0 : 3;
		const size_t cells = (size_t)m_grid.nx * m_grid.ny * m_grid.nzp;
		std::vector<float> rows((size_t)m_coeff.rows[h] * 6);
		std::vector<unsigned> idx(m_coeff.idx16[h] ? 0 : cells);
		std::vector<unsigned short> idx16(m_coeff.idx16[h] ? cells : 0);
		bool ok = gpu_memcpy_d2h(rows.data(), d_ctab[h], rows.size() * sizeof(float), m_stream)
				  && (m_coeff.idx16[h] ? gpu_memcpy_d2h(idx16.data(), d_cidx[h], cells * sizeof(unsigned short), m_stream)
									   : gpu_memcpy_d2h(idx.data(), d_cidx[h], cells * sizeof(unsigned), m_stream))
				  && gpu_stream_sync(m_stream);
		if (!ok)
			return false;
		for (size_t c = 0; c < cells; ++c)
		{
			const size_t r = m_coeff.idx16[h] ? idx16[c] : idx[c];
			if (r >= m_coeff.rows[h])
				return false;
			const bool pad = c % m_grid.nzp >= m_grid.nz;	// written as 0, like FlattenCoefficients
			for (int n = 0; n < 3; ++n)
				dst[n * cells + c] = pad ? 0.0f : rows[6 * r + col + n];
		}
		return true;
	}
	if (m_device < 0 || !d_coeff[kind] || !gpu_set_device(m_device))
		return false;
	return gpu_memcpy_d2h(dst, d_coeff[kind], gpu_core_array_size(m_grid) * sizeof(float), m_stream)
		   && gpu_stream_sync(m_stream);
}

bool Engine_GPU::DownloadFields(float* volt, float* curr) const
{
	if (!m_mgpu_peers.empty())
	{
		const size_t D = 1 + m_mgpu_peers.size();
		const size_t plane = (size_t)m_grid.ny * m_grid.nzp;
		const size_t global_comp = (size_t)numLines[0] * plane;
		for (size_t r = 0; r < D; ++r)
		{
			const Engine_GPU* rk = (r == 0) ? this : m_mgpu_peers[r - 1];
			if (rk->m_device < 0 || !rk->d_volt || !gpu_set_device(rk->m_device))
				return false;
			const size_t rk_comp = (size_t)rk->m_grid.nx * plane;
			const size_t bytes = (size_t)(rk->m_slab_x1 - rk->m_slab_x0) * plane * sizeof(float);
			const size_t src_off = (size_t)rk->m_slab_left_halo * plane;
			const size_t dst_off = (size_t)rk->m_slab_x0 * plane;
			for (unsigned int n = 0; n < 3; ++n)
				if (!gpu_memcpy_d2h(volt + n * global_comp + dst_off, rk->d_volt + n * rk_comp + src_off, bytes,
									rk->m_stream)
					|| !gpu_memcpy_d2h(curr + n * global_comp + dst_off, rk->d_curr + n * rk_comp + src_off, bytes,
									   rk->m_stream))
					return false;
			if (!gpu_stream_sync(rk->m_stream))
				return false;
		}
		return gpu_set_device(m_device);
	}
	if (m_device < 0 || !d_volt || !gpu_set_device(m_device))
		return false;
	size_t bytes = gpu_core_array_size(m_grid) * sizeof(float);
	return gpu_memcpy_d2h(volt, d_volt, bytes, m_stream) && gpu_memcpy_d2h(curr, d_curr, bytes, m_stream)
		   && gpu_stream_sync(m_stream);
}
