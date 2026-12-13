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

#include "processfields_fd_gpu.h"
#include "engine_gpu.h"
#include "engine_interface_gpu.h"
#include "FDTD/operator.h"
#include "Common/operator_base.h"
#include "tools/global.h"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>

using std::cout;
using std::cerr;
using std::endl;

namespace
{
double ms_since(std::chrono::steady_clock::time_point t0)
{
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::string mib(size_t bytes)
{
	std::ostringstream s;
	s << std::fixed << std::setprecision(1) << bytes / 1048576.0 << " MiB";
	return s.str();
}
}

ProcessFieldsFD_GPU::ProcessFieldsFD_GPU(Engine_Interface_Base* eng_if) : ProcessFieldsFD(eng_if)
{
	Engine_Interface_GPU* eif = dynamic_cast<Engine_Interface_GPU*>(eng_if);
	m_Eng_GPU = eif ? eif->GetEngineGPU() : NULL;
	m_fd = NULL;
	m_ev[0] = m_ev[1] = NULL;
	m_ev_pending = false;
	m_samples = 0;
	m_device_ms = m_host_ms = m_download_ms = 0;
}

ProcessFieldsFD_GPU::~ProcessFieldsFD_GPU()
{
	FreeDevice();
}

void ProcessFieldsFD_GPU::FreeDevice()
{
	if (m_fd && m_Eng_GPU)
		gpu_set_device(m_Eng_GPU->GetDevice());
	gpu_fd_destroy(m_fd);
	m_fd = NULL;
	for (int k = 0; k < 2; ++k)
	{
		gpu_event_destroy(m_ev[k]);
		m_ev[k] = NULL;
	}
	m_ev_pending = false;
}

std::string ProcessFieldsFD_GPU::HostPathReason() const
{
	if (!m_Eng_GPU)
		return "not run by the GPU engine";
	if (m_Eng_GPU->IsMultiGPU())
		return "multi-GPU mode";
	if (m_Eng_GPU->GetFDMode() == Engine_GPU::FD_HOST)
		return "OPENEMS_GPU_FD=host";
	if ((m_DumpType != E_FIELD_DUMP) && (m_DumpType != H_FIELD_DUMP) && (m_DumpType != J_FIELD_DUMP)
		&& (m_DumpType != D_FIELD_DUMP) && (m_DumpType != B_FIELD_DUMP) && (m_DumpType != ROTH_FIELD_DUMP))
		return "a " + GetFieldNameByType(m_DumpType) + " dump";
	if (m_SampleType == SUBSAMPLE)
		return "a sub-sampled box";
	if (m_SampleType == OPT_RESOLUTION)
		return "a box with an optimal resolution";
	if (m_Mesh_Type != CARTESIAN_MESH)
		return "a cylindrical mesh";
	switch (m_Eng_Interface->GetInterpolationType())
	{
	case Engine_Interface_Base::NO_INTERPOLATION:
	case Engine_Interface_Base::NODE_INTERPOLATE:
	case Engine_Interface_Base::CELL_INTERPOLATE:
		break;
	default:
		return "an unknown interpolation type";
	}
	return "";
}

bool ProcessFieldsFD_GPU::SetupDevice(std::string& err)
{
	const gpu_core_grid& g = m_Eng_GPU->GetGrid();
	const unsigned lines[3] = {g.nx, g.ny, g.nz};
	int field = 0;
	switch (m_DumpType)
	{
	case E_FIELD_DUMP:    field = 0; break;
	case H_FIELD_DUMP:    field = 1; break;
	case J_FIELD_DUMP:    field = 2; break;
	case D_FIELD_DUMP:    field = 3; break;
	case B_FIELD_DUMP:    field = 4; break;
	case ROTH_FIELD_DUMP: field = 5; break;
	default:
		err = "unsupported dump type";
		return false;
	}
	const bool is_dual = (field == 1 || field == 4);

	// Edge lengths per grid line, from the operator as the interface reads
	// them (a cartesian edge length depends on the position along its own
	// axis only), and the two-tap weights from them.
	std::vector<double> len[3], wa[3], wb[3], nw[3];
	gpu_fd_dump d;
	const Operator* op_fdtd = dynamic_cast<const Operator*>(Op);
	for (int n = 0; n < 3; ++n)
	{
		if (Op->GetNumberOfLines(n, true) != lines[n])
		{
			err = "the operator and the engine disagree about the grid";
			return false;
		}
		len[n].resize(lines[n]);
		wa[n].resize(lines[n]);
		wb[n].resize(lines[n]);
		if (field == 5)
			nw[n].resize(lines[n]);
		for (unsigned p = 0; p < lines[n]; ++p)
		{
			unsigned pos[3] = {0, 0, 0};
			pos[n] = p;
			len[n][p] = Op->GetEdgeLength(n, pos, is_dual);
			if (field == 5)
				nw[n][p] = op_fdtd ? op_fdtd->GetNodeWidth(n, pos, false) : Op->GetEdgeLength(n, pos, false);
		}
		gpu_fd_weights(is_dual ? 1 : 0, lines[n], len[n].data(), wa[n].data(), wb[n].data());
		d.num[n] = numLines[n];
		d.pos[n] = posLines[n];
		d.len[n] = len[n].data();
		d.wa[n] = wa[n].data();
		d.wb[n] = wb[n].data();
		d.nw[n] = (field == 5) ? nw[n].data() : NULL;
	}
	d.field = field;
	d.interp = (int)m_Eng_Interface->GetInterpolationType();
	d.freqs = (unsigned)m_FD_Samples.size();

	// Pack material sub-box (with 1-cell interpolation halo) for J, D, B.
	std::vector<float> mat_buf;
	if (field >= 2 && field <= 4 && op_fdtd)
	{
		// Operator::GetDiscMaterial type: 0 = epsR (D), 1 = kappa (J), 2 = mueR (B).
		const int mat_type = (field == 2) ? 1 : (field == 3 ? 0 : 2);
		unsigned lo[3], hi[3];
		for (int n = 0; n < 3; ++n)
		{
			unsigned mn = lines[n] - 1, mx = 0;
			for (unsigned k = 0; k < numLines[n]; ++k)
			{
				if (posLines[n][k] < mn) mn = posLines[n][k];
				if (posLines[n][k] > mx) mx = posLines[n][k];
			}
			lo[n] = (mn > 0) ? (mn - 1) : 0;
			hi[n] = (mx + 1 < lines[n]) ? (mx + 1) : (lines[n] - 1);
			d.mat_start[n] = lo[n];
			d.mat_num[n] = hi[n] - lo[n] + 1;
		}
		const size_t mc = (size_t)d.mat_num[0] * d.mat_num[1] * d.mat_num[2];
		mat_buf.resize(3 * mc);
		for (unsigned n = 0; n < 3; ++n)
			for (unsigned i = 0; i < d.mat_num[0]; ++i)
				for (unsigned j = 0; j < d.mat_num[1]; ++j)
					for (unsigned k = 0; k < d.mat_num[2]; ++k)
					{
						unsigned pos[3] = {lo[0] + i, lo[1] + j, lo[2] + k};
						mat_buf[((size_t)n * d.mat_num[0] + i) * d.mat_num[1] * d.mat_num[2]
								+ (size_t)j * d.mat_num[2] + k] =
							(float)op_fdtd->GetDiscMaterial(mat_type, (int)n, pos);
					}
		d.mat = mat_buf.data();
	}

	if (!gpu_set_device(m_Eng_GPU->GetDevice()))
	{
		err = std::string("cannot use the GPU device: ") + gpu_status_message();
		return false;
	}
	size_t need = gpu_fd_bytes_needed(g, d), free_b = 0, total_b = 0;
	if (!gpu_mem_info(&free_b, &total_b))
	{
		err = std::string("cannot query device memory: ") + gpu_status_message();
		return false;
	}
	if (m_Eng_GPU->FaultFDVRAM())
		free_b = 0;
	const size_t reserve = Engine_GPU::VRAMReserve();
	if (free_b <= reserve || need > free_b - reserve)
	{
		err = "its device buffers need " + mib(need) + ", the device has " + mib(free_b) + " free";
		return false;
	}
	m_fd = gpu_fd_create(g, d, m_Eng_GPU->GetStream());
	if (!m_fd || !gpu_event_create(&m_ev[0]) || !gpu_event_create(&m_ev[1]))
	{
		err = std::string("setting up its device buffers failed: ") + gpu_status_message();
		return false;
	}
	m_phasors.assign(2 * m_FD_Samples.size(), 0.0f);
	return true;
}

void ProcessFieldsFD_GPU::InitProcess()
{
	FreeDevice();
	m_samples = 0;
	m_device_ms = m_host_ms = m_download_ms = 0;

	// HDF5/VTK file, frequency attribute, host arrays m_FD_Fields
	ProcessFieldsFD::InitProcess();
	if (Enabled == false)
		return;

	std::string why = HostPathReason();
	if (why.empty())
	{
		std::string err;
		if (!SetupDevice(err))
		{
			FreeDevice();
			gpu_status_clear();	// not an engine error: the host path takes over
			cerr << "ProcessFieldsFD_GPU: Warning: dump '" << GetName() << "': " << err
				 << "; it accumulates on the host instead" << endl;
			why = err;
		}
	}
	if (g_settings.GetVerboseLevel() > 0)
	{
		std::ostringstream msg;
		msg << "GPU engine: FD dump '" << GetName() << "': ";
		if (m_fd)
			msg << "device accumulation, " << GetFieldNameByType(m_DumpType) << " "
				<< m_Eng_Interface->GetInterpolationTypeString() << ", 3 x " << numLines[0] << " x " << numLines[1]
				<< " x " << numLines[2] << " values, " << m_FD_Samples.size() << " frequencies, "
				<< mib(gpu_fd_device_bytes(m_fd));
		else
			msg << "host accumulation through the mirror (" << why << ")";
		cout << msg.str() << endl;
	}
}

void ProcessFieldsFD_GPU::CollectTiming()
{
	if (!m_ev_pending)
		return;
	m_ev_pending = false;
	float ms = 0;
	if (gpu_event_sync(m_ev[1]) && gpu_event_elapsed_ms(m_ev[0], m_ev[1], &ms))
		m_device_ms += ms;
	else
		gpu_status_clear();	// timing only; not worth failing the run
}

int ProcessFieldsFD_GPU::Process()
{
	if (!m_fd)
		return ProcessFieldsFD::Process();

	// ProcessFieldsFD::Process, with the field and the sum on the device
	if (Enabled==false) return -1;
	if (CheckTimestep()==false) return GetNextInterval();

	if ((m_FD_Interval==0) || (m_Eng_Interface->GetNumberOfTimesteps()%m_FD_Interval!=0))
		return GetNextInterval();

	auto t0 = std::chrono::steady_clock::now();
	double T = m_Eng_Interface->GetTime(m_dualTime);
	for (size_t n = 0; n<m_FD_Samples.size(); ++n)
	{
		std::complex<float> exp_jwt_2_dt = std::exp( (std::complex<float>)(-2.0 * I_UNIT * PI * m_FD_Samples.at(n) * T) );
		exp_jwt_2_dt *= 2; // *2 for single-sided spectrum
		exp_jwt_2_dt *= Op->GetTimestep() * m_FD_Interval; // multiply with timestep-interval
		m_phasors[2 * n] = exp_jwt_2_dt.real();
		m_phasors[2 * n + 1] = exp_jwt_2_dt.imag();
	}

	if (!m_Eng_GPU->Failed())
	{
		// The engine waited for the device at the end of its last chunk, so
		// the device fields are those of this timestep, and the kernels
		// queued here run before the next chunk's.
		const bool time_it = g_settings.GetVerboseLevel() > 0;
		if (time_it)
			CollectTiming();
		gpu_stream_t s = m_Eng_GPU->GetStream();
		const bool reads_curr = (m_DumpType == H_FIELD_DUMP || m_DumpType == B_FIELD_DUMP
								 || m_DumpType == ROTH_FIELD_DUMP);
		const float* field = reads_curr ? m_Eng_GPU->GetDeviceCurr() : m_Eng_GPU->GetDeviceVolt();
		bool ok = gpu_set_device(m_Eng_GPU->GetDevice());
		if (ok && time_it)
			ok = gpu_event_record(m_ev[0], s);
		if (ok)
			ok = gpu_fd_sample(m_fd, field, m_phasors.data(), s);
		if (ok && time_it)
		{
			ok = gpu_event_record(m_ev[1], s);
			if (ok)
				m_ev_pending = true;
		}
		if (!ok)
			m_Eng_GPU->Fail("frequency-domain dump '" + GetName() + "' at timestep "
							+ std::to_string(m_Eng_Interface->GetNumberOfTimesteps()) + ": " + gpu_status_message());
	}
	++m_FD_SampleCount;
	++m_samples;
	m_host_ms += ms_since(t0);
	return GetNextInterval();
}

void ProcessFieldsFD_GPU::PostProcess()
{
	if (m_fd)
	{
		auto t0 = std::chrono::steady_clock::now();
		CollectTiming();
		gpu_stream_t s = m_Eng_GPU->GetStream();
		// the last samples, then every frequency into m_FD_Fields
		bool ok = gpu_set_device(m_Eng_GPU->GetDevice()) && gpu_event_record(m_ev[0], s)
				  && gpu_fd_flush(m_fd, s) && gpu_event_record(m_ev[1], s);
		if (ok)
			m_ev_pending = true;
		for (size_t n = 0; ok && n < m_FD_Fields.size(); ++n)
			ok = gpu_fd_download(m_fd, (unsigned)n, reinterpret_cast<float*>(m_FD_Fields.at(n)->data()), s);
		CollectTiming();
		m_download_ms = ms_since(t0);
		if (!ok)
			cerr << "ProcessFieldsFD_GPU: Error: dump '" << GetName()
				 << "': reading the frequency-domain fields back failed (" << gpu_status_message()
				 << "); the dump holds what could be read" << endl;
		if (g_settings.GetVerboseLevel() > 0)
		{
			std::ostringstream msg;
			double per = m_samples ? 1.0 / m_samples : 0.0;
			msg << std::fixed << std::setprecision(4) << "GPU engine: FD dump '" << GetName() << "': " << m_samples
				<< " samples, device " << m_device_ms << " ms (" << m_device_ms * per << " ms per sample), host "
				<< m_host_ms << " ms (" << m_host_ms * per << " ms per sample), read back in " << m_download_ms
				<< " ms";
			cout << msg.str() << endl;
		}
	}
	ProcessFieldsFD::PostProcess();
}
