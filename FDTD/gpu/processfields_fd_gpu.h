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

#ifndef PROCESSFIELDS_FD_GPU_H
#define PROCESSFIELDS_FD_GPU_H

#include "Common/processfields_fd.h"
#include "gpu_backend.h"

#include <string>
#include <vector>

class Engine_GPU;

//! Frequency-domain field dump of the GPU engine.
/*!
	E and H dumps (the NF2FF boxes) accumulate on the device from the device
	fields (gpu_fd_*, kernels_fd.cu), without the host mirror: the field at
	each dump node is interpolated as Engine_Interface_FDTD does it and the
	DFT is ProcessFieldsFD's, operation for operation, so the result is the
	CPU's bit for bit. PostProcess copies the accumulators into m_FD_Fields
	and writes them with the unchanged ProcessFieldsFD::DumpFDData.

	Everything else is ProcessFieldsFD on the host mirror (the "host path"):
	J, rot(H), D and B dumps, sub-sampled or optimal-resolution boxes,
	OPENEMS_GPU_FD=host, and a dump whose buffers do not fit on the device.
*/
class ProcessFieldsFD_GPU : public ProcessFieldsFD
{
public:
	ProcessFieldsFD_GPU(Engine_Interface_Base* eng_if);
	virtual ~ProcessFieldsFD_GPU();

	virtual void InitProcess();
	virtual int Process();
	virtual void PostProcess();

	//! Accumulates on the device (after InitProcess).
	bool OnDevice() const {return m_fd != NULL;}

protected:
	//! Why the device path does not apply ("" if it does).
	std::string HostPathReason() const;
	bool SetupDevice(std::string& err);
	void FreeDevice();
	//! Add the device time of the last timed sample to the statistics.
	void CollectTiming();

	Engine_GPU* m_Eng_GPU;
	gpu_fd* m_fd;
	std::vector<float> m_phasors;	//!< re, im per frequency
	gpu_event_t m_ev[2];			//!< around the device work of a sample
	bool m_ev_pending;				//!< m_ev holds a sample not yet counted
	unsigned long long m_samples;
	double m_device_ms;				//!< sum over the samples and the final flush
	double m_host_ms;				//!< host time of Process on the device path
	double m_download_ms;			//!< PostProcess: final flush and copy back
};

#endif // PROCESSFIELDS_FD_GPU_H
