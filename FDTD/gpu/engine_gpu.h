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

#ifndef ENGINE_GPU_H
#define ENGINE_GPU_H

#include "FDTD/engine.h"
#include "FDTD/extensions/engine_extension.h"
#include "operator_gpu.h"
#include "gpu_backend.h"

#include <string>
#include <vector>

class Operator_Extension;
class Operator_CylinderMultiGrid;
class Engine_GPU;

//! Base of the GPU engine extensions: an Engine_Extension whose hooks launch
//! kernels on the engine's stream instead of touching the host fields.
class Engine_GPU_Extension : public Engine_Extension
{
public:
	struct VoltEdge
	{
		unsigned int dir, x, y, z;
	};

	virtual void SetEngine(Engine* eng);

	//! Copy the operator extension's data to the device (current device and
	//! the engine's stream are set up). false with a reason on failure.
	virtual bool Upload(std::string& err) = 0;
	//! Release all device memory (also done by the destructor).
	virtual void FreeDevice() = 0;
	virtual size_t GetDeviceBytes() const = 0;
	//! Upper bound of the device bytes Upload will allocate, for the free
	//! memory check before anything is allocated (0: not counted).
	virtual size_t GetDeviceBytesNeeded() const {return 0;}
	//! Append every voltage edge (dir, x, y, z) that Apply2Voltages() may
	//! modify. Returns false if the extension is not compatible with fused
	//! E+H stepping (in which case Engine_GPU falls back to split updates).
	virtual bool CollectVoltEdges(std::vector<VoltEdge>& out) const {(void)out; return false;}
	//! Append any extra voltage cells (dir ignored) read by
	//! DoPreVoltageUpdates() or DoPostVoltageUpdates() beyond CollectVoltEdges().
	//! Default: none.
	virtual bool CollectVoltReadEdges(std::vector<VoltEdge>& out) const {(void)out; return true;}
	//! Append every current edge (dir, x, y, z) that DoPostCurrentUpdates() or
	//! Apply2Current() may modify. Default: none.
	virtual bool CollectCurrEdges(std::vector<VoltEdge>& out) const {(void)out; return true;}
	//! Append any extra current cells (dir ignored) read by
	//! DoPreCurrentUpdates() or DoPostCurrentUpdates() beyond CollectCurrEdges().
	//! Default: none.
	virtual bool CollectCurrReadEdges(std::vector<VoltEdge>& out) const {(void)out; return true;}

	//! Period (in timesteps) over which this extension's internal host-side
	//! rotation state returns to its starting value (e.g. 3 for LumpedRLC).
	virtual unsigned int GraphPeriod() const {return 1;}
	//! Compact host-side state signature for graph-cache keying.
	virtual unsigned int GraphState() const {return 0;}
	//! First timestep >= cur_ts where this extension changes capture topology
	//! or needs host execution (e.g. Mur m_start_TS or SteadyState eval).
	//! Return ~0u if none.
	virtual unsigned int NextGraphBarrier(unsigned int cur_ts) const {(void)cur_ts; return ~0u;}

protected:
	Engine_GPU_Extension(Operator_Extension* op_ext) : Engine_Extension(op_ext), m_Eng_GPU(NULL) {}
	Engine_GPU* m_Eng_GPU;
};

//! FDTD engine on a GPU (HIP or CUDA, see FDTD/gpu/gpu_backend.h).
/*!
	Fields and coefficients live on the device in the layout of gpu_backend.h.
	The inherited host arrays volt_ptr/curr_ptr are the host mirror that the
	processing reads through GetVolt/GetCurr.

	The engine reports Engine::UNKNOWN, so a CPU engine extension attached by
	mistake throws in ENG_DISPATCH instead of acting on the mirror. Operator
	extensions get GPU engine extensions of their own (InitExtensions); a
	model with an extension the GPU engine cannot run is rejected by New().

	Errors never become exceptions: New() returns NULL (SetupFDTD then
	returns 4) and IterateTS() returns false (RunFDTD stops).
*/
class Engine_GPU : public Engine
{
public:
	//! Create and initialise the engine, upload the operator. Returns NULL
	//! with a one-line reason on stderr on any failure. Accepts Operator_GPU,
	//! Operator_Cylinder, or Operator_CylinderMultiGrid. When shared_stream is
	//! non-NULL (inner cylindrical multigrid child), reuses shared_device and
	//! shared_stream without destroying them.
	static Engine_GPU* New(const Operator_Multithread* op, gpu_stream_t shared_stream = NULL, int shared_device = -1);
	virtual ~Engine_GPU();

	virtual void Reset();

	//! The upstream step sequence (Engine::IterateTS), one step at a time so
	//! a failure stops at the step it happened in, then ChunkEnd().
	virtual bool IterateTS(unsigned int iterTS);

	//! Core updates on the device (whole grid; the arguments are ignored).
	virtual void UpdateVoltages(unsigned int startX, unsigned int numX);
	virtual void UpdateCurrents(unsigned int startX, unsigned int numX);

	//! The host mirror (volt_ptr/curr_ptr). In footprint mode a value read
	//! for the first time is recorded, and is gathered from the device at
	//! every chunk end from then on; see MirrorMode.
	virtual FDTD_FLOAT GetVolt(unsigned int n, unsigned int x, unsigned int y, unsigned int z) const
	{
		size_t idx = MirrorIndex(n, x, y, z);
		if (m_mirror == MIRROR_FOOTPRINT && !m_mf[0].whole)
			Touch(0, (unsigned int)idx);
		return volt_ptr->data()[idx];
	}
	virtual FDTD_FLOAT GetVolt(unsigned int n, const unsigned int pos[3]) const
	{
		return Engine_GPU::GetVolt(n, pos[0], pos[1], pos[2]);
	}
	virtual FDTD_FLOAT GetCurr(unsigned int n, unsigned int x, unsigned int y, unsigned int z) const
	{
		size_t idx = MirrorIndex(n, x, y, z);
		if (m_mirror == MIRROR_FOOTPRINT && !m_mf[1].whole)
			Touch(1, (unsigned int)idx);
		return curr_ptr->data()[idx];
	}
	virtual FDTD_FLOAT GetCurr(unsigned int n, const unsigned int pos[3]) const
	{
		return Engine_GPU::GetCurr(n, pos[0], pos[1], pos[2]);
	}

	//! Fields are owned by the device: writes through the host interface are
	//! an error (the engine stops at the next IterateTS).
	virtual void SetVolt(unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value);
	virtual void SetVolt(unsigned int n, const unsigned int pos[3], FDTD_FLOAT value);
	virtual void SetCurr(unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value);
	virtual void SetCurr(unsigned int n, const unsigned int pos[3], FDTD_FLOAT value);

	//! Total energy for the end criteria, the sums of the basic engine's
	//! Engine_Interface_FDTD::CalcFastEnergy over i<Nx-1, j<Ny-1, k<Nz-1
	//! (without EPS0/MUE0): E in *e, H in *h. Reduced on the device from the
	//! device fields (gpu_energy_sum), so it does not depend on the host
	//! mirror; bit-identical for identical fields. If the reduction fails the
	//! engine fails (IterateTS then returns false) and the previous values
	//! are returned again (0 before the first), which leaves RunFDTD's energy
	//! ratio where it was, so the run stops at the engine error rather than
	//! at a made-up end criterion.
	void CalcFastEnergy(double* e, double* h) const;

	//! How the GPU engine handles an operator extension.
	enum ExtSupport
	{
		EXT_UNSUPPORTED,	//!< the model is rejected
		EXT_PENDING,		//!< accepted, but this build has no device update for it yet
		EXT_SUPPORTED		//!< runs on the device
	};
	//! Classify an (active) operator extension; tag gets a short name.
	static ExtSupport ClassifyExtension(const Operator_Extension* ext, std::string& tag);

	//! Report a failure (once, on stderr) and stop the engine: kernels are no
	//! longer launched and IterateTS returns false.
	void Fail(const std::string& msg) const;
	bool Failed() const {return m_failed;}

	// ---- for the GPU engine extensions ------------------------------------
	float* GetDeviceVolt() const {return d_volt;}
	float* GetDeviceCurr() const {return d_curr;}
	gpu_stream_t GetStream() const {return m_stream;}
	bool GraphCapturing() const {return m_graph_capturing;}
	const unsigned int* GetDeviceTS() const {return m_d_ts;}
	unsigned int GetGraphTSOffset() const {return m_graph_ts_offset;}
	bool IsMultiGPU() const {return !m_mgpu_peers.empty() || m_is_mgpu_peer;}
	bool IsMultiGPUPeer() const {return m_is_mgpu_peer;}
	unsigned int GetSlabX0() const {return m_slab_x0;}
	unsigned int GetSlabX1() const {return m_slab_x1;}
	unsigned int GetSlabXOffset() const {return m_slab_x_offset;}
	unsigned int GetSlabLeftHalo() const {return m_slab_left_halo;}
	unsigned int GetSlabRightHalo() const {return m_slab_right_halo;}
	bool OwnsGlobalX(unsigned int gx) const {return gx >= m_slab_x0 && gx < m_slab_x1;}
	unsigned int GlobalToLocalX(unsigned int gx) const {return gx - m_slab_x_offset;}
	const std::vector<Engine_GPU*>& GetMultiGPUPeers() const {return m_mgpu_peers;}
	const std::vector<Engine_Extension*>& GetExtensions() const {return m_Eng_exts;}

	//! How the host mirror (volt_ptr/curr_ptr) is kept up to date.
	/*!
		MIRROR_FOOTPRINT (the default) relies on the processing reading a
		fixed set of field values, first at timestep 0, where device and
		mirror are both zero and every value is current. Each value read is
		recorded in a bitmap (one bit per value) and gathered from the device
		at the end of every IterateTS from then on. A value read later that
		is not in the footprint (a probe or dump with a start time) is a
		miss: the whole field is copied to the host for that timestep, once,
		with one warning per run, and the value joins the footprint. A field
		whose footprint holds more than a quarter of its values is copied
		whole at every chunk end instead of gathered.
	*/
	enum MirrorMode
	{
		MIRROR_FULL,		//!< every field value, at the end of every IterateTS
		MIRROR_FOOTPRINT	//!< the values the processing reads (see above)
	};
	MirrorMode GetMirrorMode() const {return m_mirror;}

	//! Where the E/H frequency-domain dumps accumulate (OPENEMS_GPU_FD).
	enum FDMode
	{
		FD_DEVICE,	//!< on the device where it can (ProcessFieldsFD_GPU), the default
		FD_HOST		//!< always on the host, through the mirror (ProcessFieldsFD)
	};
	FDMode GetFDMode() const {return m_fd_mode;}
	//! How the core coefficients are kept on the device (OPENEMS_GPU_COEFF).
	enum CoeffMode
	{
		COEFF_AUTO,			//!< compressed if there are at most CoeffMaxRows() distinct sets, the default
		COEFF_ARRAYS,		//!< four [3][nx][ny][nzp] arrays
		COEFF_COMPRESSED	//!< compressed whatever the number of distinct sets
	};
	//! Distinct coefficient sets per half step up to which COEFF_AUTO
	//! compresses on the current device: gpu_core_table_rows_max(), measured
	//! per architecture (2 M rows on gfx1100; see gpu_backend.h).
	static size_t CoeffMaxRows() {return gpu_core_table_rows_max();}
	//! The coefficients are compressed on the device; the rows of half step
	//! h (0 voltages, 1 currents).
	bool CoeffCompressed() const {return d_cidx[0] != NULL;}
	unsigned int CoeffRows(int h) const {return m_coeff.rows[h];}

	//! How the core E and H updates are stepped (OPENEMS_GPU_FUSED).
	enum FusedMode
	{
		FUSED_AUTO,			//!< fuse E+H (2-step when eligible) when cache-friendly and VRAM allows, the default
		FUSED_ON,			//!< force fused E+H stepping (2-step when eligible)
		FUSED_ONE,			//!< force 1-step fused E+H stepping (no 2-step temporal blocking)
		FUSED_OFF			//!< always run split UpdateVoltages + UpdateCurrents
	};
	//! How HIP/CUDA Graph capture is used for the time loop (OPENEMS_GPU_GRAPH).
	enum GraphMode
	{
		GRAPH_AUTO,			//!< capture and replay periodic FDTD step blocks (default)
		GRAPH_ON,			//!< force graph capture
		GRAPH_OFF			//!< launch kernels directly each step
	};
	bool FusedStepping() const {return m_fused;}
	bool Fused2Stepping() const {return m_fused2;}

	//! OPENEMS_GPU_FAULT=fd-vram: the FD dumps see no free device memory.
	bool FaultFDVRAM() const {return m_fault_fd_vram;}

	//! Device memory the engine and the GPU processing leave free for the
	//! runtime and other users.
	static size_t VRAMReserve() {return (size_t)256 << 20;}

	//! Statistics of the host mirror, for the log and for tests.
	struct MirrorStats
	{
		unsigned long long chunks;		//!< chunk ends that refreshed the mirror
		size_t last_bytes;				//!< D2H bytes of the last chunk end
		size_t max_bytes;				//!< most D2H bytes of a chunk end
		//! Cost of a chunk-end refresh: the device time of the gather and the
		//! copies (between two events around them) plus the host time after
		//! the sync (scatter, bookkeeping). The refresh is queued behind the
		//! chunk's kernels, so its launch costs no wall time of its own.
		double sum_ms, max_ms;
		double sum_device_ms, sum_host_ms;
		size_t footprint[2];			//!< recorded values (volt, curr)
		bool whole[2];					//!< field copied whole at chunk ends
		unsigned long long miss_copies;	//!< whole-field copies after a miss
		size_t bitmap_bytes;			//!< host memory of the two bitmaps
		size_t list_bytes;				//!< host memory of the gather lists
	};
	const MirrorStats& GetMirrorStats() const {return m_mstats;}

	// ---- introspection, for checks and tests ------------------------------
	const gpu_core_grid& GetGrid() const {return m_grid;}
	int GetDevice() const {return m_device;}
	//! Wall time of flattening and uploading the coefficients, seconds.
	double GetUploadTime() const {return m_upload_s;}
	//! Device memory held by the engine, bytes.
	size_t GetDeviceBytes() const {return m_device_bytes;}
	//! The UPML slabs on the device (NULL: none).
	const gpu_upml* GetUPML() const {return m_upml;}
	//! Copy all three components of a coefficient (gpu_core_array_size floats).
	bool DownloadCoefficients(Operator_GPU::CoeffKind kind, float* dst) const;
	//! Copy the device fields (gpu_core_array_size floats each).
	bool DownloadFields(float* volt, float* curr) const;

protected:
	struct SlabConfig
	{
		int device;
		unsigned int x0, x1;
		unsigned int left_halo, right_halo;
		bool is_peer;
		bool fused2;
	};
	Engine_GPU(const Operator_Multithread* op, gpu_stream_t shared_stream = NULL, int shared_device = -1,
			   const SlabConfig* slab = NULL);
	static Engine_GPU* NewSlab(const Operator_Multithread* op, const SlabConfig& slab, std::string& err);

	bool Setup(std::string& err);
	bool SetupDevice(std::string& err, std::vector<int>* mgpu_chosen = NULL,
					 std::vector<gpu_device_info>* mgpu_devs = NULL);
	bool SetupMultiGPU(const std::vector<int>& chosen, const std::vector<gpu_device_info>& devs, std::string& err);
	bool SetupCMG(std::string& err);
	bool UploadCoefficients(std::string& err);
	bool UploadCompressed(std::string& err);
	size_t CoeffIndexBytes(int h) const;
	size_t CoeffBytes() const;	//!< device bytes of the coefficients, either form
	bool UploadExtensions(std::string& err);
	bool ReadEnvironment(std::string& err);
	void FreeDevice();

	//! End of an IterateTS chunk: queue the mirror refresh behind the
	//! chunk's kernels, wait for the device once, check for errors and
	//! scatter into the mirror. false if the engine has failed.
	bool ChunkEnd();
	bool QueueMirrorRefresh();
	void FinishMirrorRefresh();

	bool SetupMirror(std::string& err);
	//! Footprint mode: hand the values recorded since the last call to the
	//! gather lists (at the start of IterateTS).
	bool UpdateFootprint();
	//! Queue the copy of a whole field (0 volt, 1 curr) into the mirror.
	bool QueueFieldCopy(int f) const;
	bool QueueFieldCopyRank(int f, float* host_dst) const;
	void PrintMirrorStats() const;

	size_t MirrorIndex(unsigned int n, unsigned int x, unsigned int y, unsigned int z) const
	{
		return (((size_t)n * numLines[0] + x) * numLines[1] + y) * numLines[2] + z;
	}
	void Touch(int f, unsigned int idx) const
	{
		if (!((m_mf[f].bits[idx >> 6] >> (idx & 63)) & 1))
			FootprintMiss(f, idx);
	}
	//! A value not in the footprint: record it, after copying the whole
	//! field if the mirror is not current at this timestep.
	void FootprintMiss(int f, unsigned int idx) const;

	virtual void InitExtensions();
	bool IsSteadyStateEval(unsigned int ts) const;
	unsigned int ComputeGraphBlock() const;
	unsigned long long CurrentGraphKey() const;
	unsigned int NextGraphBarrier(unsigned int cur_ts) const;
	void DestroyGraphs();
	gpu_graph_exec_t GetOrCaptureGraph(unsigned long long key, unsigned int block_steps);
	bool StepFused2(bool capturing);
	bool StepFused1(bool capturing);
	bool StepSplit(bool capturing);
	bool StepMultiGPU();
	bool StepMultiGPUFused(bool two_step);
	void ExchangeVHalo();
	void ExchangeIHalo();
	void ExchangeFusedHalo();
	bool StepVoltHalf(bool capturing);
	bool StepCurrHalf(bool capturing);
	void SyncCMGToBase();
	bool UpdateFootprintRecursive();
	bool QueueMirrorRefreshRecursive();
	void FinishMirrorRefreshRecursive();
	void AdvanceTSRecursive(unsigned int delta);

	const Operator_Multithread* m_Op_MT;
	const Operator_CylinderMultiGrid* m_Op_CMG;
	Engine_GPU* m_cmg_inner;
	gpu_cmg* m_cmg;
	gpu_core_grid m_grid;
	int m_device;
	int m_shared_device;
	gpu_stream_t m_stream;
	gpu_stream_t m_shared_stream;
	bool m_stream_valid;
	bool m_owns_stream;

	float* d_volt;
	float* d_curr;
	float* d_volt_alt;	//!< ping-pong buffer for fused E+H stepping (NULL in split mode)
	float* d_curr_alt;	//!< ping-pong buffer for fused E+H stepping (NULL in split mode)
	float* m_volt_buf0;	//!< initial d_volt pointer for graph parity keying
	float* m_curr_buf0;	//!< initial d_curr pointer for graph parity keying
	unsigned int* m_d_ts;	//!< 4-byte device timestep counter for captured graphs
	GraphMode m_graph_mode;
	unsigned int m_graph_block;		//!< timesteps per captured graph launch
	bool m_graph_capturing;
	unsigned int m_graph_ts_offset;
	struct GraphEntry
	{
		unsigned long long key;
		unsigned int steps;
		gpu_graph_exec_t exec;
	};
	std::vector<GraphEntry> m_graphs;
	float* d_coeff[4];	//!< indexed by Operator_GPU::CoeffKind (COEFF_ARRAYS)
	void* d_cidx[2];	//!< compressed, per half step: row index per cell (16 or 32 bits)
	float* d_ctab[2];	//!< compressed, per half step: rows of 6 floats
	gpu_core_coeff m_coeff;	//!< what the core updates read
	CoeffMode m_coeff_mode;
	FusedMode m_fused_mode;
	bool m_fused;			//!< fused E+H stepping is active
	bool m_fused2;			//!< 2-step temporally blocked fused E+H stepping is active
	bool m_dirty_in_upml;	//!< some dirty H-cell lies in a UPML slab (double-buffer curr flux)
	int m_upml_vp;			//!< current UPML volt flux phase (0 or 1)
	int m_upml_cp;			//!< current UPML curr flux phase (0 or 1)
	gpu_dirty_curr* m_dirty_curr;	//!< dirty H-cells patched after Apply2Voltages (NULL: none)
	gpu_dirty_curr* m_vneed1;		//!< 2-step causal light-cone: V-cells needed at t+1
	gpu_dirty_curr* m_hneed1;		//!< 2-step causal light-cone: H-cells needed at t+1
	gpu_dirty_curr* m_v2;			//!< 2-step causal light-cone: V-cells patched at t+2
	gpu_dirty_curr* m_h2;			//!< 2-step causal light-cone: H-cells patched at t+2
	bool m_has_ext2;				//!< true if any extension touches E or H during 2-step replay
	std::vector<unsigned int> m_ss_periods;	//!< SteadyState evaluation periods (step down fused2 on eval steps)
	std::vector<unsigned int> m_dirty_ci;	//!< host dirty H-cells until UploadExtensions
	std::vector<unsigned int> m_dirty_cj;
	std::vector<unsigned int> m_dirty_ck;
	struct DirtyHostList
	{
		std::vector<unsigned int> ci, cj, ck;
		void clear()
		{
			std::vector<unsigned int>().swap(ci);
			std::vector<unsigned int>().swap(cj);
			std::vector<unsigned int>().swap(ck);
		}
	};
	DirtyHostList m_vneed1_h, m_hneed1_h, m_v2_h, m_h2_h;
	std::vector<float> m_ctab_rows[2];			//!< host tables until the upload
	std::vector<unsigned int> m_ctab_idx[2];	//!< host indices until the upload
	size_t m_coeff_distinct[2];	//!< distinct sets found (or found before stopping)

	gpu_energy_ws* m_energy;	//!< device buffers of CalcFastEnergy
	gpu_upml* m_upml;			//!< UPML slabs, fused into the core updates (NULL: none)
	mutable double m_last_energy[2];	//!< last E, H sums CalcFastEnergy returned

	size_t m_device_bytes;
	double m_upload_s;
	mutable bool m_failed;

	MirrorMode m_mirror;
	FDMode m_fd_mode;
	//! Footprint state of one field (0 volt, 1 curr).
	struct MirrorField
	{
		std::vector<unsigned long long> bits;	//!< 1 bit per mirror value: in the footprint
		std::vector<unsigned int> list;			//!< gathered mirror indices, sorted
		std::vector<unsigned int> fresh;		//!< recorded, not yet in list
		bool whole;								//!< copy the whole field instead
		long long valid_ts;						//!< every value is current at this timestep (-1: none)
	};
	mutable MirrorField m_mf[2];
	gpu_gather* m_gather;	//!< the device side of both lists, volt first
	gpu_event_t m_mirror_ev[2];	//!< around the queued refresh, for its timing
	size_t m_chunk_bytes;		//!< D2H bytes of the queued refresh
	mutable MirrorStats m_mstats;
	mutable bool m_miss_warned;
	mutable bool m_mstats_printed;
	//! OPENEMS_GPU_FAULT: the timestep at which a device error is injected
	//! (a failing kernel launch), or -1.
	long long m_fault_ts;
	//! OPENEMS_GPU_FAULT=energy: the next CalcFastEnergy reduction fails.
	mutable bool m_fault_energy;
	bool m_fault_fd_vram;
	//! OPENEMS_GPU_FAULT=priority:P: every GPU extension but the UPML gets
	//! priority P before the sort (a test of the UPML order check).
	bool m_fault_priority;
	int m_fault_priority_value;

	//! Extensions accepted by New() whose device update is not in this build.
	std::vector<std::string> m_pending;

	// Multi-GPU Cartesian x-slab state (opt-in via --gpu-device=0,1 or all).
	unsigned int m_slab_x0, m_slab_x1;
	unsigned int m_slab_left_halo, m_slab_right_halo;
	unsigned int m_slab_x_offset;
	bool m_is_mgpu_peer;
	bool m_has_slab_cfg;
	SlabConfig m_slab_cfg;
	std::vector<Engine_GPU*> m_mgpu_peers;
	gpu_stream_t m_halo_stream;
	bool m_halo_stream_valid;
	gpu_event_t m_ev_v_ready;
	gpu_event_t m_ev_i_ready;
	gpu_event_t m_ev_v_halo_done;
	gpu_event_t m_ev_i_halo_done;
	std::vector<bool> m_peer_p2p;
	std::vector<float*> m_stage_v;
	std::vector<float*> m_stage_i;
	bool m_mgpu_fused2;
	std::vector<unsigned int> m_mgpu_cuts;
	struct UPMLHaloPair
	{
		unsigned int l_slab, r_slab;
		unsigned int lr_l_x, lr_r_x, lr_nx;	//!< L->R planes
		unsigned int rl_r_x, rl_l_x, rl_nx;	//!< R->L planes
		size_t plane_elems;
	};
	std::vector<std::vector<UPMLHaloPair> > m_upml_halo_pairs;
	std::vector<float*> m_stage_lr[2];
	std::vector<float*> m_stage_rl[2];
	int m_mgpu_stage_phase;
	bool m_mgpu_i_halo_pending;
	bool m_mgpu_v_halo_pending;
	std::vector<unsigned int> m_rank_list[2];
};

#endif // ENGINE_GPU_H
