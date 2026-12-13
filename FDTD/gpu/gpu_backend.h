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

#ifndef GPU_BACKEND_H
#define GPU_BACKEND_H

// POD facade of the GPU kernel library. Host code (C++11, any compiler)
// reaches the device only through these functions; the HIP or CUDA headers
// stay inside the library. Pointers returned by gpu_malloc are device
// pointers and must not be dereferenced on the host.
//
// Error handling: every bool function returns false on failure and records
// the first failure in a process-wide status that stays set until
// gpu_status_clear(). Nothing here throws.

#include <cstddef>

typedef void* gpu_stream_t;	// 0 is the default stream
typedef void* gpu_event_t;
typedef void* gpu_graph_t;
typedef void* gpu_graph_exec_t;

struct gpu_device_info
{
	int index;
	char name[256];
	char arch[64];			// "gfx1100" (HIP) or "sm_120" (CUDA)
	int pci_domain, pci_bus, pci_device;
	int multiprocessors;
	size_t total_mem;		// bytes
	size_t free_mem;		// bytes, at query time
	size_t llc_bytes;		// effective last-level cache (L2 or Infinity Cache), bytes
};

// Floating-point semantics of the compiled device code, measured by kernels.
struct gpu_fp_semantics
{
	bool contract_off;		// a*b+c rounds twice (no FMA contraction)
	bool flush_to_zero;		// subnormal float results/inputs become zero
	float mad_result;		// a*b+c for the probe operands
	float mad_separate;		// fl(fl(a*b)+c), the uncontracted value
	float fma_result;		// fma(a,b,c), the contracted value
	float subnormal_result;	// subnormal*1.0f as the device computed it
};

// Compile-time description, no runtime call: backend and its version,
// device architectures and the device compile flags of the kernel library.
const char* gpu_backend_name();
const char* gpu_backend_info();
const char* gpu_device_flags();
bool gpu_built_with_ftz();

bool gpu_runtime_version(int* runtime, int* driver);
bool gpu_device_count(int* count);
// Queries device dev, makes it current and reports its free memory.
bool gpu_device_query(int dev, gpu_device_info* info);
// Properties only: neither makes dev current nor touches its memory, so it
// creates no context on it. free_mem is 0, total_mem the device's size.
bool gpu_device_props(int dev, gpu_device_info* info);
bool gpu_set_device(int dev);
bool gpu_mem_info(size_t* free_bytes, size_t* total_bytes);

bool gpu_malloc(void** dptr, size_t bytes);
bool gpu_free(void* dptr);
bool gpu_malloc_host(void** hptr, size_t bytes);	// page-locked host memory
bool gpu_free_host(void* hptr);

bool gpu_memcpy_h2d(void* dst, const void* src, size_t bytes, gpu_stream_t stream);
bool gpu_memcpy_d2h(void* dst, const void* src, size_t bytes, gpu_stream_t stream);
// Rows of width bytes, height of them, from a pitched source to a pitched
// destination (e.g. the padded device layout into a dense host array).
bool gpu_memcpy2d_d2h(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
					  gpu_stream_t stream);
bool gpu_memcpy_d2d(void* dst, const void* src, size_t bytes, gpu_stream_t stream);
bool gpu_memset(void* dptr, int value, size_t bytes, gpu_stream_t stream);

bool gpu_stream_create(gpu_stream_t* stream);
bool gpu_stream_create_nonblocking(gpu_stream_t* stream);
bool gpu_stream_destroy(gpu_stream_t stream);
bool gpu_stream_sync(gpu_stream_t stream);
bool gpu_stream_wait_event(gpu_stream_t stream, gpu_event_t ev);
bool gpu_device_sync();

// Peer-to-peer multi-GPU access and async peer copies.
bool gpu_peer_can_access(int dev, int peer, bool* can_access);
bool gpu_peer_enable(int dev, int peer);
bool gpu_memcpy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, gpu_stream_t stream);

// Timing events: recorded on a stream, they take the time at which the work
// queued before them is done.
bool gpu_event_create(gpu_event_t* ev);
bool gpu_event_create_fast(gpu_event_t* ev);
bool gpu_event_destroy(gpu_event_t ev);
bool gpu_event_record(gpu_event_t ev, gpu_stream_t stream);
// Milliseconds from start to stop; both must have completed.
bool gpu_event_elapsed_ms(gpu_event_t start, gpu_event_t stop, float* ms);
// Waits until the work queued before the event is done.
bool gpu_event_sync(gpu_event_t ev);

// Stream-captured graphs (HIP/CUDA Graph API) and device timestep counter
// for zero-overhead replay of periodic FDTD step blocks.
bool gpu_stream_begin_capture(gpu_stream_t stream);
bool gpu_stream_end_capture(gpu_stream_t stream, gpu_graph_t* graph);
bool gpu_graph_instantiate(gpu_graph_exec_t* exec, gpu_graph_t graph);
bool gpu_graph_launch(gpu_graph_exec_t exec, gpu_stream_t stream);
bool gpu_graph_destroy(gpu_graph_t graph);
bool gpu_graph_exec_destroy(gpu_graph_exec_t exec);
bool gpu_ts_set(unsigned int* d_ts, unsigned int val, gpu_stream_t stream);
bool gpu_ts_add(unsigned int* d_ts, unsigned int delta, gpu_stream_t stream);

// Runs the probe kernels on the current device.
bool gpu_probe_fp_semantics(gpu_fp_semantics* out);

// ---- Core E/H update (kernels_core.cu) -----------------------------------
//
// Device layout of fields and coefficients: one float array per quantity,
// shaped [3][nx][ny][nzp] with k fastest,
//     index(n,i,j,k) = ((n*nx + i)*ny + j)*nzp + k,
// where nzp >= nz is the row length. The engine uses unpadded rows
// (GPU_CORE_ZPAD 1, nzp = nz); the kernels take any nzp >= nz and never read
// or write the padding k >= nz, which the unit tests fill with NaN (they pad
// rows to 32 floats). Rows padded to 32 floats (128 bytes) were measured to
// cost the same per row as the padded length: on the 7900 XTX nz = 101 ran
// the core at 4.71 Gcell/s padded to 128 and 6.20 unpadded, nz = 245 at 5.51
// and 6.06, while multiples of 32 are unchanged (G14).
//
// The update is the engine_sse scheme (the default multithreaded engine),
// with its operation order and boundary rules:
//   volt: every (i,j,k); a lower x/y neighbour at i=0/j=0 is the cell itself
//         (engine.cpp's shift rule), the lower z neighbour at k=0 is 0.
//   curr: i < nx-1, j < ny-1, every k; the upper z neighbour at k=nz-1 is 0
//         (engine_sse runs its last vector with temp.f[3]=0, or reads the
//         zero padding lane above nz-1). ApplyMagneticBC zeroes ii/iv on
//         that line, so it matters only where something else writes there,
//         such as the UPML below.
// Each component is V = fl(fl(V*vv) + fl(vi*fl(fl(fl(a-b)-c)+d))), as the
// CPU writes it; the library is compiled without FMA contraction.

#define GPU_CORE_ZPAD 1

struct gpu_core_grid
{
	unsigned nx, ny, nz;
	unsigned nzp;	// row length, gpu_core_padded_nz(nz) in the engine
};

inline unsigned gpu_core_padded_nz(unsigned nz, unsigned pad = GPU_CORE_ZPAD)
{
	return (nz + pad - 1) / pad * pad;
}

// Number of floats in one [3][nx][ny][nzp] array.
inline size_t gpu_core_array_size(const gpu_core_grid& g)
{
	return (size_t)3 * g.nx * g.ny * g.nzp;
}

inline size_t gpu_core_index(const gpu_core_grid& g, unsigned n, unsigned i, unsigned j, unsigned k)
{
	return (((size_t)n * g.nx + i) * g.ny + j) * g.nzp + k;
}

// ---- UPML, fused into the core update (kernels_core.cu) -------------------
//
// The device side of Engine_Ext_UPML (engine_ext_upml.cpp). One slab per
// Operator_Ext_UPML (at most one per face, disjoint by construction in
// Operator_Ext_UPML::Create_UPML), each with its own coefficient and flux
// arrays shaped [3][num0][num1][num2] like the operator extension's
// ArrayNIJK. For every slab value the CPU runs, around the core update of
// the same half step,
//   pre:  f = vv*V - vvfo*F;  V := F;  F := f
//   core: V := the core update of V (it reads V only at its own cell)
//   post: f = F;  F := V;  V = f + vvfn*F
// (ii/iifo/iifn and the current flux for the H half step). The fused kernel
// keeps f in a register and does the same operations in the same order, so
// it is bit for bit the CPU's as long as nothing runs between UPML's pre and
// post hooks, i.e. UPML is the highest-priority extension (the engine checks
// this). Slab currents outside the core's range (i = nx-1 or j = ny-1) get
// pre and post without a core update in between, as on the CPU.
//
// On the device the coefficients are compressed: per half step, a table of
// the distinct sets (vv, vvfo, vvfn of a cell's three components, compared
// bit for bit) and a 32-bit row index per slab cell. A graded PML has few
// distinct sets, so a slab cell reads 4 bytes of index instead of 36 bytes
// of coefficients per half step (G14).

#define GPU_UPML_MAX_SLABS 6

struct gpu_upml_slab
{
	unsigned start[3];	// first line of the slab in x, y, z
	unsigned num[3];	// lines in x, y, z
	// host arrays [3][num0][num1][num2], component-major, k fastest
	const float* vv;
	const float* vvfo;
	const float* vvfn;
	const float* ii;
	const float* iifo;
	const float* iifn;
};

struct gpu_upml;	// opaque: the device coefficients and fluxes of all slabs

// Device bytes gpu_upml_create will allocate for these slabs (2 flux arrays,
// and per half step the row index and the coefficient table), for a memory
// check before allocating.
size_t gpu_upml_bytes_needed(unsigned count, const gpu_upml_slab* slabs);
// Uploads synchronously on stream, fluxes start at 0. The slabs must lie
// inside the grid and must not overlap; NULL on failure.
gpu_upml* gpu_upml_create(const gpu_core_grid& g, unsigned count, const gpu_upml_slab* slabs, gpu_stream_t stream);
void gpu_upml_destroy(gpu_upml* upml);
unsigned gpu_upml_count(const gpu_upml* upml);
size_t gpu_upml_device_bytes(const gpu_upml* upml);
// Distinct coefficient sets (table rows) of half step 0 (voltages) or 1.
unsigned gpu_upml_rows(const gpu_upml* upml, int half);
// Copies slab s's voltage and current flux ([3][num0][num1][num2] floats
// each) to the host and waits for the stream; for tests.
bool gpu_upml_download_flux(const gpu_upml* upml, unsigned s, float* volt_flux, float* curr_flux,
							gpu_stream_t stream);

// Launch shape of the core kernels: threads per block along k and along j
// (bx*by <= 256). It changes speed only, never results. The library keeps
// one shape per process, resolved at the first core update: the one set
// with gpu_core_set_launch, else OPENEMS_GPU_CORE_LAUNCH="BXxBY", else the
// table entry for the current device's architecture, else the default 32x8.
//
// Table (bench_core --sweep with --pml 8 and compressed coefficients, the
// engine's usual case; tests/gpu/baseline/gpu_results.txt has the numbers):
//   gfx1100 (RX 7900 XTX)  16x4: against 32x8 +6 % at nz = 101, +1 % at
//                          nz = 191, -0.2 % at nz = 245, -0.4 % with arrays.
//   sm_120 (RTX 5060 Ti)   32x4: against 32x8 +1 % at nz = 191 (the only
//                          grid measured); 32x2, 64x1 and 64x2 within
//                          0.3 %, the 16-wide shapes 14 % slower.
struct gpu_core_launch
{
	unsigned bx, by;
};
bool gpu_core_launch_valid(const gpu_core_launch& l);
// The table entry for an architecture name ("gfx1100", "sm_120"), matched
// as a prefix, else the default; *measured says which (may be NULL).
gpu_core_launch gpu_core_launch_for_arch(const char* arch, bool* measured);
// The shape in use, resolving it if needed; *source (may be NULL) says
// where it came from.
gpu_core_launch gpu_core_get_launch(const char** source);
bool gpu_core_set_launch(const gpu_core_launch& l);	// false if not valid
void gpu_core_reset_launch();	// resolve again at the next use

// The largest compressed coefficient table (rows per half step of
// gpu_core_coeff) worth using on an architecture, from the same table
// (bench_core --table): beyond it the rows no longer stay in the cache and
// the arrays are faster. The engine compresses when neither half step has
// more distinct sets (OPENEMS_GPU_COEFF=auto). The default for an unlisted
// architecture is 65536 rows (1.5 MiB per half step).
//   gfx1100  2 M rows (48 MiB per half step, the two together the size of
//            the 96 MiB Infinity Cache): with rows in random order the
//            core runs as fast as with arrays at 1.5 M rows and 3 % slower
//            at 2 M; real graded PCB models have strong spatial locality
//            and run substantially faster compressed even around 1.5 M rows.
//   sm_120   512 K rows (12 MiB per half step, the two together within the
//            32 MiB L2): in random order 3.66 Gcell/s against 3.40 with
//            arrays; at 1 M rows 2.55, and 3.17 even in linear order.
unsigned gpu_core_table_rows_for_arch(const char* arch);
unsigned gpu_core_table_rows_max();	// for the current device

// The core coefficients, in one of two forms:
//   arrays (idx NULL): vv, vi, ii, iv, each [3][nx][ny][nzp] like the fields;
//   compressed (idx set), per half step h (0 voltages, 1 currents): tab[h]
//     holds rows[h] rows of 6 floats, one per distinct set of a cell's
//     coefficients of that half step (vv[3], vi[3] or ii[3], iv[3]), and
//     idx[h] one row index per cell, [nx][ny][nzp] (the padding any valid
//     row), unsigned short if idx16[h] (rows[h] <= 65536), else unsigned.
// Compressed, a cell-step moves 2 x 2 (or 2 x 4) bytes of index instead of
// 48 bytes of coefficients, and the rows come from the cache as long as a
// half step's table stays there; Operator_GPU::CompressCoefficients builds
// them. The kernels compute the same expressions from the same floats
// either way.
struct gpu_core_coeff
{
	const float* vv;
	const float* vi;
	const float* ii;
	const float* iv;
	const void* idx[2];
	bool idx16[2];
	const float* tab[2];
	unsigned rows[2];
};

// Asynchronous on stream; launch errors are recorded and return false,
// execution errors surface at the next synchronizing call. With upml (not
// NULL, created for the same grid) the UPML update is fused in.
bool gpu_core_update_volt(const gpu_core_grid& g, float* volt, const float* curr, const gpu_core_coeff& c,
						  gpu_stream_t stream, const gpu_upml* upml = 0);
bool gpu_core_update_curr(const gpu_core_grid& g, float* curr, const float* volt, const gpu_core_coeff& c,
						  gpu_stream_t stream, const gpu_upml* upml = 0);
bool gpu_core_update_volt_range(const gpu_core_grid& g, unsigned i_begin, unsigned i_end,
								float* volt, const float* curr, const gpu_core_coeff& c,
								gpu_stream_t stream, const gpu_upml* upml = 0);
bool gpu_core_update_curr_range(const gpu_core_grid& g, unsigned i_begin, unsigned i_end,
								float* curr, const float* volt, const gpu_core_coeff& c,
								gpu_stream_t stream, const gpu_upml* upml = 0);
// The same with coefficient arrays: vv and vi for the voltages, ii and iv
// for the currents.
bool gpu_core_update_volt(const gpu_core_grid& g, float* volt, const float* curr,
						  const float* vv, const float* vi, gpu_stream_t stream,
						  const gpu_upml* upml = 0);
bool gpu_core_update_curr(const gpu_core_grid& g, float* curr, const float* volt,
						  const float* ii, const float* iv, gpu_stream_t stream,
						  const gpu_upml* upml = 0);

// Fused full E+H step with double-buffered fields (volt_in -> volt_out,
// curr_in -> curr_out). When upml is non-NULL, it must have been created
// with double_buffer=true (via gpu_upml_create_ex); flux_phase (0 or 1)
// selects the input flux buffer and writes the output to flux_phase^1.
// Bitwise identical to gpu_core_update_volt followed by gpu_core_update_curr.
gpu_upml* gpu_upml_create_ex(const gpu_core_grid& g, unsigned count, const gpu_upml_slab* slabs,
							 bool double_buffer_volt, bool double_buffer_curr, gpu_stream_t stream);
size_t gpu_upml_bytes_needed_ex(unsigned count, const gpu_upml_slab* slabs,
								bool double_buffer_volt, bool double_buffer_curr);
bool gpu_upml_download_flux_phase(const gpu_upml* upml, unsigned s, int volt_phase, int curr_phase,
								  float* volt_flux, float* curr_flux, gpu_stream_t stream);
float* gpu_upml_flux_ptr(const gpu_upml* upml, int half, int phase, unsigned s, unsigned comp, unsigned x_rel);
bool gpu_upml_slab_box(const gpu_upml* upml, unsigned s, unsigned start[3], unsigned num[3]);
bool gpu_core_step_fused(const gpu_core_grid& g,
						 const float* volt_in, float* volt_out,
						 const float* curr_in, float* curr_out,
						 const gpu_core_coeff& c, gpu_stream_t stream,
						 const gpu_upml* upml = 0, int volt_flux_phase = 0, int curr_flux_phase = 0);

// 2-step temporally blocked fused E+H step (V^n, I^n -> V^{n+2}, I^{n+2}) in a
// single VRAM sweep. Bitwise identical to two consecutive gpu_core_step_fused
// calls.
bool gpu_core_step_fused2(const gpu_core_grid& g,
						  const float* volt_in, float* volt_out,
						  const float* curr_in, float* curr_out,
						  const gpu_core_coeff& c, gpu_stream_t stream,
						  const gpu_upml* upml = 0, int volt_flux_phase = 0, int curr_flux_phase = 0);

// Recomputes curr_out[cell] from curr_in[cell] and post-extension volt for a
// sparse list of cell indices (i, j, k packed as (i*ny + j)*nzp + k). Used
// after Apply2Voltages to patch H-cells adjacent to modified E-edges when
// running the fused E+H step.
struct gpu_dirty_curr;
gpu_dirty_curr* gpu_dirty_curr_create(unsigned count, const unsigned* ci, const unsigned* cj,
									  const unsigned* ck, gpu_stream_t stream);
void gpu_dirty_curr_destroy(gpu_dirty_curr* d);
unsigned gpu_dirty_curr_count(const gpu_dirty_curr* d);
size_t gpu_dirty_curr_device_bytes(const gpu_dirty_curr* d);
bool gpu_core_patch_curr(const gpu_core_grid& g, const gpu_dirty_curr* dirty,
						 const float* curr_in, float* curr_out, const float* volt,
						 const gpu_core_coeff& c, gpu_stream_t stream,
						 const gpu_upml* upml = 0, int curr_flux_phase = 0);
// Recomputes volt_out[cell] from volt_in[cell] and curr for a sparse list of
// PML-free cells (volt_in == volt_out is safe because CoreV reads volt only at
// its own cell). Used for causal light-cone replay in 2-step fused stepping.
bool gpu_core_patch_volt(const gpu_core_grid& g, const gpu_dirty_curr* dirty,
						 const float* volt_in, float* volt_out, const float* curr,
						 const gpu_core_coeff& c, gpu_stream_t stream);

// Benchmark helper (bench_core --stream): v[x] = v[x]*a[x] + b[x]*c[x] for
// x < n, the core's memory traffic without its neighbour reads.
bool gpu_bench_stream(size_t n, float* v, const float* a, const float* b, const float* c, gpu_stream_t stream);

// ---- Excitation (kernels_ext.cu) -----------------------------------------
//
// Soft E or H sources, the device side of Engine_Ext_Excitation: for each
// entry, field[target] += amp * signal[pos] with pos from numTS, the entry's
// delay and the modulus p exactly as the CPU computes it (p = numTS+1 for a
// non-periodic signal). Entries that hit the same field value are applied
// one after another in their original order, as on the CPU (float addition
// does not associate); different targets run in parallel.
struct gpu_exc_list;	// opaque, holds the device copies

// target[n] is a gpu_core_index into the field array. Uploads synchronously
// on stream; NULL on failure. count may be 0.
gpu_exc_list* gpu_exc_create(unsigned count, const unsigned long long* target, const unsigned* delay,
							 const float* amp, const float* signal, unsigned length, gpu_stream_t stream);
void gpu_exc_destroy(gpu_exc_list* list);
unsigned gpu_exc_count(const gpu_exc_list* list);		// entries
unsigned gpu_exc_targets(const gpu_exc_list* list);		// distinct targets
unsigned gpu_exc_max_run(const gpu_exc_list* list);		// most entries on one target (>1: duplicates)
size_t gpu_exc_device_bytes(const gpu_exc_list* list);
bool gpu_exc_apply(const gpu_exc_list* list, float* field, int numTS, int p, gpu_stream_t stream);
// Device-timestep variant for captured graphs: reads numTS = *d_ts + ts_offset;
// period > 0 for periodic signals, 0 for non-periodic (p = numTS + 1).
bool gpu_exc_apply_devts(const gpu_exc_list* list, float* field, const unsigned int* d_ts, unsigned int ts_offset,
						 int period, gpu_stream_t stream);

// ---- TFSF plane-wave excitation (kernels_ext.cu) -------------------------
//
// Device side of Engine_Ext_TFSF (engine_ext_tfsf.cpp). Each entry e adds a
// linearly interpolated delayed sample of `signal` to one field value:
//   f = (float)(((double)f + (1.0 - (double)dd) * (double)amp * (double)s0)
//               + (double)((dd * amp) * s1))
// where s0 = signal[lookup(d)] and s1 = signal[lookup(d+1)], matching the
// CPU's double promotion of (1.0 - dd) and float product dd * amp * s1.
// Entries sharing a target (box corners) are grouped by target with a stable
// sort and applied sequentially in CPU traversal order.
struct gpu_tfsf_list;

size_t gpu_tfsf_bytes_needed(unsigned count, unsigned targets, unsigned length);
gpu_tfsf_list* gpu_tfsf_create(unsigned count, const unsigned long long* target, const unsigned* delay,
							   const float* delay_delta, const float* amp, const float* signal, unsigned length,
							   gpu_stream_t stream);
void gpu_tfsf_destroy(gpu_tfsf_list* list);
unsigned gpu_tfsf_count(const gpu_tfsf_list* list);
unsigned gpu_tfsf_targets(const gpu_tfsf_list* list);
unsigned gpu_tfsf_max_run(const gpu_tfsf_list* list);
size_t gpu_tfsf_device_bytes(const gpu_tfsf_list* list);
bool gpu_tfsf_apply(const gpu_tfsf_list* list, float* field, unsigned numTS, int p, gpu_stream_t stream);
bool gpu_tfsf_apply_devts(const gpu_tfsf_list* list, float* field, const unsigned int* d_ts, unsigned int ts_offset,
						  int p, gpu_stream_t stream);

// ---- Lumped RLC (kernels_ext.cu) -----------------------------------------
//
// Series RLC and parallel RLC with L, the device side of Engine_Ext_LumpedRLC
// (engine_ext_lumpedRLC.cpp), entry for entry with the CPU's operand order:
//   pre:   Il += i2v*ilv*Vd[1]
//   apply: Vd[0] = V;
//          Vd[0] = vvd*(Vd[0] - Il + vv2*Vd[2] + vj1*J[1] + vj2*J[2]);
//          J[0]  = ib0*(Vd[0] - Vd[2]) - b1*ib0*J[1] - b2*ib0*J[2];
//          V = Vd[0]
// The CPU rotates its pointer triples Vd[] (in pre) and J[] (in apply) once
// per call; here the state stays in place, as [3][count] arrays, and the
// caller passes the number of rotations so far (mod 3): logical Vd[L] is
// physical slot (L - vrot) mod 3, the slot the CPU's rotated pointer holds.
// The CPU reads every V before it writes any, so entries that share a field
// value all see the value before the update and the last one in list order
// writes it; the device groups the entries by target to do the same.
enum gpu_rlc_coeff
{
	GPU_RLC_ILV, GPU_RLC_I2V,	// parallel circuit
	GPU_RLC_VV2, GPU_RLC_VJ1, GPU_RLC_VJ2, GPU_RLC_VVD, GPU_RLC_IB0, GPU_RLC_B1, GPU_RLC_B2,	// series
	GPU_RLC_NCOEFF
};
struct gpu_rlc;	// opaque: coefficients and state on the device

// target[n] is a gpu_core_index into the volt array, coeff[c][n] the
// operator extension's coefficient c of entry n. Uploads synchronously on
// stream, state zeroed; NULL on failure. count may be 0.
gpu_rlc* gpu_rlc_create(unsigned count, const unsigned long long* target, const float* const coeff[GPU_RLC_NCOEFF],
						gpu_stream_t stream);
void gpu_rlc_destroy(gpu_rlc* rlc);
unsigned gpu_rlc_count(const gpu_rlc* rlc);		// entries
unsigned gpu_rlc_targets(const gpu_rlc* rlc);		// distinct field values
unsigned gpu_rlc_max_run(const gpu_rlc* rlc);		// most entries on one field value (>1: shared)
size_t gpu_rlc_device_bytes(const gpu_rlc* rlc);
// Device bytes gpu_rlc_create allocates for count entries on targets values.
size_t gpu_rlc_bytes_needed(unsigned count, unsigned targets);
// DoPreVoltageUpdates after the CPU's Vd rotation number vrot (mod 3).
bool gpu_rlc_pre(const gpu_rlc* rlc, unsigned vrot, gpu_stream_t stream);
// Apply2Voltages after the CPU's J rotation number jrot (Vd rotated vrot).
bool gpu_rlc_apply(const gpu_rlc* rlc, float* volt, unsigned vrot, unsigned jrot, gpu_stream_t stream);
// The state in entry order, physical slots: il[count], vd[3*count] and
// j[3*count] (slot s of entry n at s*count+n). For tests. Synchronous.
bool gpu_rlc_download_state(const gpu_rlc* rlc, float* il, float* vd, float* j, gpu_stream_t stream);

// ---- Mur ABC (kernels_ext.cu) --------------------------------------------
//
// One face of Mur's first-order absorbing boundary, the device side of
// Engine_Ext_Mur_ABC (engine_ext_mur_abc.cpp). The face is normal to axis
// ny at line `line`; its neighbour line is `shift` (1 at the lower face,
// line-1 at the upper one). It acts on the two tangential components
// nyP = (ny+1)%3 and nyPP = (ny+2)%3 at every (a,b) of the face, a along
// nyP and b along nyPP, with the CPU's operand order:
//   pre:   S = V(shift) - c*V(line)      (before the core update)
//   post:  S += c*V(shift)               (after it)
//   apply: V(line) = S
// separately for nyP (coefficient cP, state SP) and nyPP (cPP, SPP). Every
// face value touches only its own state, and a face writes each field
// value once, so the values run in parallel; faces that share an edge are
// separate objects whose hooks run in the engine's extension order. The
// caller skips the hooks while the face is held off (the CPU's start_TS).
struct gpu_mur_face
{
	unsigned ny;			// normal axis, 0..2
	unsigned line;			// the face line on axis ny
	unsigned shift;			// its neighbour line
	unsigned start[2];		// starting index along nyP and nyPP (0 for full face)
	unsigned num[2];		// lines along nyP and nyPP
	// host arrays [num0][num1], b fastest (Operator_Ext_Mur_ABC's ArrayIJ)
	const float* coeff_nyP;
	const float* coeff_nyPP;

	gpu_mur_face() : ny(0), line(0), shift(0), coeff_nyP(0), coeff_nyPP(0)
	{
		start[0] = start[1] = 0;
		num[0] = num[1] = 0;
	}
};
struct gpu_mur;	// opaque: the coefficients and the state of one face

// Device bytes gpu_mur_create allocates for a face of num0 x num1 values.
size_t gpu_mur_bytes_needed(unsigned num0, unsigned num1);
// Uploads synchronously on stream, state zeroed. The face must fit the grid
// (num = the grid's lines along nyP/nyPP, line and shift inside it); NULL
// on failure.
gpu_mur* gpu_mur_create(const gpu_core_grid& g, const gpu_mur_face& face, gpu_stream_t stream);
void gpu_mur_destroy(gpu_mur* mur);
size_t gpu_mur_device_bytes(const gpu_mur* mur);
// The three hooks, asynchronous on stream.
bool gpu_mur_pre(const gpu_mur* mur, const float* volt, gpu_stream_t stream);
bool gpu_mur_post(const gpu_mur* mur, const float* volt, gpu_stream_t stream);
bool gpu_mur_apply(const gpu_mur* mur, float* volt, gpu_stream_t stream);
// The state SP and SPP ([num0][num1] floats each). For tests. Synchronous.
bool gpu_mur_download_state(const gpu_mur* mur, float* s_nyP, float* s_nyPP, gpu_stream_t stream);

// ---- Local Absorbing BC sheet (kernels_ext.cu) ---------------------------
//
// Device side of Engine_Ext_Absorbing_BC (engine_ext_absorbing_bc.cpp):
// first-order Mur on an interior or boundary sheet, optionally with
// super-absorption (MUR_1ST_SA) on the dual magnetic sheet.
//   Voltage sheet (num0 x num1 at start[ny], neighbour start[ny] +- 1):
//     pre:   SV = V(shift_V) - K1 * V(line_V)
//     post:  SV += K1 * V(shift_V)
//     apply: V(line_V) = SV
//   Super-absorption current sheet ((num0-1) x (num1-1), when super_abs):
//     line_I = start[ny] + (pos ? 0 : -1), shift_I = start[ny] + (pos ? 1 : -2)
//     pre:   SI = I(shift_I) - K1 * I(line_I)
//     post:  SI += K1 * I(shift_I)
//     apply: I(line_I) = (float)((double)(SI * K2 + I(line_I)) / ((double)K2 + 1.0))
struct gpu_abc_sheet
{
	unsigned ny;			// normal axis, 0..2
	unsigned start[3];		// sheet bounding-box start indices
	unsigned num[2];		// lines along nyP and nyPP
	unsigned curr_num[2];	// optional super_abs current extent (0 = num - 1)
	bool normal_positive;	// shift direction (+1 vs -1)
	bool super_abs;			// true for MUR_1ST_SA, false for MUR_1ST
	// host arrays [num0][num1], b fastest (Operator_Ext_Absorbing_BC's ArrayIJ)
	const float* k1_nyP;
	const float* k1_nyPP;
	const float* k2_nyP;	// required when super_abs is true
	const float* k2_nyPP;

	gpu_abc_sheet() : ny(0), normal_positive(false), super_abs(false), k1_nyP(0), k1_nyPP(0), k2_nyP(0), k2_nyPP(0)
	{
		start[0] = start[1] = start[2] = 0;
		num[0] = num[1] = 0;
		curr_num[0] = curr_num[1] = 0;
	}
};
struct gpu_abc;	// opaque: coefficients and state of one local ABC sheet

size_t gpu_abc_bytes_needed(unsigned num0, unsigned num1, bool super_abs);
gpu_abc* gpu_abc_create(const gpu_core_grid& g, const gpu_abc_sheet& sheet, gpu_stream_t stream);
void gpu_abc_destroy(gpu_abc* abc);
size_t gpu_abc_device_bytes(const gpu_abc* abc);
bool gpu_abc_volt_pre(const gpu_abc* abc, const float* volt, gpu_stream_t stream);
bool gpu_abc_volt_post(const gpu_abc* abc, const float* volt, gpu_stream_t stream);
bool gpu_abc_volt_apply(const gpu_abc* abc, float* volt, gpu_stream_t stream);
bool gpu_abc_curr_pre(const gpu_abc* abc, const float* curr, gpu_stream_t stream);
bool gpu_abc_curr_post(const gpu_abc* abc, const float* curr, gpu_stream_t stream);
bool gpu_abc_curr_apply(const gpu_abc* abc, float* curr, gpu_stream_t stream);
// State read-back ([num0][num1] floats each; sI_* optional/NULL if !super_abs).
// For tests. Synchronous.
bool gpu_abc_download_state(const gpu_abc* abc, float* sV_nyP, float* sV_nyPP,
							float* sI_nyP, float* sI_nyPP, gpu_stream_t stream);

// ---- Lorentz/Drude voltage ADE (kernels_ext.cu) --------------------------
//
// The electric side of a Lorentz/Drude material or a conducting sheet, the
// device side of Engine_Ext_LorentzMaterial::DoPreVoltageUpdates and
// Engine_Ext_Dispersive::Apply2Voltages (engine_ext_lorentzmaterial.cpp,
// engine_ext_dispersive.cpp). The CPU keeps, per dispersion order o and
// component n, a list of cells with coefficients v_int, v_ext (and v_Lor
// for an order with a Lorentz pole) and the state volt_ADE (and
// volt_Lor_ADE). Here every (o, n, cell) is one element e with its own
// target field value, coefficients and state, and the CPU's operand order:
//   pre, with the pole term: L += v_lor*A;  A *= v_int;  A += v_ext*(V - L)
//   pre, without it:                        A *= v_int;  A += v_ext*V
//   apply:                   V = V - A
// The pre update reads V and touches only the element's own state, so the
// elements run in parallel. The CPU applies the orders one after another,
// so a field value in several orders gets several subtractions in order;
// the device groups the elements by target with a stable sort and one
// thread subtracts a target's elements in list order, which gives the same
// result for any list in which every target's elements appear in the CPU's
// order (order-major lists do).
struct gpu_disp;	// opaque: coefficients and state on the device

// Device bytes gpu_disp_create allocates for count elements on at most
// targets field values (with_lor: some element has the pole term).
size_t gpu_disp_bytes_needed(unsigned count, unsigned targets, bool with_lor);
// target[e] is a gpu_core_index into the volt array. v_lor and lor are
// both NULL (no pole term anywhere) or both given: lor[e] != 0 selects the
// pole-term update for element e. Uploads synchronously on stream, state
// zeroed (the CPU starts from +0); NULL on failure. count may be 0.
gpu_disp* gpu_disp_create(unsigned count, const unsigned long long* target, const float* v_int, const float* v_ext,
						  const float* v_lor, const unsigned char* lor, gpu_stream_t stream);
void gpu_disp_destroy(gpu_disp* d);
unsigned gpu_disp_count(const gpu_disp* d);		// elements
unsigned gpu_disp_targets(const gpu_disp* d);		// distinct field values
unsigned gpu_disp_max_run(const gpu_disp* d);		// most elements on one field value
unsigned gpu_disp_lor_count(const gpu_disp* d);		// elements with the pole term
size_t gpu_disp_device_bytes(const gpu_disp* d);
// DoPreVoltageUpdates and Apply2Voltages, asynchronous on stream.
bool gpu_disp_pre(const gpu_disp* d, const float* volt, gpu_stream_t stream);
bool gpu_disp_apply(const gpu_disp* d, float* volt, gpu_stream_t stream);
// The state in element order: a[count] (volt_ADE) and, if l is not NULL,
// l[count] (volt_Lor_ADE; 0 where an element has no pole term). For tests.
// Synchronous.
bool gpu_disp_download_state(const gpu_disp* d, float* a, float* l, gpu_stream_t stream);

// ---- Debye dispersive material (kernels_ext.cu) --------------------------
//
// Device side of Engine_Ext_DebyeMaterial (engine_ext_debyematerial.cpp) and
// Engine_Ext_Dispersive::Apply2Voltages for an n-pole Debye material. Each
// edge e < count has a unique target index in volt, a solve factor, and
// poles >= 1 pole coefficients relax[o*count+e], drive[o*count+e] and state
// pole[o*count+e] (zero-initialised):
//   pre:   pre = 0; for o: W = relax*pole + drive*V; pre += W - pole; pole = W
//   post:  v = (V - pre) * solve; ade = V - v; for o: pole += drive*v
//   apply: V = V - ade
struct gpu_debye;	// opaque: coefficients and state on the device

size_t gpu_debye_bytes_needed(unsigned count, unsigned poles);
// target[e]: unique gpu_core_index into volt; solve[count];
// relax[poles*count] and drive[poles*count] in pole-major order [o*count+e].
// Uploads synchronously on stream, state zeroed; NULL on failure.
gpu_debye* gpu_debye_create(unsigned count, unsigned poles, const unsigned long long* target, const float* solve,
							const float* relax, const float* drive, gpu_stream_t stream);
void gpu_debye_destroy(gpu_debye* d);
unsigned gpu_debye_count(const gpu_debye* d);
unsigned gpu_debye_poles(const gpu_debye* d);
size_t gpu_debye_device_bytes(const gpu_debye* d);
bool gpu_debye_pre(const gpu_debye* d, const float* volt, gpu_stream_t stream);
bool gpu_debye_post(const gpu_debye* d, const float* volt, gpu_stream_t stream);
bool gpu_debye_apply(const gpu_debye* d, float* volt, gpu_stream_t stream);
// Copies pole[poles*count], pre[count], ade[count] (any may be NULL). For tests.
bool gpu_debye_download_state(const gpu_debye* d, float* pole, float* pre, float* ade, gpu_stream_t stream);

// ---- Steady-state E-probe ring buffer (kernels_ext.cu) -------------------
//
// Device side of Engine_Ext_SteadyState's per-step E-probe recording
// (engine_ext_steadystate.cpp). Each timestep writes `count` float probe
// samples into a device ring buffer of length 2*period per probe
// (records[probe * 2*period + rel_pos]) without host synchronisation; the
// host downloads the ring buffer once per period for the double-precision
// period-to-period difference reduction.
struct gpu_ss;

size_t gpu_ss_bytes_needed(unsigned count, unsigned period);
gpu_ss* gpu_ss_create(unsigned count, unsigned period, const unsigned long long* target, gpu_stream_t stream);
void gpu_ss_destroy(gpu_ss* ss);
size_t gpu_ss_device_bytes(const gpu_ss* ss);
bool gpu_ss_record(const gpu_ss* ss, const float* volt, unsigned rel_pos, gpu_stream_t stream);
bool gpu_ss_record_devts(const gpu_ss* ss, const float* volt, const unsigned int* d_ts, unsigned int ts_offset,
						 gpu_stream_t stream);
// Downloads [count][2*period] floats. Synchronous.
bool gpu_ss_download(const gpu_ss* ss, float* out, gpu_stream_t stream);

// ---- Cylindrical coordinates extension (kernels_ext.cu) -------------------
struct gpu_cyl;

size_t gpu_cyl_bytes_needed(const gpu_core_grid& g, bool r0_included);
gpu_cyl* gpu_cyl_create(const gpu_core_grid& g, bool closed_alpha, bool r0_included, const float* vv_r0,
						const float* vi_r0, gpu_stream_t stream);
void gpu_cyl_destroy(gpu_cyl* c);
size_t gpu_cyl_device_bytes(const gpu_cyl* c);
bool gpu_cyl_post_volt(const gpu_cyl* c, float* volt, const float* curr, gpu_stream_t stream);
bool gpu_cyl_post_curr(const gpu_cyl* c, float* curr, gpu_stream_t stream);

// ---- Cylindrical MultiGrid coupling (kernels_ext.cu) ----------------------
struct gpu_cmg;

size_t gpu_cmg_bytes_needed(unsigned base_ny);
gpu_cmg* gpu_cmg_create(unsigned base_ny,
						const unsigned* pos_v_2p_0, const float* w_v_2p_0,
						const unsigned* pos_v_2pp_0, const float* w_v_2pp_0,
						const unsigned* pos_v_2p_1, const float* w_v_2p_1,
						const unsigned* pos_v_2pp_1, const float* w_v_2pp_1,
						const unsigned* pos_i_2p_0, const float* w_i_2p_0,
						const unsigned* pos_i_2pp_0, const float* w_i_2pp_0,
						const unsigned* pos_i_2p_1, const float* w_i_2p_1,
						const unsigned* pos_i_2pp_1, const float* w_i_2pp_1,
						gpu_stream_t stream);
void gpu_cmg_destroy(gpu_cmg* cmg);
size_t gpu_cmg_device_bytes(const gpu_cmg* cmg);
bool gpu_cmg_sync_volt(const gpu_core_grid& g_base, const float* base_volt, const gpu_core_grid& g_inner,
					   float* inner_volt, unsigned rPos, gpu_stream_t stream);
bool gpu_cmg_interp_volt(const gpu_cmg* cmg, const gpu_core_grid& g_base, float* base_volt,
						 const gpu_core_grid& g_inner, const float* inner_volt, unsigned rStart, unsigned rStop,
						 gpu_stream_t stream);
bool gpu_cmg_interp_curr(const gpu_cmg* cmg, const gpu_core_grid& g_base, float* base_curr,
						 const gpu_core_grid& g_inner, const float* inner_curr, unsigned rStart, unsigned rStop,
						 gpu_stream_t stream);

// ---- Energy for the end criteria (kernels_reduce.cu) ---------------------
//
// E = sum of volt^2 and H = sum of curr^2 over n < 3, i < nx-1, j < ny-1,
// k < nz-1 (the cells Engine_Interface_FDTD::CalcFastEnergy visits; the
// caller applies EPS0/MUE0). Each term is the float square, as the CPU forms
// it, widened to double; the sum is a fixed two-pass tree in double, so the
// result is bit-identical on every call for the same fields and grid (it
// differs from the CPU's sequential sum only by rounding, typically a few
// 1e-16 relative). The padding k >= nz is never read.
struct gpu_energy_ws;	// opaque: the partial sums and the result buffers

gpu_energy_ws* gpu_energy_create(const gpu_core_grid& g);	// NULL on failure
gpu_energy_ws* gpu_energy_create_range(const gpu_core_grid& g, unsigned i_begin, unsigned i_end);
void gpu_energy_destroy(gpu_energy_ws* ws);
size_t gpu_energy_device_bytes(const gpu_energy_ws* ws);
unsigned gpu_energy_blocks(const gpu_energy_ws* ws);		// pass-1 blocks
// Launches both passes on stream, copies the two sums back and waits for
// the stream. A grid with no cell gives 0 and 0.
bool gpu_energy_sum(gpu_energy_ws* ws, const float* volt, const float* curr, double* e, double* h,
					gpu_stream_t stream);

// ---- Footprint gather of the host mirror (kernels_gather.cu) -------------
//
// For a fixed list of indices into two field arrays (gpu_core_index
// values; the first count0 into field0, the other count1 into field1):
//   out[t] = field0[idx[t]] for t < count0, field1[idx[t]] after,
// copied to a host buffer (pinned when possible) with one kernel launch and
// one transfer. Values are copied, not computed, so they are the device
// values bit for bit.
struct gpu_gather;	// opaque: the index list and the device and host buffers

gpu_gather* gpu_gather_create();	// empty; NULL on failure
void gpu_gather_destroy(gpu_gather* g);
// Replaces the index list, count0 + count1 entries, every idx[t] < limit
// (else false), growing the buffers as needed; uploads synchronously.
bool gpu_gather_set(gpu_gather* g, const unsigned* idx, size_t count0, size_t count1, size_t limit,
					gpu_stream_t stream);
size_t gpu_gather_count(const gpu_gather* g, int field);	// entries into field 0 or 1
size_t gpu_gather_device_bytes(const gpu_gather* g);
size_t gpu_gather_host_bytes(const gpu_gather* g);
// Gathers into the host buffer, asynchronously on stream: the values in
// gpu_gather_result are valid once the stream has been synchronized.
// Nothing is launched for an empty list.
bool gpu_gather_launch(gpu_gather* g, const float* field0, const float* field1, gpu_stream_t stream);
const float* gpu_gather_result(const gpu_gather* g);

// ---- Frequency-domain field dumps (kernels_fd.cu) -------------------------
//
// The device side of ProcessFieldsFD for E and H dumps (ProcessFieldsFD_GPU):
// at each FD sample, the dump's time-domain field td (what ProcessFields::
// CalcField makes of the engine's fields) is accumulated into one complex
// float array per frequency, acc[f] += td * phasor[f], as
// ProcessFieldsFD::Process does.
//
// td is evaluated on the device the way Engine_Interface_FDTD does it, in
// double with the same operations in the same order, then rounded to float:
//   raw(n,p) = len[n][p[n]] ? (double)field(n,p) / len[n][p[n]] : 0
// (GetRawField / GetRawDualField, type 0), with
//   E none: raw(p)
//   E node: at the upper line raw(p-e_n); len 0: 0; at line 0: raw(p);
//           else raw(p)*wa + raw(p-e_n)*wb
//   E cell: 0 on any upper line; else (raw(p) + raw(p+eP) + raw(p+eP+ePP)
//           + raw(p+ePP)) / 4
//   H none: raw(p)
//   H node: 0 on any upper line or where p[nP] or p[nPP] is 0; else
//           (raw(p) + raw(p-eP) + raw(p-eP-ePP) + raw(p-ePP)) / 4
//   H cell: 0 from the upper line on; else raw(p)*wa + raw(p+e_n)*wb
// (eP, ePP: the unit steps along (n+1)%3, (n+2)%3). The two-tap weights
// come from the host, gpu_fd_weights below, as the CPU computes them.
//
// The samples are batched: each one evaluates td into one of
// GPU_FD_BATCH slots, and when the slots are full (or at gpu_fd_flush) one
// kernel adds the batch to the accumulators, sample after sample in order,
// so every value sees the same float operations as on the CPU while the
// accumulators are read and written once per batch.
#define GPU_FD_BATCH 8

struct gpu_fd_dump
{
	int field;				// 0: E (volt), 1: H (curr), 2: J (volt*kappa), 3: D (volt*epsR), 4: B (curr*mueR), 5: rotH (curr)
	int interp;				// 0 none, 1 node, 2 cell (Engine_Interface_Base::InterpolationType)
	unsigned num[3];		// dump lines per axis
	const unsigned* pos[3];	// their grid lines (ProcessFields::posLines), num[n] each
	// per grid line along axis n (the grid's nx, ny, nz entries each): the
	// edge length (Operator::GetEdgeLength, the dual one for H/B) and the
	// two-tap weights (gpu_fd_weights)
	const double* len[3];
	const double* wa[3];
	const double* wb[3];
	const double* nw[3];	// node widths (Operator::GetNodeWidth, primary) for rotH (field == 5); NULL otherwise
	unsigned mat_start[3];	// bounding box of packed material array (field == 2, 3, 4)
	unsigned mat_num[3];
	const float* mat;		// packed [3][mat_num[0]][mat_num[1]][mat_num[2]] material values (NULL -> 0)
	unsigned freqs;			// frequencies

	gpu_fd_dump()
		: field(0), interp(0), mat(NULL), freqs(0)
	{
		for (int n = 0; n < 3; ++n)
		{
			num[n] = 0;
			pos[n] = NULL;
			len[n] = wa[n] = wb[n] = nw[n] = NULL;
			mat_start[n] = mat_num[n] = 0;
		}
	}
};

// The weights of the two-tap programs for nlines grid lines along an axis,
// as Engine_Interface_FDTD computes them: E node at line p (> 0)
// r = len[p] / (len[p] + len[p-1]), H cell at line p (< nlines-1)
// r = len[p] / (len[p] + len[p+1]); wa = 1.0 - r, wb = r (0 elsewhere).
// Compiled by the caller, so the doubles are the host's.
inline void gpu_fd_weights(int field, unsigned nlines, const double* len, double* wa, double* wb)
{
	for (unsigned p = 0; p < nlines; ++p)
	{
		wa[p] = wb[p] = 0;
		double delta = len[p], other;
		if (field == 0 && p > 0)
			other = len[p - 1];
		else if (field == 1 && p + 1 < nlines)
			other = len[p + 1];
		else
			continue;
		double r = delta / (delta + other);
		wa[p] = 1.0 - r;
		wb[p] = r;
	}
}

struct gpu_fd;	// opaque: tables, td slots, phasors and accumulators

// Device bytes gpu_fd_create will allocate.
size_t gpu_fd_bytes_needed(const gpu_core_grid& g, const gpu_fd_dump& d);
// Uploads the tables synchronously on stream and zeroes the accumulators.
// Lines must lie inside the grid; NULL on failure.
gpu_fd* gpu_fd_create(const gpu_core_grid& g, const gpu_fd_dump& d, gpu_stream_t stream);
void gpu_fd_destroy(gpu_fd* fd);
size_t gpu_fd_device_bytes(const gpu_fd* fd);
size_t gpu_fd_values(const gpu_fd* fd);		// 3 * num0 * num1 * num2
unsigned gpu_fd_pending(const gpu_fd* fd);	// samples in the slots, not yet accumulated
// One sample, asynchronously on stream: evaluate td from field (volt for E,
// curr for H) and keep the phasors (re, im per frequency; the host buffer
// is copied before the call returns); accumulate when the slots are full.
bool gpu_fd_sample(gpu_fd* fd, const float* field, const float* phasors, gpu_stream_t stream);
// Accumulate the pending samples, asynchronously on stream.
bool gpu_fd_flush(gpu_fd* fd, gpu_stream_t stream);
// Flush, then copy frequency f's accumulator (re, im per value, the
// [3][num0][num1][num2] order of ArrayNIJK) to dst and wait for the stream.
bool gpu_fd_download(gpu_fd* fd, unsigned f, float* dst, gpu_stream_t stream);

// Test hook: a kernel launch that fails with a configuration error and
// leaves the device usable. Records the error and returns false.
bool gpu_inject_fault(gpu_stream_t stream);

bool gpu_status_ok();
const char* gpu_status_message();	// "" while ok
void gpu_status_clear();

#endif // GPU_BACKEND_H
