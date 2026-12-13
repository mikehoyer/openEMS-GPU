# GPU engine tests

Tools for building and validating the GPU FDTD engine against the CPU
engines. None of this is installed or run by the normal build.

| Path | What it is |
| --- | --- |
| `env/build_prefix.sh` | builds fparser, CSXCAD and this tree into a private prefix (`~/opt/openEMS-gpu`) with its own venv |
| `env/fetch_rocm.sh` | unpacks a pinned ROCm into the prefix (the distribution's ROCm 5.7 cannot run on this kernel) |
| `env/check_build_parity.sh` | checks that an `ENABLE_GPU=OFF` build is unchanged |
| `env/cuda_compile_check.sh` | compiles the CUDA backend in a container: nvcc directly, and the standalone kernel project (`cmake -S FDTD/gpu`) with no warnings and `--fmad=false` on every nvcc line |
| `env/fetch_cmake.sh` | unpacks a pinned Kitware CMake into the prefix, for the CUDA containers, which have none |
| `run_gpu_checks.sh` | runs the checks below one after the other on a built prefix (kernels, zoo bitwise in all modes, engine selection, end criteria, mirror, FD, Python suite, throughput, bench_core) and prints a PASS/FAIL table |
| `nvidia_runbook.md` | the run-book for an NVIDIA machine: packages, sources, build, `run_gpu_checks.sh`, a launch-table entry |
| `unit/` | kernel unit tests (ctest, `ENABLE_GPU` builds only); `ref_fdtd.h` is the scalar reference of the core update |
| `bench/` | kernel benchmarks (built with `ENABLE_GPU`, run by hand) |
| `compare.py` | runs the model zoo with two engines and checks the results are bitwise identical |
| `test_engine_select.py`, `test_endcriteria.py`, `test_mirror.py`, `test_fd.py` | engine selection and failure paths, end criteria, host mirror, frequency-domain dumps (see below) |
| `test_user_scale.py` | user-scale validation: a 10-12 M-cell PCB, bitwise at 3000 and 100k steps, exact end criteria, throughput and device memory (see below) |
| `run_python_suite_gpu.sh`, `expected_fail.txt` | the Python suite under `OPENEMS_ENGINE=gpu`, and the scripts the GPU engine refuses |
| `run_python_test.py` | runs an unmodified Python script (e.g. `python/Tests/LumpedRLC.py`) with every `Run()` defaulting to one engine; passes when the script exits 0 and every run printed that engine's banner |
| `models/` | the model zoo, plus `bench_box.py` (throughput benchmark) and `user_pcb_12M.py` (the user-scale PCB, not in `--all`) |
| `baseline/` | measured numbers: `cpu_baseline.txt` (G00), `gpu_results.txt` (G14) |

Use the prefix's venv and run from outside `python/`:

```bash
PY=~/opt/openEMS-gpu/venv/bin/python
REPO=/path/to/openEMS-GPU
cd /tmp
$PY $REPO/tests/gpu/compare.py --list
$PY $REPO/tests/gpu/compare.py --ref multithreaded --cmp basic --all
$PY $REPO/tests/gpu/compare.py --cmp gpu --gpu-device 1 --model pec_cavity
```

## Kernel unit tests and benchmarks

They are plain programs built in the GPU build directory and take
`--device N|pci:BB[:DD]|auto`; `auto` (the default, or
`OPENEMS_GPU_TEST_DEVICE`) skips any card that drives a display.

Without the rest of openEMS, `FDTD/gpu/CMakeLists.txt` configured as its own
project builds just `openEMS_gpu_kernels`, the 10 kernel tests and
`bench_core`. It needs only the GPU toolchain and a C++ compiler; `test_flatten`
and `test_energy_model` need libopenEMS and are left out.
`-DGPU_WARNINGS_AS_ERRORS=ON` turns every warning into an error:

```bash
cmake -S FDTD/gpu -B ~/gpu-kernels -DGPU_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=120
cmake -S FDTD/gpu -B ~/gpu-kernels -DGPU_BACKEND=HIP \
  -DCMAKE_HIP_COMPILER=~/opt/openEMS-gpu/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build ~/gpu-kernels -j16 && ctest --test-dir ~/gpu-kernels
```

`env/cuda_compile_check.sh` builds it in an `nvidia/cuda` container. The CUDA
backend has been compiled this way, never run: `nvidia_runbook.md` covers
running it on an NVIDIA card.

```bash
B=~/opt/openEMS-gpu/build/openEMS-hip
cmake --build $B -j16 && (cd $B && ctest)       # test_backend, test_core, test_excitation, test_upml, test_lumpedrlc, test_mur, test_dispersive, test_energy, test_gather, test_flatten, test_energy_model
$B/tests/gpu/bench/bench_core --min-gbps 650     # 256x256x192, core kernels only
$B/tests/gpu/bench/bench_core --grid 251x251x191 --pml 8 --table 4571 --sweep --stream   # launch shapes and the roofline ("Core kernel tuning")
$B/tests/gpu/unit/test_energy --bench 230x230x230 --max-ms 1   # energy reduction at 12 M cells
$B/tests/gpu/unit/test_gather --bench 250x250x192 --count 64 --max-ms 0.2   # mirror gather at 12 M cells
```

`test_core` runs the core E/H kernels for 200 steps on three odd-sized grids
with random fields and coefficients (zeros, subnormals, tiny values; NaN in
the coefficient padding) and compares both field arrays with `ref_fdtd.h`
after every step, bit for bit. Each grid runs five times: with rows padded
to 32 floats, and in the engine's layout, where rows are not padded
(`nzp = nz`, `GPU_CORE_ZPAD` 1 in `gpu_backend.h`); with coefficient arrays,
and compressed (`gpu_core_coeff`: per half step a table of the distinct
sets, built by `ref_compress_coeff`, with a 32-bit or a 16-bit index per
cell, the padding cells on an all-NaN row), once with every cell its own
set and twice with sets drawn from a pool of 3000 so that rows repeat; and
with the launch shapes 32x8, 128x2, 16x4 and 256x1. The other kernel tests pad their rows
to 32 floats and fill the padding with NaN, so a stray access past `nz`
shows; the kernels take any row length `nzp >= nz`. Padded rows cost as
much as their padded length (`bench_core --grid 389x309x101`: 4.71 Gcell/s
padded to 128, 6.20 unpadded), which is why the engine does not pad. The reference follows the build's
`ENABLE_FLUSH_TO_ZERO`, so the no-flush case needs its own build directory:

```bash
P=~/opt/openEMS-gpu
cmake -S $REPO -B $P/build/openEMS-hip-noftz -DCMAKE_BUILD_TYPE=Release \
  -DFPARSER_ROOT_DIR=$P -DCSXCAD_ROOT_DIR=$P -DENABLE_GPU=ON -DGPU_BACKEND=HIP \
  -DCMAKE_HIP_COMPILER=$P/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DENABLE_FLUSH_TO_ZERO=OFF
cmake --build $P/build/openEMS-hip-noftz -j16 --target test_core
$P/build/openEMS-hip-noftz/tests/gpu/unit/test_core
```

Do not install from that directory. Three deliberately wrong references
(the other denormal mode, the basic engine's lower-z rule, and the basic
engine's current bound k < nz-1) run alongside and must differ from the
device, which shows the inputs reach all three.

The current update follows the multithreaded engine at the top z line: it
updates k = nz-1 too, with the voltage above it read as 0, as engine_sse's
last vector does (the basic engine stops at k < nz-1). `ApplyMagneticBC`
zeroes ii/iv there, so this only matters where something else writes those
currents, such as a UPML slab on the z-max face.

`test_upml` checks the UPML fused into the core kernels against the CPU
sequence UPML pre, core, UPML post (`ref_step_upml`, transliterated from
`engine_ext_upml.cpp`) for 300 steps on eleven cases, each in four variants
(coefficient arrays, and compressed with 32- and 16-bit indices, with the
launch shapes 32x8, 64x4, 128x2 and 16x16): PML on all six faces
(corners and edges), a box barely larger than its PML, uneven sizes, z
faces only, the x-max face only, four random face sets, and two cases whose
slab cells each take one of a few coefficient sets, so that the device's
compressed coefficient table has repeated rows (it must then hold at most
that many rows). Slabs are cut
as `Operator_Ext_UPML::Create_UPML` cuts them; slab values are graded,
disabled ("metal": vvfo 0, vvfn 1, the operator's vv moved into the slab),
PEC (all 0) or carry a subnormal coefficient. Fields, padding and both flux
arrays of every slab must match bit for bit after every step. Wrong
references that must differ: the other denormal mode; no UPML on the slab
currents the core skips (i = nx-1, j = ny-1, which the CPU extension still
visits); currents only to k < nz-1. Random coefficients are no stable
scheme, so the fields grow (up to ~1e13 in 300 steps), but stay finite,
which the test checks.

`test_excitation` checks the excitation kernel against `ref_excitation`
(`ref_fdtd.h`, Engine_Ext_Excitation transliterated) for 300 timesteps:
4000 E and 600 H entries, many of them on the same field value, random
delays, amplitudes and signals, a step-like signal whose `signal[0]` keeps
being added after the end, and a periodic index. Entries that share a target
must be applied in list order, as on the CPU; a reference that applies them
in reverse must differ from the device, which shows the test sees the order.

`test_lumpedrlc` checks the lumped RLC kernels (`gpu_rlc_*`) against
`ref_rlc` (`ref_fdtd.h`, Engine_Ext_LumpedRLC line for line, pointer
rotation included) for 300 timesteps: 3000 entries, 60 % of them on a pool
of 50 field values that includes every face of the grid (k = nz-1 too),
half parallel-like and half series-like with coefficients in the ranges real
elements have (so Il and the J filter stay bounded), zeros and subnormals
mixed in. Before each step the field gets new random values (standing in for
the core update); then pre and apply run. The field with its NaN padding,
Il and all three Vd and J slots must match bit for bit after every step.
Wrong references that must differ from the device: the first entry of a
shared value writes it (the CPU reads every value before writing any, so
the last one does), the pointers never rotate, the other denormal mode.

`test_mur` checks the Mur ABC kernels (`gpu_mur_*`) against `ref_mur`
(`ref_fdtd.h`, Engine_Ext_Mur_ABC line for line) for 300 timesteps with
all six faces of a 17x13x37 grid active, so faces share edges (x-min and
y-min both write Vz at i = j = 0) and the z faces sit on k = 0 and
k = nz-1. Each step runs the engine's order: the pre hooks in reverse list
order, a stand-in for the core update (about half the values get new random
values, the rest keep what the faces wrote), then post and apply in list
order. Values include zeros, subnormals and both signs; coefficients lie
in (-1, 1), mostly negative like real Mur coefficients. The field with its
NaN padding and both states of every face must match bit for bit after
every step. Wrong references that must differ from the device: the faces
applied in reverse order (the shared edges), the pre update contracted into
an FMA, the other denormal mode.

`test_dispersive` checks the Lorentz/Drude voltage ADE kernels
(`gpu_disp_*`) against `ref_disp` (`ref_fdtd.h`, Engine_Ext_LorentzMaterial's
pre update and Engine_Ext_Dispersive's apply line for line) for 300
timesteps on a 17x13x37 grid with four dispersion orders: two with the
Lorentz pole term (`volt_Lor_ADE`), one without, one with the voltage ADE
off (skipped by both hooks). The cell lists overlap, so field values get up
to three subtractions in order, and some components carry the CPU's
inactive coefficients (v_int 1, v_ext 0). Each step runs pre, a stand-in for
the core update, then apply; the field with its NaN padding and both states
of every element must match bit for bit after every step. A second run
without any pole term (two orders on the same cells, the conducting sheet's
shape) covers the other kernel variant. Wrong references that must differ
from the device: the orders subtracted last to first, the pre update
contracted into an FMA, the other denormal mode.

`test_energy` checks the end-criteria energy reduction (`kernels_reduce.cu`)
against `ref_energy` (the basic engine's `CalcFastEnergy` loop: float
squares, a sequential double sum) and `ref_energy_long` (the same squares in
long double) on 13 grids, degenerate ones without a cell included, with
three fills: values over 40 decades with zeros and subnormals, the unit
interval, and values whose squares are all subnormal (which must give 0 in
an `ENABLE_FLUSH_TO_ZERO` build, as on the CPU). The cells the CPU loop
skips hold 1e15 and the padding NaN. Pass: relative error <= 1e-12 against
both references, and five reductions of the same fields return the same
bits. The device sum is a fixed two-pass tree (no atomics), typically 1e-16
from the long double sum; the CPU's sequential sum itself is the less
accurate of the two (up to 1e-13 here). `--bench NXxNYxNZ --max-ms T` times
the whole call (both passes, the copy back, the sync).

`test_gather` checks the footprint gather of the host mirror
(`kernels_gather.cu`): random bit patterns in both fields (normal values,
-0, subnormals, NaNs with payloads; a marker NaN in the padding), index
lists that are sorted, unsorted with repeats, only one field, empty, the
first and last value of each array, growing and shrinking; after the fields
change, the next gather sees the new values; an index at the limit is
refused. Every gathered value must be the device value bit for bit, in the
flush-to-zero build too (a copy does no arithmetic). `--bench` times what a
chunk end pays: the launch, the sync and the scatter into a host array.

`test_fd` checks the frequency-domain dump kernels (`kernels_fd.cu`)
against `ref_fd_*` in `ref_fdtd.h`, which transliterates
`Engine_Interface_FDTD`'s interpolation (`GetRawInterpolatedField` and
`GetRawInterpolatedDualField`) and `ProcessFieldsFD::Process`'s sum. On a
13x11x37 grid with random non-uniform edge lengths (some 0) for both
meshes, E and H dumps with no, node and cell interpolation, each over the
whole grid (every boundary branch), one x line and scattered lines, record
21 samples of random fields (zeros, both signs, subnormals; NaN padding)
with random phasors at 5 frequencies; one dump is read back midway with a
part-filled batch. Every accumulator must equal the reference byte for byte.
A td probe then records one sample with the phasor 1, so the accumulator is
the interpolated field itself, and compares it for all six programs.
Wrong references that must differ from the device: the samples of a batch
summed before they are added, the two-tap programs contracted into an FMA,
`value * (1/delta)` instead of `value / delta`, the other denormal mode. The
double-precision variants rarely survive the rounding to float, so the probe
crafts edge lengths and values that put the result next to a float rounding
tie. `--bench NXxNYxNZ --freqs F [--pml P] [--max-ms T]` times one FD sample
of an NF2FF box (twelve dumps, node interpolation): 0.87 ms at 12 M cells
and 101 frequencies on the 7900 XTX.

## Core kernel tuning

The core E/H update moves 120 bytes per cell-step with coefficient arrays:
per half step the 3 field components read and written (24 B), the 3 of the
other field read (12 B) and 2 x 3 coefficients (24 B). On the RX 7900 XTX
(960 GB/s peak) a plain stream kernel with exactly that traffic and no
neighbours (`bench_core --stream`) sustains 795 GB/s, 6.62 Gcell/s
equivalent; the core reaches 742 GB/s, 6.19 Gcell/s, 93 % of it. Launch
shapes from 16x4 to 256x1 are within 1-2 % of each other there, and a
thread marching through several x planes (keeping the x neighbour in
registers) was slower (5.4-6.0 Gcell/s), so the arrays version is at its
roofline. G15 moved the roofline instead, by moving fewer bytes:

**Compressed coefficients.** Most cells share their coefficients with many
others (same material, same mesh steps), so the engine keeps per half step
a table of the distinct sets, rows of 6 floats (`vv[3], vi[3]` or
`ii[3], iv[3]`), and a row index per cell, 16-bit when a half step has at
most 65536 distinct sets (`gpu_core_coeff`, built by
`Operator_GPU::CompressCoefficients` from the SSE compressed store in
0.1-2 s). A cell-step then moves 76-80 bytes, plus the table rows, which
come from the cache. `bench_core --table ROWS --order linear|random` times
that with ROWS sets per half step (12 M cells, 32x8):

| rows per half step | 4096 | 1 M | 1.5 M | 2 M | 4 M | arrays |
| --- | --- | --- | --- | --- | --- | --- |
| linear order, Gcell/s | 9.79 | 8.61 | 8.04 | 6.41 | 5.87 | 6.09 |
| random order, Gcell/s | 9.56 | 6.54 | 6.20 | 5.89 | 3.79 | 6.09 |

The engine compresses when neither half step has more distinct sets than
the architecture's limit (`gpu_core_table_rows_max`: 2 M rows on gfx1100,
where two tables of 48 MiB fill the 96 MiB Infinity Cache; 65536 for an
architecture not in the table). Real graded models sit near the linear row,
since rows are numbered in order of first use. Compression also frees device
memory: `bench_box` 12 M holds 392 MiB (split) instead of 907 MiB.
`OPENEMS_GPU_COEFF=arrays|compressed|auto` (default `auto`) forces either
form; both are bitwise identical to the CPU engines (`compare.py --cmp-env
OPENEMS_GPU_COEFF=...`).

**Fused 2.5D X-marching E+H stepping and 2-step temporal blocking (`OPENEMS_GPU_FUSED`).**
Split `UpdateVoltages` + `UpdateCurrents` moves at least 76 B/cell-step with
16-bit compressed indices (`volt` and `curr` are each read and written in
separate passes). Fused 1-step (`gpu_core_step_fused`) and 2-step temporally
blocked (`gpu_core_step_fused2`, marching `PX = 12` x-planes per block and
advancing two full E+H steps per VRAM sweep) hold intermediate `V^{n+1}`,
`I^{n+1}`, and `V^{n+2}` in registers and shared memory, handling UPML z-slabs
in-place inside `k_step_fused2_box_z` and the `(x, y)` UPML shell in
`k_step_fused2_shell` (overlapped on an auxiliary stream on planar/short-z
grids `nz <= 128`, controllable via `OPENEMS_GPU_SHELL_OVERLAP=auto|0|1`).
Exact causal light-cone replay (`gpu_core_patch_volt` / `gpu_core_patch_curr`)
recomputes cells affected by extensions so every output is bitwise identical to
split stepping. `OPENEMS_GPU_FUSED=auto|on|1|off` (default `auto`) controls it:
`auto` enables fused stepping (upgrading to 2-step when eligible) when the
split working set exceeds the device's last-level cache (`llc_bytes`, including
RDNA2/3/4 Infinity Cache), coefficient tables fit cache (`<= 512 K` rows per
half step), dirty cells are `<= 10 %` of the grid, and VRAM leaves at least
512 MiB of headroom beyond `VRAMReserve()`. `OPENEMS_GPU_GRAPH=auto|on|off`
controls HIP/CUDA Graph capture of periodic FDTD step blocks (`auto` enables
graphs on CUDA and leaves direct AQL launches default on HIP). Both `test_core`
and `test_upml` verify fused1/fused2 and patch kernels bit for bit against
`ref_fdtd.h`.

**What is left: the UPML.** Both core and UPML coefficient tables use 16-bit
row indices when `<= 65536` distinct rows exist. With PML_8 around 12 M cells
(22 % slab cells), the split core runs at ~8.4 Gcell/s, 1-step fused reaches
~9.9 Gcell/s, and 2-step temporally blocked fused reaches **12.7–14.4 Gcell/s**
on one RX 7900 XTX (and **21.3 Gcell/s** across 2× RX 7900 XTX at 48 M cells).

**Launch shape per architecture.** `gpu_core_launch` (blocks of BX x BY
threads, k fastest, used by split kernels and fused UPML shells) and the table
limit come from a table in `kernels_core.cu`, keyed by the device's
architecture name; the engine logs
`GPU engine: core launch shape 16x4 (table entry for gfx1100)`.
`OPENEMS_GPU_CORE_LAUNCH=BXxBY` overrides it for tuning.
To add an architecture, run on it

```bash
$B/tests/gpu/bench/bench_core --grid 251x251x191 --pml 8 --table 4571 --sweep --stream
$B/tests/gpu/bench/bench_core --grid 251x251x191 --table ROWS --order random   # ROWS 65536 .. 4194304, and without --table
```

and add `{"arch", {BX, BY}, ROWS}` with the fastest shape and the largest
ROWS whose random-order speed is still about that of the arrays. Measured
on gfx1100 (`--pml 8 --table 4571`, Gcell/s; all twelve shapes in
`baseline/gpu_results.txt`):

| grid | 16x4 | 32x8 | 32x2 | 128x2 |
| --- | --- | --- | --- | --- |
| 251x251x191 (bench_box) | 8.32 | 8.24 | 8.29 | 7.60 |
| 389x309x101 (user_pcb_12M) | 7.99 | 7.54 | 7.54 | 7.08 |
| 130x335x245 (tall-z graded) | 8.08 | 8.10 | 8.16 | 8.07 |
| 251x251x191, arrays | 5.24 | 5.26 | 5.28 | 5.29 |

Rows of 101 floats waste less of a 16-wide block than of a 32-wide one,
which is where 16x4 gains; elsewhere the shapes are within 1-2 %.

## The engine inside openEMS

`--engine=gpu` (Python: `Run(..., engine='gpu')`) selects the GPU engine;
`--gpu-device` (Python: `gpu_device=`) picks the card by index, `pci:BB[:DD]`,
`auto` (the default: the first card that drives no display), a comma-separated
device list (e.g. `0,1`) for opt-in multi-GPU Cartesian x-slab domain
decomposition, or `all`. `OPENEMS_ENGINE` and `OPENEMS_GPU_DEVICE` replace the
defaults of both (`OPENEMS_ENGINE=gpu python3 script.py`); an unknown
`OPENEMS_ENGINE` value is an error, and a model refused under it ends a Python
script with the setup code. A build without `ENABLE_GPU` rejects `engine='gpu'`
with a ValueError (the CLI exits with code 2). Any unsupported extension,
multi-GPU on a cylindrical mesh, a device that cannot be used, or too little
free VRAM makes `SetupFDTD` return 4 with a one-line reason; there is no silent
CPU fallback. The run log then shows
`Create FDTD engine (GPU: <runtime>, device N: <name> <arch>, pci ..., X GiB free)`.

`IterateTS` runs upstream's `Engine::IterateTS` one step at a time: the
extension hooks in priority order around the overridden core updates, each
a kernel launch on one stream, with `numTS` counted on the host. At the end
of each chunk (every call, i.e. up to the next processing step) the engine
queues the refresh of the host mirror (`volt_ptr`/`curr_ptr`, which probes
and dumps read through `GetVolt`/`GetCurr`) behind the chunk's kernels,
waits for the device once, checks for errors and scatters the values into
the mirror.

`OPENEMS_GPU_MIRROR` picks how the mirror is refreshed:

- `footprint` (the default): the processing reads a fixed set of values,
  first at timestep 0, where device and mirror are both zero. `GetVolt` and
  `GetCurr` record each value read in a bitmap (one bit per value, 9 MB at
  12 M cells), and from the next `IterateTS` on, every chunk end gathers
  exactly those values on the device and copies them back in one transfer
  (`kernels_gather.cu`): 52 bytes per chunk for a lumped port's two probes.
  A field whose footprint holds more than a quarter of its values (a full
  TD dump) is copied whole instead. A value read later that is not in the
  footprint (a dump or probe with a start time) is a miss: the whole field
  is copied for that timestep, the value joins the footprint, and the run
  warns once (`Engine_GPU: Warning: at timestep N the processing read ...
  values outside the footprint ...`); the summary at the end counts the
  whole-field copies. Results are the same as in `full` mode, bit for bit;
  the footprint only decides what is transferred. The bitmap is not thread
  safe, and nothing in the processing reads fields from several threads.
- `full`: both fields are copied whole at every chunk end (288 MB at 12 M
  cells, pageable).

At `--verbose=1` the engine logs the bitmap size at setup and a summary
when it is deleted (chunk ends, the largest transfer, the chunk-end cost:
the device time between two events around the queued gather and copies,
plus the host time of the scatter). At `--verbose=2` it logs every chunk
end: `GPU engine: chunk end at timestep 185: mirror D2H 52 bytes (volt 1
gathered, curr 12 gathered) in 0.082 ms (device 0.014, host 0.068)`.

Device extensions so far: the excitation (E and H, soft and hard, every
signal type), the UPML, the lumped RLC (series RLC, parallel RLC with
L) and the Mur ABC. openEMS adds a lumped RLC extension to every model with a lumped element
(an `AddLumpedPort` too); a lumped R, C or parallel RC is folded into the
operator coefficients and gives no entries, and then neither engine runs
anything for it (the GPU engine creates no extension). With entries the
device runs the CPU's two hooks: pre updates the parallel inductor current
Il, apply updates Vd, J and the edge voltage. The CPU's rotating pointer
triples stay in place on the device, indexed by the rotation count (mod 3),
and entries that share an edge (overlapping elements) are grouped so that,
as on the CPU, all of them start from the same voltage and the last one in
list order writes it. At `--verbose=1`: `GPU engine: lumped RLC: 6 entries
on 3 edges (shared edges: the last entry writes, as on the CPU)`. Each Mur face
is one extension with the CPU's three hooks on its two tangential
components (pre before the core update, post after it, apply writes the
face line), one thread per face value; faces that share an edge run one
after another in the extension order, so the last one writes the edge, as
on the CPU. The start timestep is the CPU's: a face that holds an
excitation voltage tangential to it stays off until the longest delay plus
the signal length plus 10, and the engine prints the CPU's warning
(`Engine_GPU_Ext_Mur: Warning: Excitation inside the Mur-ABC #2-0 found!!!!
Mur-ABC will be switched on after excitation is done at 709 timesteps!!!`).
At `--verbose=1`: `GPU engine: Mur ABC: zmin face (line 0), 21 x 13 values,
switched on at timestep 709`. 16 bytes per face value (two coefficients,
two states), counted in the free-VRAM check.

A Lorentz/Drude material and a conducting sheet (an order-2 Lorentz
material without the pole term) run the CPU's voltage ADE: the pre hook
updates `volt_ADE` (and `volt_Lor_ADE` in an order with a Lorentz pole)
from the voltage before the core update, the apply hook subtracts
`volt_ADE` of every order from the edge voltage, order by order. Every
(order, component, cell) is one device element; the elements are grouped
by edge, so one thread does an edge's subtractions in the CPU's order. At
`--verbose=1`: `GPU engine: Drude/Lorentz Dispersive Material Extension: 2
orders with the voltage ADE, 41274 values on 22482 edges, Lorentz pole term
in 1 order`. 12 bytes per element plus 12 per edge (21 per element when
some order has a pole term), counted in the free-VRAM check. Only the electric
side exists: a Lorentz material with a magnetic dispersion (`mue_plasma`
in any order, the CPU's current ADE) is refused at setup, `SetupFDTD`
returns 4 with `Engine_GPU: Error: not supported by the GPU engine:
Drude/Lorentz Dispersive Material Extension (mu-dispersive Lorentz/Drude
material: the magnetic (current) ADE)`, and so is a Debye material
(`... Debye Dispersive Material Extension (Debye)`).

The UPML runs inside the core kernels: per slab value the kernel does the
CPU's pre hook, the core update and the post hook in a row, keeping the
pre-hook result in a register (`gpu_backend.h`, "UPML, fused into the core
update"). All slabs (at most one per face) go up together. The fluxes take
24 bytes per slab cell (two arrays, three components); the coefficients are
compressed per half step into a table of the distinct sets (the nine
values vv/vvfo/vvfn of a cell's three components, compared bit for bit) and
a 4-byte row index per cell, so a slab cell reads 4 bytes of index instead
of 36 bytes of coefficients per half step. A graded PML has a few thousand
distinct sets (4121 + 4920 for PML_8 on both 10-12 M-cell PCB models), so
the UPML went from 96 to about 32 bytes per slab cell; on those models that
raised the speed from 4.70 to 5.25 and from 4.44 to 5.00 Gcell/s (G14). The
total is counted in the free-VRAM check (`--verbose=1` logs it with the
table sizes). This equals the CPU only while nothing runs
between UPML's pre and post hooks, i.e. while the UPML extensions come
first in the sorted extension list; `SetupFDTD` returns 4 otherwise
(`the UPML runs inside the core update and must be the highest-priority
extension, but X (priority P) comes before it`). Upstream's SteadyState
(2e6) would, but it is refused anyway. `OPENEMS_GPU_FAULT=priority:P`
gives every other GPU extension priority P to exercise that check. Two
PML faces that share a line (a box exactly one line wider than both PMLs,
which also breaks the CPU engines) are refused at setup; a slab with no
lines is skipped, as it does nothing on the CPU.

Frequency-domain field dumps (dump types 10-15, the NF2FF box with
`frequency=`) are `ProcessFieldsFD_GPU` objects. E and H dumps (types 10 and
11) with no, node or cell interpolation accumulate on the device from the
device fields, without the host mirror: one kernel per sample evaluates the
dump's field the way `Engine_Interface_FDTD` does (in double, the CPU's
operations in the CPU's order, edge lengths and the two-tap weights computed
on the host), rounds it to float and keeps it in one of 8 slots; when the
slots are full, a second kernel adds them to the `complex<float>`
accumulators one sample after the other with phasors computed on the host
with `ProcessFieldsFD`'s own expression. The result is the CPU's bit for bit,
and the accumulators are read and written once per 8 samples. `PostProcess` copies them into `m_FD_Fields` and writes them with the unchanged
`DumpFDData` (HDF5 or VTK). All six Cartesian FD dump types — E, H, J, D, B,
and rot(H) — accumulate on the device (packing a 1-cell-halo material sub-box
for J/D/B and primal node widths for rot(H)). Everything else takes the host
path, plain `ProcessFieldsFD` on the mirror: cylindrical meshes, multi-GPU
runs, a sub-sampled box or one with an optimal resolution, `OPENEMS_GPU_FD=host`
(the default is `device`; anything else makes `SetupFDTD` return 4), and a dump
whose device buffers do not fit in the free VRAM minus 256 MB (a warning on
stderr; `OPENEMS_GPU_FAULT=fd-vram` makes every dump see no free memory). At
`--verbose=1` each dump logs its path and, at the end, its cost:

```
GPU engine: FD dump 'nf2ff_E_0': device accumulation, E-Field Node, 3 x 1 x 233 x 173 values, 101 frequencies, 96.9 MiB
GPU engine: FD dump 'Jf_node': device accumulation, J-Field Node, 3 x 17 x 15 x 19 values, 3 frequencies, 0.2 MiB
GPU engine: FD dump 'Ef_subsampled': host accumulation through the mirror (a sub-sampled box)
GPU engine: FD dump 'nf2ff_E_1': 81 samples, device 4.7169 ms (0.0582 ms per sample), host 2.9517 ms (0.0364 ms per sample), read back in 41.5013 ms
```

Device memory per dump: 8 bytes per value and frequency (the accumulators)
plus 32 per value (the slots). The NF2FF box of a 12 M-cell model at 101
frequencies holds 1.3 GB (as much host memory as the CPU's `m_FD_Fields`),
and costs 1.5 ms per sample on the 7900 XTX, about 2 % of the time loop.
On the host path the faces join the mirror footprint (45271 values for
`nf2ff_monopole_fd`, against 5 on the device path) and the DFT runs
single-threaded on the host. The engine sets FTZ/DAZ on its thread, as
the SSE engines' constructors do, so host processing (probes, host-path
dumps) rounds like theirs.

A failure while running (a launch error at once, an execution error at the
next chunk end) prints `Engine_GPU: Error: ...` once; `RunFDTD` stops with
`RunFDTD: Error: the engine failed, stopping after N timesteps`, still
post-processes and closes the dumps, and `Run` returns. The CLI still exits
0 then. `OPENEMS_GPU_FAULT=1` injects such a failure (a launch with an
invalid configuration, which leaves the device usable) at timestep 100, or
at `OPENEMS_GPU_FAULT_STEP`; `OPENEMS_GPU_FAULT=energy` injects it into the
first energy reduction of the end criteria instead. After such a failure the
device FD dumps are still read back and written.

- `unit/test_flatten` (ctest, with the `test_flatten_models` fixture that
  writes the XML through `unit/write_model_xml.py` with `GPU_TEST_PYTHON`,
  by default the prefix's venv) sets up `lumped_port_r:R25` and `pml_box`
  with `--engine=gpu`, reads the uploaded coefficients back from the device
  and compares them with `Operator::GetVV/GetVI/GetII/GetIV` bit for bit at
  every `(n,i,j,k)`, padding and fields included, and checks that deleting
  the simulation frees the device memory. The upload time of a big model:

  ```bash
  cd /tmp && ~/opt/openEMS-gpu/venv/bin/python $REPO/tests/gpu/unit/write_model_xml.py --out /tmp/flat bench_box:12
  cd /tmp/flat && $B/tests/gpu/unit/test_flatten --device 1 --max-upload-s 2 bench_box_12.xml
  ```

- `run_python_test.py [--engine gpu] [--gpu-device N] [--expect-runs N] [--log F] SCRIPT`
  runs an upstream script unchanged with every `openEMS.Run()` defaulting to
  `engine=...` (and `gpu_device`). The library's `OPENEMS_ENGINE` default
  does the same; the wrapper adds a count of the `Run()` calls (a subclass
  of `openEMS.openEMS` in a child python; `--engine` defaults to
  `$OPENEMS_ENGINE`, else gpu). Pass: the script exits 0 (its own
  closed-form checks), every `Run()` printed the engine's banner, and with
  `--expect-runs` the number of runs is right. `tempfile.gettempdir()` follows
  `TMPDIR`, so two engines can run a script side by side for a byte
  comparison of their probes.

  ```bash
  cd /tmp && OPENEMS_ENGINE=gpu ~/opt/openEMS-gpu/venv/bin/python $REPO/tests/gpu/run_python_test.py \
      --gpu-device 1 --expect-runs 7 $REPO/python/Tests/LumpedRLC.py
  ```

  `LumpedRLC.py` closes its box with MUR on all faces; it passes all 7 runs
  on the GPU, and its 28 probe files are byte-identical to the
  multithreaded engine's (header line aside).
  `Conducting_Sheet.py` (`--expect-runs 4`) passes on the GPU too; its
  runs stop at the multithreaded engine's timesteps (exact end criteria)
  and its 12 probe files are byte-identical.

- `run_python_suite_gpu.sh [--gpu-device N] [--out DIR] [--only-expected|--skip-expected] [name...]`
  runs `python/Tests/run_testsuite.py -v` under `OPENEMS_ENGINE=gpu` on
  every script not in `expected_fail.txt`: each must PASS, and every engine
  banner in its output must be the GPU's (at least one). Then it starts each
  listed script on its own: a `refused` one must exit with code 4 within
  30 s, its `not supported by the GPU engine` line naming the listed
  extension; a `broken` one must fail the same way on the GPU and the
  multithreaded engine before any engine exists (`Debye_Substrate.py`:
  this CSXCAD rejects numpy floats in `SetDispersiveMaterialProperty`).
  About 75 s; Coaxial_Resonator's 400k timesteps take 35-40 s of it.

  ```bash
  cd /tmp && $REPO/tests/gpu/run_python_suite_gpu.sh --gpu-device 1
  ```

  `python/Tests/test_gpu_engine_option.py` (unittest, with the other
  `test_*.py`) covers the option plumbing: `gpu_device=1` becomes
  `--gpu-device=1` (and 0 is kept), `OPENEMS_ENGINE` unset or empty leaves
  the multithreaded CPU engine, a keyword beats the variable, an unknown
  value raises ValueError, a refused model exits 4 under the variable and
  returns 4 with `engine='gpu'`, and `engine='gpu'` raises ValueError on a
  CPU-only build. The GPU checks skip on a CPU-only build; on a GPU build
  `OPENEMS_TEST_CPU_LIB=<ENABLE_GPU=OFF build dir>` runs the ValueError
  checks against that library, and `OPENEMS_GPU_TEST_DEVICE=N` picks the
  card.

- `test_engine_select.py` checks the selection and failure paths through the
  Python binding, each in a child process: a CPU-only library
  (`--cpu-lib <ENABLE_GPU=OFF build dir>`, loaded with `LD_LIBRARY_PATH`)
  raises ValueError; `python/Tests/PlaneWave_TFSF.py` on the GPU returns 4
  and names the TFSF extension; a GPU run of `nf2ff_monopole_fd` with an
  integer `gpu_device` shows the banner, stops cleanly at a device error
  injected at timestep 200 and still writes its FD dumps; `pec_cavity` with `OPENEMS_GPU_FAULT=1` stops after
  100 timesteps, its dumps open in another process (HDF5 locks files still
  open for writing), and a second `Run` in the same interpreter completes;
  `pml_box` with `OPENEMS_GPU_FAULT=priority:1000001` returns 4 (Python and
  CLI) naming the excitation that outranks the UPML, while priority 1e6 (a
  tie the sort resolves in the UPML's favour) and 999999 run and give the
  probe values of a run without the hook; `python/Tests/Debye_Substrate.py`
  on the GPU returns 4 and names the Debye extension; a Lorentz slab with a
  magnetic dispersion (`mue_plasma` with `eps_plasma`, alone, and only in
  the second of two orders) returns 4 (Python and CLI) naming the magnetic
  ADE, while the electric-only slab runs; the interpreter survives all of
  them. `coeff_env` runs `pml_box` through the CLI under the tuning
  variables: `OPENEMS_GPU_COEFF` unset, `compressed` and `arrays`, and
  `OPENEMS_GPU_CORE_LAUNCH=64x2`, each logged and all with identical
  probes and dumps; an invalid launch shape is ignored with a note, and
  `OPENEMS_GPU_COEFF=bogus` refuses the setup with exit 4.

  `Debye_Substrate.py` cannot reach its first `Run()` on any engine with
  the CSXCAD in these prefixes (0306a9f): it passes `numpy.float64` values
  to `SetDispersiveMaterialProperty`, which tests `type(val)==float` and
  then fails with `TypeError: object of type 'numpy.float64' has no len()`.
  The `debye` check therefore replaces `CSPropDebyeMaterial`, in its child
  only, by a subclass that hands that method plain floats; the script and
  CSXCAD are unchanged.

  ```bash
  cd /tmp && ~/opt/openEMS-gpu/venv/bin/python $REPO/tests/gpu/test_engine_select.py \
      --cpu-lib $REPO/build --gpu-device 1
  ```

- `unit/test_energy_model` (ctest, fixture `test_energy_models`) steps
  `lossy_cavity` with `--engine=gpu` to 10 checkpoints and compares
  `Engine_Interface_GPU::CalcFastEnergy` (the device reduction) with
  upstream's `Engine_Interface_FDTD::CalcFastEnergy` evaluated on the full
  host mirror, under FTZ|DAZ and IEEE MXCSR, and the E and H sums with a
  long double sum: relative error <= 1e-12. It runs the simulation twice
  and requires bit-identical energies at every checkpoint; the printed
  digest lets separate processes be compared.

- `test_mirror.py [--gpu-device N] [--only d2h late bench]` checks the
  footprint mirror with the CLI: `lumped_port_r:R50` at `--verbose=2` logs
  every chunk end, each a gather of at most 64 KiB (52 bytes);
  `late_start_dump:pec` through `compare.py` is bitwise identical in both
  mirror modes and against multithreaded, and the footprint run warns
  exactly once; `bench_box` at 12 M cells (2000 steps, setup on 16 threads)
  has a mean chunk-end cost under 0.2 ms and a bitmap under 10 MB. About
  two minutes, most of it the 12 M setup.

  ```bash
  cd /tmp && ~/opt/openEMS-gpu/venv/bin/python $REPO/tests/gpu/test_mirror.py --gpu-device 1
  ```

- `test_endcriteria.py [--gpu-device N] [--only exact wallclock fault]`
  runs the CLI on `lossy_cavity`: with `--exact-endcriteria` and
  EndCriteria 1e-4 the GPU must stop at the basic engine's timestep and
  within one end-criteria interval (the Nyquist number) of the
  multithreaded engine, whose energy is summed in float lanes; the 'large'
  variant (1.2 M cells, 1/50 of the loss) on the default wall-clock schedule
  must print finite energies with growing -dB values after the peak and stop
  at the first report past -50 dB; `OPENEMS_GPU_FAULT=energy` (the first
  energy reduction fails) must stop the run with the engine error instead of
  a made-up end criterion. About a minute in all.

  The energy for the end criteria comes from the device fields, never from
  the host mirror. If the reduction fails the engine fails, and
  `CalcFastEnergy` returns its previous value (0 before the first), so
  RunFDTD's energy ratio stays where it was and the loop stops at the next
  `IterateTS` with the engine error.

- `test_fd.py [--gpu-device N] [--only nf2ff dumps vram bench antennas]`
  checks the frequency-domain dumps: `nf2ff_monopole_fd` (1 and 51
  frequencies) and `fd_dumps` (every dump type, interpolation and path)
  through `compare.py --fd device host`, bitwise against multithreaded, with
  every dump on the expected path (the log lines above), the NF2FF faces
  out of the mirror footprint (5 values instead of 45271), and nf2ff Dmax
  and Prad within 1e-6 of the CPU's (they are equal); the `fd-vram` fallback,
  bitwise; `bench_box` at 12 M cells with an NF2FF box at 101 frequencies,
  where the FD cost per sample (device time plus host time of all twelve
  dumps) must stay under 5 ms; `python/Tests/NF2FF_Antennas.py` on the GPU
  (its own assertions, both runs on the GPU, the monopole's ten FD dumps on
  the device). About three minutes, most of it the 12 M setup.

  ```bash
  cd /tmp && ~/opt/openEMS-gpu/venv/bin/python $REPO/tests/gpu/test_fd.py --gpu-device 1
  ```

- `env/asan_check.sh [--gpu-device N]` builds an AddressSanitizer variant
  (host code of libopenEMS and of the kernel library; never installed) in
  `~/opt/openEMS-gpu/build/openEMS-hip-asan` and runs `test_excitation`,
  `test_energy`, `test_upml`, `test_lumpedrlc`, `test_mur`, `test_dispersive` and the CLI on `pec_cavity`,
  `exc_duplicates`,
  the fault path, `lossy_cavity` with `--exact-endcriteria` with and without
  `OPENEMS_GPU_FAULT=energy`, `pml_box`, and `pml_box` with a priority that
  outranks the UPML (exit 4); for the footprint mirror, `test_gather`,
  `late_start_dump:pec` (exactly one footprint warning), `lumped_port_r:R50`
  at `--verbose=2` and `pec_cavity` with `OPENEMS_GPU_MIRROR=full`; and
  `lumped_rlc:overlap_pml` (six RLC entries on three edges); and
  `mur_exc_face` at `--verbose=1` (two Mur faces, the start-TS warning for
  the one holding the excitation); `test_dispersive`, `drude_box:multi` at
  `--verbose=1` (two Lorentz orders, the pole term) and
  `cond_sheet_msl:copper` (the conducting sheet); `test_fd`,
  `nf2ff_monopole_fd:f51` (device FD dumps), the same with a device error
  at timestep 200 and with `OPENEMS_GPU_FAULT=fd-vram`, and
  `fd_dumps:device` and `:host`, each with the expected number of dumps on
  each path. Leaks of the
  ROCm runtime, and one upstream leak every engine has (an
  `HDF5_File_Writer` per HDF5 dump, `ProcessFields::InitProcess`), are
  suppressed in `env/lsan_gpu.supp`; anything else fails.

## User-scale validation

`test_user_scale.py` runs one large model with the multithreaded engine
(reference) and the GPU engine through the `openEMS` executable and checks
the plan's user-scale rung (G14):

| Check | What passes |
| --- | --- |
| `bitwise` | NrTS 3000, end criteria off: every output file, the step count and the model's post-processed results identical (compare.py's rules) |
| `long` | the same at NrTS 100000 (S-parameters included); not identical but max abs(delta S) <= 1e-4 reports TOLERANCE (exit 3), which needs a written cause |
| `endcrit` | `--exact-endcriteria` with the model's `END_CRITERIA` (default 1e-5): both engines reach it, and the GPU stops within one end-criteria interval (the excitation's Nyquist number) of the multithreaded engine; when both stop at the same step their outputs are compared as well |
| `perf` | GPU only, 20000 steps at `--verbose=1`: time-loop speed >= `--min-gcells` (4.5), and the rise of the card's `mem_info_vram_used` during the run (HIP runtime included) <= 1.5 GB + 13 MB per frequency of the model's frequency-domain dumps; the engine's own account (its `GPU engine: device memory` line plus the FD dumps' lines) is printed next to it |

```bash
PY=~/opt/openEMS-gpu/venv/bin/python; T=$REPO/tests/gpu/test_user_scale.py
cd /tmp
$PY $T --gpu-device 1 --ref-cache ~/gpu_refcache --keep        # user_pcb_12M, all four checks (about 2 h, nearly all CPU)
$PY $T --gpu-device 1 --only perf                               # 1 min
$PY $T --model-path DIR --model my_adapter:case --gpu-device 1  # a model outside the zoo
```

The default model, `models/user_pcb_12M.py`, is a 12.1 M-cell two-layer FR4
board at 978 MHz whose copper is all conducting sheet, a microstrip with an
MSL port at each end, a printed dipole on a lumped port, a series RLC, a
shunt R and a shunt C, current probes, PML_8 and an NF2FF box recording 5
frequencies in the frequency domain. Its physics checks (passive, matched
line, transmitting line, directivity) judge only a run of at least three
excitation lengths.

Any `compare.py` model module works, so a user's own script can be checked
through a small adapter that builds the model with the user's code, does
what the script does before `Run()`, and returns the ports and NF2FF box for
`post()`; `--model-path` adds its directory.

The reference runs take an hour or more each at 12 M cells and 100k steps.
They are cached in `--ref-cache`, keyed by the XML (without the random
display colours CSXCAD gives each property), the engine, the thread count
and the executable, so a GPU-side change only reruns the GPU.
`--ref-openems EXE --ref-lib DIR` run the reference with a copy of the
executable and `libopenEMS` (through `LD_LIBRARY_PATH`), so that
reinstalling the prefix cannot disturb a reference run in progress.
`--json FILE` appends the numbers of each model as one JSON line;
`baseline/gpu_results.txt` holds the G14 measurements.

## compare.py

Each model case is built once in Python and written to one XML file, and
every engine runs that same file with the `openEMS` executable of the prefix
(`--openems` picks another), each in its own directory. `--runner python` runs
it through `openEMS.Run()` in a child process instead.

Two runs are identical when:

- they wrote the same set of files;
- text files (probes, port traces, the `et`/`ht` excitation signals) are
  byte-identical, except the header line that carries the wall-clock time of
  the run;
- HDF5 files have the same groups, datasets and attributes, and every
  dataset passes `np.array_equal` (+0 and -0 compare equal, NaN only equals
  NaN);
- any other file is byte-identical (VTK files apart from the
  `Array 0x...` names VTK makes of pointer addresses);
- both ran the same number of timesteps;
- the model's post-processed results (S-parameters, NF2FF) are equal.

The first difference is printed with its file and index, e.g.

```
DIFFERENT  basic != multithreaded
  first difference: E_probe: line 22, column 3: 2.42132607298e-05 != 2.42132625061e-05
  also differ: Et.h5, H_probe, Ht.h5
```

Exit codes: 0 identical, 1 different, 2 a run or setup failed, 3 identical
but a model check failed. A model check is the model's own physics check, or
an "Unused primitive" warning in the reference log: a primitive openEMS
ignored means the model is not what it claims to be.

Options worth knowing:

- `--cmp` takes several engines; `--model NAME[:CASE]` repeats; `--all` runs
  every case of every model.
- `--ref-env`/`--cmp-env KEY=VALUE` set the environment of the reference or
  test runs, e.g. `--cmp-env OPENEMS_GPU_MIRROR=full`. A comparison of
  one engine with itself under two environments works too.
- `--mirror footprint full` runs each `gpu` of `--cmp` once per host mirror
  mode, so `--cmp gpu --all --mirror footprint full` checks both against the
  reference; `--ref gpu --ref-env OPENEMS_GPU_MIRROR=full --cmp gpu --mirror
  footprint --all` compares the two modes directly.
- `--fd device host` runs each `gpu` of `--cmp` once per frequency-domain
  dump path (`OPENEMS_GPU_FD`); with `--mirror`, once per combination.
- `--inject nrts|material` perturbs the test runs (one more timestep, or the
  first material's permittivity changed by 1e-6 relative). The comparison
  must then fail; this is how the harness is tested.
- `--nrts N` runs every engine for N timesteps instead of the model's NrTS,
  e.g. `--model pml_box --nrts 3000` (the zoo keeps 2000 so the basic engine
  stays within its time budget).
- `--threads N` (default 8) for the multithreaded engine. Its default of 0
  starts with one thread and adds more every few seconds, which makes short
  runs slow.
- `--model-path DIR` also looks for `--model` modules in DIR, for models
  that do not belong in the zoo (an adapter for a user's script).
- `--ref-openems EXE` runs the reference with another openEMS executable,
  e.g. a build of an earlier revision: `--ref-openems OLD/openEMS --cmp
  multithreaded --all` shows that a change left the CPU engine's results
  alone.
- `--keep`, `--work DIR`: run directories are deleted when identical unless
  `--keep`; on any failure they are kept and their location printed.

### Things the harness takes care of

- **EndCriteria=0 does not survive the XML.** In Python, `EndCriteria=0`
  turns the end criterion off. Written to XML it reads back as "not set" and
  becomes the default 1e-6 (`openEMS::ParseFDTDSetup`), so an open model
  stops early, at a step that depends on wall-clock time. The harness
  requires `EndCriteria=0` from every model, writes `endCriteria="1e-300"`
  instead, and fails a run that stops before NrTS.
- **The basic engine does not flush denormals.** The SSE and multithreaded
  engines set FTZ/DAZ (`tools/denormal.h`); the basic engine never does, so
  it keeps subnormal values the others flush to zero. In pml_box this leaves
  one value in 10800 of one dump frame different in the last bits (around
  1e-24). The harness preloads a two-line library into basic runs that sets
  the same MXCSR bits, and then basic matches bit for bit. `--no-basic-ftz`
  shows the raw behaviour, and is the right choice for an
  `ENABLE_FLUSH_TO_ZERO=OFF` build.
- **Write2XML keeps 7 significant digits of primitive coordinates** but full
  precision for mesh lines. A zero-thickness box placed on an unrounded line
  can then miss it, and openEMS drops it with an "Unused primitive" warning.
  The models round their mesh lines (`models/_mesh.py`).

## The model zoo

`compare.py --list` prints the models and their cases. All use a fixed NrTS,
and each runs in well under 60 s on the CPU.

| Model | Cases | Exercises |
| --- | --- | --- |
| `pec_cavity` | soft, hard, custom, dirac, step | core update, graded mesh, lossy dielectric, E and H sources with delay, all four excitation types and signal kinds, all probe types, full TD dumps |
| `exc_duplicates` | default | excitation entries sharing edges (a wire over its own path plus a box on it), applied in order |
| `pml_box` | default | UPML on six faces, corners |
| `engine_compare_cavity` | mur, pml | `TESTSUITE/enginetests/engine_compare.m` exactly; MUR replaced by PML_8 |
| `lumped_port_r` | R25, R50, R100 | AddLumpedPort, lumped R folded into the operator; S11 = (R-50)/(R+50) within 0.01 |
| `lumped_rlc` | series, parallel, series_pml, parallel_pml, overlap_pml, rc_pml | LumpedRLC extension, both branches, in the loop of `python/Tests/LumpedRLC.py`; MUR as there, or PML_8 (`_pml`); `overlap_pml`: two series elements on the same three edges (the last one writes); `rc_pml`: a parallel RC folded into the operator, no entries |
| `cond_sheet_msl` | copper, resistive | conducting sheet (dispersive ADE), MSL ports, substrate |
| `msl_ports` | default | MSL ports, Mur and PML together; the limits of `msl_port.m` |
| `mur_exc_face` | default | Mur face holding an excitation (start-TS gate) |
| `late_start_dump` | default, pec | dumps and a probe with StartTime/StopTime (the footprint mirror's miss path); MUR walls, or PEC walls (`test_mirror.py` runs both) |
| `nf2ff_monopole_fd` | f1, f51 | NF2FF box with FD recording, PEC mirror; Dmax and efficiency |
| `fd_dumps` | device, host | FD dumps of every kind on a graded mesh: E/H with no, node and cell interpolation over the whole grid, a sub-box, a plane, a late start and a VTK file (the device path); J, rot(H), D, B, sub-sampled and optimal-resolution boxes (the host path) |
| `lossy_cavity` | default | PEC box of two lossy dielectrics, energy decay (the end-criteria model of `test_endcriteria.py`) |
| `drude_box` | drude, lorentz, multi | Lorentz/Drude electric material (the voltage ADE without the sheet) on the MUR face line and inside a PML; `lorentz`: the pole term; `multi`: two materials, order lists that differ and overlap, an anisotropic one with inactive components, a source inside the block (ADE apply before the excitation) |

A model is a module in `models/` with:

- `CASES`, a list of case names (the first is the default);
- `build(case)`, returning `(openEMS object, ctx)`; the model sets
  `NrTS` and `EndCriteria=0`, and `ctx` is whatever `post` needs (ports,
  the NF2FF box);
- optionally `patch_xml(root, case)`, to set what the Python API cannot
  (e.g. a dump's StartTime);
- optionally `post(sim_path, case, ctx)`, returning a dict of arrays that
  are compared exactly between the engines; the run's log is
  `sim_path + '.log'`;
- optionally `check(results, case)`, returning `(name, ok, detail)` tuples:
  a physics sanity check on `post`'s results, applied to every run;
- optionally `VERBOSE`, the openEMS verbose level of every run (when `post`
  reads something openEMS only logs when verbose).

Add it to `MODELS` in `compare.py` so that `--all` runs it.
