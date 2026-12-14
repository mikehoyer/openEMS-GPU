# Run-book: building and validating the GPU engine on an NVIDIA card

The GPU engine shares one source for AMD (HIP) and NVIDIA (CUDA). On an NVIDIA
card it must give the same bits as the multi-threaded CPU engine, just as on
AMD. This run-book takes an NVIDIA Linux machine from sources to the full
bitwise and performance check suite.

Reference verification was performed on an **NVIDIA GeForce RTX 5060 Ti 16 GB**
(`sm_120`, Xeon E-2174G, Fedora 44, CUDA 13.4, gcc 16.2, CMake 4.3); any Linux
machine with CUDA 12.8+ works the same way — pass `--cuda ARCH` and
`-DCMAKE_CUDA_ARCHITECTURES=ARCH` for other compute capabilities (e.g. `86`,
`89`, `90`, `120`).

**Pass:** step 3 ends with every step `PASS`. Its `zoo` step runs
`compare.py --cmp gpu --all` and must report `IDENTICAL` for every case.

## What is verified in CI/containers vs. on real hardware

Checked in containers without an NVIDIA GPU:

| Check | Toolchain | Result |
| --- | --- | --- |
| `env/cuda_compile_check.sh`: every `.cu` with `nvcc` (`-ftz=true` and `false`, warnings as errors), tests linked against static `cudart` | CUDA 12.8.1 and 13.4.2 (Ubuntu 24.04, gcc 13); CUDA 13.4 on Fedora 44 (gcc 16.2) | passes |
| Standalone kernel project `cmake -S FDTD/gpu -DGPU_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=120`: zero warnings, `--fmad=false -prec-div=true -prec-sqrt=true -ftz=...` on every `nvcc` line | CMake 3.21.7 (minimum) with CUDA 12.8; CMake 4.3 with CUDA 13.4 | passes |
| Full openEMS build with `env/build_prefix.sh --cuda` (fparser, CSXCAD, openEMS with `ENABLE_GPU=ON GPU_BACKEND=CUDA`, both Python packages in a venv) | Fedora 44 with step 0 packages + CUDA 13.4 | builds cleanly, 14 ctest tests registered |

Verified on real NVIDIA hardware (`sm_120`, RTX 5060 Ti 16 GB):
- kernels match the scalar reference bit for bit (`--fmad=false` and FTZ);
- the full 32-case model zoo matches the multi-threaded CPU engine bit for bit;
- throughput and launch-shape tuning for `sm_120`.

## Reference results (RTX 5060 Ti 16 GB, `sm_120`)

RTX 5060 Ti 16 GB (`sm_120`, driver 595.80, CUDA toolkit 13.4, gcc 16.2,
CMake 4.3):

- **2a (standalone kernels):** 10/10 kernel tests passed; `test_backend`
  confirmed FMA contraction off, flush-to-zero on.
- **2b (full build):** zero compiler warnings, banner
  `gpu -- CUDA 13040, archs 120`, 14 ctest tests registered.
- **3 (`run_gpu_checks.sh --gpu-device 0`):** all steps `PASS`:

| Step | Result | Time |
| --- | --- | --- |
| `kernels` | 14/14 | 80 s |
| `zoo` | 32/32 `IDENTICAL` (`footprint` and `full` mirror) | 248 s |
| `coeff` | 32/32 `IDENTICAL` (`arrays` and `compressed`) | 2 × 202 s |
| `fd` | 4/4 `IDENTICAL` (`device` and `host`) | 19 s |
| `engine` | 7 checks pass (`cpu_only` skipped without `--cpu-lib`) | 10 s |
| `endcrit` | exact: GPU, basic and multithreaded all stop at 1210; `wallclock` and `fault` pass | 108 s |
| `mirror` | 3 checks; chunk-end refresh 0.007 ms mean (limit 0.2 ms) | 49 s |
| `testfd` | 5 checks; device and host FD dumps bitwise identical; dipole/monopole NF2FF pass | 68 s |
| `pysuite` | 13 passed; expected refusals exit 4 | 38 s |
| `perf` | `user_pcb_12M`: 3.09 Gcell/s (with `sm_120` launch entry, floor 2.2), 771.8 MB card VRAM rise (limit 1565.0 MB) | 106 s |
| `bench` | completed (full numbers in `baseline/gpu_results.txt`) | 470 s |

## 0. System packages

On Fedora:
```bash
sudo dnf install gcc-c++ make cmake git boost-devel tinyxml-devel vtk-devel hdf5-devel CGAL-devel python3-devel
```

On Ubuntu / Debian:
```bash
sudo apt install g++ make cmake git libboost-all-dev libtinyxml-dev libvtk9-dev libhdf5-dev libcgal-dev python3-dev python3-venv
```

Python packages (`numpy`, `h5py`, `matplotlib`, `scipy`, `Cython`) are
installed into the prefix venv via `pip`. Verify `nvidia-smi` works and the
driver supports your CUDA toolkit version (without a compatible driver, runs
fail at setup with `CUDA error 35`).

Step 2a (standalone kernels) needs only `nvcc`, `g++`, and `cmake`.

## 1. Sources

Clone openEMS-GPU and the CSXCAD / fparser dependencies:

```bash
git clone https://github.com/mikehoyer/openEMS-GPU.git ~/openEMS-GPU
mkdir -p ~/openEMS-Project
git clone https://github.com/thliebig/CSXCAD.git ~/openEMS-Project/CSXCAD
git clone https://github.com/thliebig/fparser.git ~/openEMS-Project/fparser
```

## 2. Build

### 2a. Kernels only (fast toolchain check, no system `-devel` packages)

Builds `openEMS_gpu_kernels`, the 10 kernel unit tests, and `bench_core`:

```bash
cd ~/openEMS-GPU
cmake -S FDTD/gpu -B ~/gpu-kernels -DGPU_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build ~/gpu-kernels -j$(nproc)
ctest --test-dir ~/gpu-kernels --output-on-failure
~/gpu-kernels/tests/gpu/unit/test_backend
```

`test_backend` must print `contraction: ... -> off` and
`flush-to-zero: ... -> on (built with FTZ on)`.

### 2b. Full openEMS + Python build

```bash
cd ~/openEMS-GPU
tests/gpu/env/build_prefix.sh --cuda 120 --deps-src ~/openEMS-Project \
  --build-dir ~/opt/openEMS-gpu/build/openEMS-cuda --jobs $(nproc)
```

This builds fparser, CSXCAD, and openEMS into `~/opt/openEMS-gpu` with a
venv at `~/opt/openEMS-gpu/venv`. The GPU-enabled `libopenEMS` links the CUDA
runtime statically. Check the banner with `~/opt/openEMS-gpu/bin/openEMS --help`.

## 3. Run the verification suite

```bash
cd ~/openEMS-GPU
tests/gpu/run_gpu_checks.sh --gpu-device 0 --out ~/gpu-checks 2>&1 | tee ~/gpu-checks.txt
```

Individual steps can be run by name, e.g. `tests/gpu/run_gpu_checks.sh --gpu-device 0 zoo`.

| Step | What must hold |
| --- | --- |
| `kernels` | `ctest` in the build directory: all 14 unit tests |
| `zoo` | `compare.py --cmp gpu --all --mirror footprint full`: `IDENTICAL` for all 32 cases |
| `coeff` | the same with `OPENEMS_GPU_COEFF=arrays` and `compressed` |
| `fd` | frequency-domain dumps, `device` and `host` paths |
| `engine` | `test_engine_select.py`: selection, refusals, failure paths, env vars |
| `endcrit` | device energy and end criteria (`wallclock` requires an idle GPU) |
| `mirror`, `testfd` | host mirror and FD dump checks |
| `pysuite` | `python/Tests` under `OPENEMS_ENGINE=gpu` |
| `perf` | `user_pcb_12M` (12.1 M cells, PML_8, 5 FD freqs): `>= --min-gcells`, VRAM `<= 1.565 GB` |
| `bench` | `bench_core` sweep, stream roofline, and table-size study |

**If `zoo` reports `DIFFERENT`:** rerun the failing case with `--keep`:

```bash
P=~/opt/openEMS-gpu; cd /tmp
$P/venv/bin/python ~/openEMS-GPU/tests/gpu/compare.py --cmp gpu --gpu-device 0 --model NAME:CASE --keep
```

Check `kernels` and `test_backend` first; the usual causes of bitwise
differences on a new toolchain are FMA contraction or FTZ settings.

## 4. Adding a launch-table entry for another NVIDIA architecture

`sm_120` already has an entry in `LAUNCH_TABLE` (`FDTD/gpu/kernels_core.cu`).
Other architectures (`sm_86`, `sm_89`, `sm_90`, etc.) default to `32x8` blocks
and a 65,536-row table limit (note that `test_engine_select.py`'s `coeff_env`
check expects a `table entry for ARCH` log line once an entry is added).

From `~/gpu-checks/bench.log`:
1. Pick the fastest block shape from the `--pml 8 --table 4571 --sweep` table.
2. Pick the largest `ROWS` whose random-order speed stays at or above the
   arrays baseline.
3. Add `{"sm_XX", {BX, BY}, ROWS}` to `LAUNCH_TABLE` in `FDTD/gpu/kernels_core.cu`,
   rebuild, and re-run `kernels zoo coeff engine perf`.

## 5. Notes

- **Host compiler.** If `nvcc` rejects a newer `g++` (`unsupported GNU version`),
  pass `-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler` (or
  `--cmake-arg -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler` to `build_prefix.sh`).
- **Display card.** `--gpu-device auto` skips GPUs driving a display; on a
  single-GPU desktop it falls back to device 0 with a warning. Pass
  `--gpu-device 0` explicitly.
- **Device memory measurement.** The `perf` step measures whole-card VRAM rise
  (`nvidia-smi` / `mem_info_vram_used`), so run `perf`, `bench`, and `testfd`
  on an otherwise idle GPU.
