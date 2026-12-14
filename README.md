# openEMS

**openEMS** is a free, open-source FDTD (Finite-Difference Time-Domain) electromagnetic field solver.
It is the core simulation engine of the [openEMS-Project](https://github.com/thliebig/openEMS-Project)
and is used together with [CSXCAD](https://github.com/thliebig/CSXCAD) for geometry and material description.

- **License:** GPLv3
- **Website:** https://openEMS.de
- **Docs:** https://docs.openems.de
- **Discussions:** https://github.com/thliebig/openEMS-Project/discussions

---

## Features

- 3-D FDTD solver for electromagnetic wave propagation
- Cartesian and cylindrical (including multi-grid) coordinate systems
- SIMD-accelerated engines (SSE2, multi-threaded)
- Optional GPU engine (HIP for AMD, CUDA for NVIDIA), bitwise identical to the
  multi-threaded engine on the features it supports
- Uniaxial PML and Mur ABC absorbing boundary conditions
- Total-field / scattered-field (TFSF) excitation
- Lumped RLC elements
- Dispersive materials: Drude, Lorentz, Debye (full multi-polar)
- Near-field to far-field (NF2FF) transformation (standalone tool + library)
- SAR calculations (1g / 10g averaging)
- HDF5 and VTK field dump output
- Scripting via **Octave / Matlab** and **Python** (Cython bindings)

---

## Repository Layout

```
openEMS/
├── openems.h / openems.cpp   # Top-level openEMS class (orchestrator)
├── main.cpp                  # openEMS binary entry point
├── FDTD/                     # Operator + Engine (Yee-mesh EC coefficients, time-stepping)
│   └── extensions/           # Physics add-ons (PML, excitation, lumped elements, …)
├── Common/                   # Processing classes (field dumps, ports, NF2FF, SAR)
├── tools/                    # Utility helpers (array types, constants, …)
├── nf2ff/                    # Near-field to far-field tool (libnf2ff + nf2ff binary)
├── matlab/                   # Octave/Matlab scripting interface
└── python/openEMS/           # Cython bindings + pure-Python helpers (ports, automesh, …)
```

---

## Building

openEMS is normally built as part of the **openEMS-Project** meta-repo using the
`update_openEMS.sh` script, which handles all dependencies automatically.
See the [openEMS-Project README](https://github.com/thliebig/openEMS-Project) for the
recommended full-stack build.

### Stand-alone CMake build

Required dependencies: CSXCAD, fparser, TinyXML, HDF5, VTK, Boost (≥ 1.46,
components: thread, date\_time, serialization, chrono, program\_options).

```bash
mkdir build && cd build
cmake .. \
  -DCMAKE_INSTALL_PREFIX=~/opt/openEMS \
  -DFPARSER_ROOT_DIR=~/opt/openEMS \
  -DCSXCAD_ROOT_DIR=~/opt/openEMS
make -j$(nproc)
make install
```

Developer-local path overrides go in `localConfig.cmake` (gitignored) at the repo
root — this avoids having to pass `-D` flags every time:

```cmake
# localConfig.cmake
SET(CMAKE_INSTALL_PREFIX  "$ENV{HOME}/opt/openEMS")
SET(FPARSER_ROOT_DIR      "$ENV{HOME}/opt/openEMS")
SET(CSXCAD_ROOT_DIR       "$ENV{HOME}/opt/openEMS")
```

The build produces `libopenEMS.so` and the `openEMS` binary, both installed under
`<prefix>/lib` and `<prefix>/bin`.

### Octave post-install

After `make install`, run the Octave setup once to compile the HDF5 helper:
```bash
octave --no-gui --eval "setup()"
```

### Python bindings

The CSXCAD Python module must be installed first (from the CSXCAD repo):
```bash
python3 -m venv ~/.venv/openEMS
source ~/.venv/openEMS/bin/activate

# 1. Install CSXCAD Python module
export CSXCAD_INSTALL_PATH=~/opt/openEMS
cd /path/to/CSXCAD/python && pip install .

# 2. Install openEMS Python module
export OPENEMS_INSTALL_PATH=~/opt/openEMS
cd /path/to/openEMS/python && pip install .
```

Verify from outside the source tree:
```bash
python3 -c "import CSXCAD; print(CSXCAD.__version__)"
python3 -c "import openEMS; print(openEMS.__version__)"
```

### GPU engine (optional)

The GPU engine (`FDTD/gpu/`) runs the time loop on AMD (HIP) or NVIDIA (CUDA)
GPUs — single GPU by default, or opt-in multi-GPU Cartesian x-slab domain
decomposition. It reuses the multi-threaded CPU operator, so a run gives the
same numbers as the multi-threaded engine, bit for bit, on every model it
accepts. It needs CMake ≥ 3.21 and ROCm or the CUDA toolkit; nothing changes
when it is off (the default).

```bash
cmake .. -DENABLE_GPU=ON -DGPU_BACKEND=HIP \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake .. -DENABLE_GPU=ON -DGPU_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=120
```

CUDA needs 12.8 or newer for `120` (RTX 50xx). `FDTD/gpu` also builds as a
project of its own: the kernel library, its unit tests and a benchmark,
without CSXCAD, boost, HDF5 or VTK. Use it to check a GPU toolchain and card
before the full build:

```bash
cmake -S FDTD/gpu -B build-gpu -DGPU_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-gpu -j && ctest --test-dir build-gpu
```

`tests/gpu/nvidia_runbook.md` takes an NVIDIA machine from sources to the
bitwise comparison against the CPU engines.

Selecting it:

| | |
|---|---|
| command line | `openEMS model.xml --engine=gpu --gpu-device=0` |
| multi-GPU (Cartesian) | `openEMS model.xml --engine=gpu --gpu-device=0,1` (or `--gpu-device=all`) |
| Python | `FDTD.Run(sim_path, engine='gpu', gpu_device=0)` |
| environment | `OPENEMS_ENGINE=gpu python3 my_script.py` — the default engine for every run that does not choose one; `OPENEMS_GPU_DEVICE` likewise for the device |

`--gpu-device` takes a single index, `pci:BB[:DD]`, `auto` (default: the first
GPU that drives no display), a comma-separated device list (e.g. `0,1` or
`pci:03,pci:23`) for multi-GPU Cartesian x-slab domain decomposition, or `all`.
The log line `Create FDTD engine (GPU: ...)` names the device that ran (plus a
`GPU engine: multi-GPU x-slab decomposition ...` line when multiple GPUs are
active).

Supported: Cartesian, cylindrical, and cylindrical multi-grid meshes; Gaussian,
Dirac, step, sinusoidal (steady-state detection), custom, and TFSF plane-wave
excitations; PML (UPML), Mur ABC, and local absorbing sheets (`AddAbsorbingBC`,
`MUR_1ST` and `MUR_1ST_SA`); lumped ports and lumped RLC elements; Drude,
Lorentz (electric and magnetic dispersion), Debye, and conducting-sheet
materials; and every probe and field dump (Cartesian frequency-domain E, H, J,
D, B, and rot(H) dumps, including NF2FF boxes, accumulate on the GPU).
Unsupported extensions or multi-GPU on a cylindrical mesh are refused at setup
with error code 4 and no silent CPU fallback. With the engine taken from
`OPENEMS_ENGINE`, a Python script exits with code 4; `engine='gpu'` passed to
`Run()` returns 4 as any setup error does. `engine='gpu'` on a build without
the GPU engine raises `ValueError`.

#### Benchmarks

All GPU results below are bitwise identical (`0` bit difference) to the
multi-threaded CPU engine (`Engine_Multithread`) across all 32 regression
cases, 20/20 Python tests, and 100,000-step long-run checks. Throughput is
openEMS's reported time-loop speed (`cells × steps / loop_s`, including probes
and frequency-domain dumps). Full raw logs and microbenchmarks are recorded in
`tests/gpu/baseline/gpu_results.txt` and `tests/gpu/baseline/cpu_baseline.txt`.

**Test hardware:**
- **CPU:** AMD Ryzen Threadripper 3960X (24 cores / 48 threads, 125 GiB RAM), multi-threaded engine (24 threads)
- **AMD GPU:** 2× AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB VRAM, 960 GB/s peak, 96 MiB Infinity Cache), HIP / ROCm 7.2.4
- **NVIDIA GPU:** NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`, 448 GB/s peak), CUDA 13.4

##### 1. GPU vs. CPU (12 M-cell end-to-end models)

- **`user_pcb_12M`** (`tests/gpu/models/user_pcb_12M.py`, `389×309×101` = 12.14 M cells): PML\_8, conducting-sheet copper (2-order Lorentz ADE), 2 MSL ports + 1 lumped port, lumped RLC elements, and a 5-frequency NF2FF box (12 device FD dumps).
- **`bench_box 12M`** (`tests/gpu/models/bench_box.py`, `251×251×191` = 12.03 M cells): uniform 1 mm mesh, PML\_8 on all six faces, lumped port + PEC dipole + dielectric slab.

| Model | Engine / Stage | Throughput | VRAM (total) | Speedup vs. 24T CPU |
|---|---|---:|---:|---:|
| `user_pcb_12M` | CPU multithreaded (24T Threadripper 3960X) | 0.25 Gcell/s | — | 1.0× |
| `user_pcb_12M` | RTX 5060 Ti (CUDA 13.4, split compressed core)\* | 3.09 Gcell/s | 772 MB | 12.4× |
| `user_pcb_12M` | RX 7900 XTX (HIP, split compressed core) | 7.51 Gcell/s | 869 MB | 30.1× |
| `user_pcb_12M` | RX 7900 XTX (HIP, 1-step fused E+H) | 8.61 Gcell/s | 1,190 MB | 34.5× |
| `user_pcb_12M` | **RX 7900 XTX (HIP, 2-step fused + shell overlap, default)** | **12.95 Gcell/s** | **1,284 MB** | **52.0×** |
| `bench_box 12M` | CPU multithreaded (24T Threadripper 3960X) | 0.21 Gcell/s | — | 1.0× |
| `bench_box 12M` | RTX 5060 Ti (CUDA 13.4, split compressed core)\* | 3.71 Gcell/s | — | 18.0× |
| `bench_box 12M` | RX 7900 XTX (HIP, split compressed core) | 8.27 Gcell/s | — | 40.3× |
| `bench_box 12M` | RX 7900 XTX (HIP, 1-step fused E+H) | 9.50 Gcell/s | — | 46.2× |
| `bench_box 12M` | **RX 7900 XTX (HIP, 2-step fused, default)** | **12.81 Gcell/s** | — | **62.3×** |

*\*Measured on the split compressed core prior to fused E+H stepping and CUDA Graph capture (`OPENEMS_GPU_GRAPH=auto`); `bench_box 12M` with a 101-frequency NF2FF box runs at **12.15 Gcell/s** on RX 7900 XTX (5.1% FD overhead).*

##### 2. Head-to-head vs. upstream `thliebig/openEMS` GPU engine

Measured on the same AMD Radeon RX 7900 XTX (`gfx1100`, ROCm 7.2.4, Release
build) using identical XML models against upstream `thliebig/openEMS` `master`
(`6890c3a`):

| Benchmark | Cells | Steps | This repo (`FDTD/gpu/`) | Upstream `master` (`6890c3a`) | Loop speedup |
|---|---:|---:|---:|---:|---:|
| `user_pcb_12M` (FD + CondSheet) | 12.1 M | 10,000 | **12.59 Gcell/s**\*\* | 6.77 Gcell/s | **1.86×** |
| `pml8_12M` (`251×251×191`) | 12.0 M | 5,000 | **12.92 Gcell/s** | 9.37 Gcell/s | **1.38×** |
| `pec_12M` (`251×251×191`) | 12.0 M | 5,000 | **21.94 Gcell/s** | 16.04 Gcell/s | **1.37×** |
| `pml8_1M` (`101×101×101`) | 1.03 M | 10,000 | **10.47 Gcell/s** | 6.74 Gcell/s | **1.55×** |
| `tfsf_2.2M` (oblique plane wave) | 2.25 M | 4,000 | **11.76 Gcell/s** | 7.16 Gcell/s | **1.64×** |
| `debye_2.2M` (2-pole Debye) | 2.25 M | 4,000 | **11.41 Gcell/s** | 8.38 Gcell/s | **1.36×** |
| `steady_2.2M` (sinusoidal) | 2.25 M | 1,053 | **12.02 Gcell/s** | 7.62 Gcell/s | **1.58×** |

*\*\*Measured before UPML shell overlap, which further raised `user_pcb_12M` to **12.95 Gcell/s**.*

##### 3. Multi-GPU scaling (`1×` vs. `2×` RX 7900 XTX)

Opt-in Cartesian x-slab domain decomposition (`--gpu-device=0,1`) on `PML_8`
grids with host-staged PCIe halo exchange (~48 GiB combined VRAM):

| Grid (`PML_8`) | Cells | 1-GPU split | 1-GPU auto (2-step fused) | 2-GPU auto (2-step fused) | Scaling vs. 1-GPU auto |
|---|---:|---:|---:|---:|---:|
| `240×240×208` | 12.0 M | 8.17 Gcell/s | 12.62 Gcell/s | **15.58 Gcell/s** | **1.23×** (1.91× vs. split) |
| `300×300×268` | 24.1 M | 8.32 Gcell/s | 14.30 Gcell/s | **18.74 Gcell/s** | **1.31×** (2.25× vs. split) |
| `380×380×332` | 48.0 M | 8.63 Gcell/s | 14.36 Gcell/s | **21.32 Gcell/s** | **1.49×** (2.47× vs. split) |

##### 4. CPU operator setup & cache-aware mode selection

- **Multithreaded operator setup** (parallel `Init_EC`, `CalcTimestep`,
  `Calc_ECOperatorPos`, UPML/dispersive setup, and hash-table coefficient
  compression on Threadripper 3960X):
  - `pml8_12M` (12.0 M cells): `18.9 s` → **`5.13 s`** (**3.7×** faster)
  - `user_pcb_12M` (12.1 M cells): `~15 s` → **`3.24 s`** (**4.6×** faster)
- **Cache-aware `OPENEMS_GPU_FUSED=auto`:** queries GPU LLC / Infinity Cache
  size so cache-resident grids stay in low-launch-overhead split mode
  (`pml8_0.2M`: 2.32 → **4.17 Gcell/s**, `pml8_1M`: 8.83 → **9.94 Gcell/s**,
  `pml8_2.2M`: 10.28 → **13.43 Gcell/s**) while larger grids switch to 2-step
  temporally blocked fused stepping automatically.

`tests/gpu/README.md` covers the GPU tests, the comparison harness against the
CPU engines and the remaining environment variables (`OPENEMS_GPU_MIRROR`,
`OPENEMS_GPU_FD`, `OPENEMS_GPU_COEFF`, `OPENEMS_GPU_FUSED`,
`OPENEMS_GPU_GRAPH`, `OPENEMS_GPU_SHELL_OVERLAP`, `OPENEMS_GPU_CORE_LAUNCH`).

---

## Getting Started

After installation, follow the official tutorials to run your first simulation:

- **Octave/Matlab tutorials:** https://docs.openems.de/en/latest/octave/Tutorials/index.html — also available locally in `matlab/Tutorials/`
- **Python tutorials:** https://docs.openems.de/en/latest/python/openEMS/Tutorials/index.html — also available locally in `python/Tutorials/`

---

## Testing

**Octave smoke-test** (fastest sanity check):
```bash
cd .github/smoketests/octave
octave MSL_NotchFilter.m
```

**Python smoke-test:**
```bash
cd .github/smoketests/python
python3 MSL_NotchFilter.py
```

**Full Octave test suite:**
```bash
cd TESTSUITE
octave --no-gui run_testsuite.m          # add --list, --all-engines or a test name
```
It reports PASS/FAIL per test and exits non-zero on failure. See
[TESTSUITE/README.md](TESTSUITE/README.md).

**Python unit tests:**
```bash
python3 -m unittest discover -s python/Tests -p "test_*.py" -v
```

**GPU engine:** the Python suite on the GPU, with the scripts unmodified
(`tests/gpu/expected_fail.txt` lists any excluded or upstream-broken scripts),
and the bitwise comparison against the multi-threaded engine:
```bash
tests/gpu/run_python_suite_gpu.sh --gpu-device 1
python3 tests/gpu/compare.py --cmp gpu --gpu-device 1 --all
```

---

## Contributing

Pull requests are welcome. [AGENTS.md](AGENTS.md) has the working rules —
architecture, build and test cycle, code style, changelog and commit
conventions — and applies to human and AI-assisted contributions alike.
Disclosure and sign-off requirements are in [AI_POLICY.md](AI_POLICY.md).

---

## License

openEMS is free software licensed under the **GNU General Public License v3**.
See [COPYING](COPYING) for the full text.

Copyright © 2010-2026 Thorsten Liebig and contributors.
