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

Speed: on an AMD Radeon RX 7900 XTX (`gfx1100`, ROCm 7.2.4) with 2-step
temporally blocked fused E+H stepping (`OPENEMS_GPU_FUSED=auto`):

- 12.1 M-cell two-layer PCB (`tests/gpu/models/user_pcb_12M.py`: PML_8,
  conducting-sheet copper, lumped/MSL ports, lumped RLC, 5-frequency NF2FF):
  **12.9 Gcell/s** (~50× the multi-threaded engine on a 24-core Threadripper
  3960X; CPU operator setup accelerated ~4.6× to ~3.2 s).
- 12 M–48 M-cell PML_8 grids: **12.7–14.4 Gcell/s** on 1× RX 7900 XTX, scaling
  to **21.3 Gcell/s** on 2× RX 7900 XTX (`--gpu-device=0,1`, 48 M cells, 2-step
  fused multi-GPU even over host-staged PCIe; ~48 GiB combined VRAM).
- On an NVIDIA RTX 5060 Ti (`sm_120`, CUDA 13.4): `user_pcb_12M` runs at
  3.1+ Gcell/s in 0.77 GB VRAM (`tests/gpu/baseline/gpu_results.txt`), with
  CUDA Graph capture enabled automatically (`OPENEMS_GPU_GRAPH=auto`).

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
(`tests/gpu/expected_fail.txt` lists the ones it refuses), and the bitwise
comparison against the multi-threaded engine:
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
