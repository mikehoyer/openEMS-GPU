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

The GPU engine (`FDTD/gpu/`) runs the time loop on one AMD (HIP) or NVIDIA
(CUDA) GPU. It reuses the CPU operator, so a run gives the same numbers as the
multi-threaded engine, bit for bit, on every model it accepts. It needs CMake
≥ 3.21 and ROCm or the CUDA toolkit; nothing changes when it is off (the
default).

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
| command line | `openEMS model.xml --engine=gpu --gpu-device=1` |
| Python | `FDTD.Run(sim_path, engine='gpu', gpu_device=1)` |
| environment | `OPENEMS_ENGINE=gpu python3 my_script.py` — the default engine for every run that does not choose one; `OPENEMS_GPU_DEVICE` likewise for the device |

`--gpu-device` takes an index, `pci:BB[:DD]` or `auto` (default: the first GPU
that drives no display). The log line `Create FDTD engine (GPU: ...)` names
the device that ran.

Supported: cartesian meshes, Gaussian, Dirac, step and custom excitations
(not TFSF plane waves), PML (UPML) and Mur boundaries, lumped ports and lumped RLC elements, Drude/Lorentz materials with
electric dispersion, conducting sheets, and every probe and field dump
(frequency-domain E/H dumps, e.g. NF2FF boxes, accumulate on the GPU). Not
supported: TFSF, Debye materials, magnetic (mu) dispersion, sinusoidal
excitation (its steady-state detection), local absorbing sheets (`AddAbsorbingBC`) and cylindrical
coordinates. Such a model is refused at setup with `not supported by the GPU
engine: ...` and setup error code 4; there is no silent fallback to the CPU.
With the engine taken from `OPENEMS_ENGINE`, a Python script then exits with
code 4, since it did not ask for the GPU itself; `engine='gpu'` passed to
`Run()` returns 4 as any setup error does. `engine='gpu'` on a build without
the GPU engine raises `ValueError`.

Speed: on an AMD Radeon RX 7900 XTX (`gfx1100`, ROCm 7.2.4), the 12.1 M-cell
two-layer PCB model (`tests/gpu/models/user_pcb_12M.py`: PML_8, conducting-sheet
copper, lumped and MSL ports, lumped RLC, 5-frequency NF2FF box) runs at
8.6 Gcell/s (~34× the multi-threaded engine on a 24-core Threadripper 3960X) in
1.19 GB of total card VRAM; the 12 M-cell `bench_box` runs at 9.5 Gcell/s
(9.4 Gcell/s with a 5-frequency NF2FF box). On an NVIDIA RTX 5060 Ti (`sm_120`,
CUDA 13.4), `user_pcb_12M` runs at 3.1 Gcell/s in 0.77 GB of card VRAM
(`tests/gpu/baseline/gpu_results.txt`).

`tests/gpu/README.md` covers the GPU tests, the comparison harness against the
CPU engines and the remaining environment variables (`OPENEMS_GPU_MIRROR`,
`OPENEMS_GPU_FD`, `OPENEMS_GPU_COEFF`, `OPENEMS_GPU_FUSED`,
`OPENEMS_GPU_CORE_LAUNCH`).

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
