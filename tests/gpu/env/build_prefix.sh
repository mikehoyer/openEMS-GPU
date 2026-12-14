#!/usr/bin/env bash
# Build fparser, CSXCAD and this openEMS tree into a private prefix, plus a
# venv holding the CSXCAD and openEMS Python packages built against it.
#
# The prefix is separate from any existing openEMS install so that the GPU
# work never touches a working CPU installation: the script refuses to build
# into $PROTECTED_PREFIX and checks that the files there are unchanged.
#
# Usage: tests/gpu/env/build_prefix.sh [options]
#   --prefix DIR      install prefix (default ~/opt/openEMS-gpu)
#   --deps-src DIR    openEMS-Project checkout holding fparser/ and CSXCAD/
#                     (default ~/tools/openEMS-Project)
#   --build-dir DIR   build dir for this repo (default <repo>/build)
#   --jobs N          make -j (default 16)
#   --skip-deps       do not rebuild fparser/CSXCAD (C++ and Python)
#   --skip-python     do not (re)build the venv packages
#   --gpu [ARCH]      configure with -DENABLE_GPU=ON -DGPU_BACKEND=HIP for
#                     CMAKE_HIP_ARCHITECTURES ARCH (default gfx1100) using the
#                     ROCm from fetch_rocm.sh or --rocm DIR
#   --rocm DIR        ROCm for --gpu (default PREFIX/rocm)
#   --cuda [ARCH]     configure with -DENABLE_GPU=ON -DGPU_BACKEND=CUDA for
#                     CMAKE_CUDA_ARCHITECTURES ARCH (default 120, RTX 50xx);
#                     nvcc from PATH or /usr/local/cuda/bin (CUDA >= 12.8)
#   --cmake-arg ARG   extra argument for this repo's cmake (repeatable)

set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
PREFIX=$HOME/opt/openEMS-gpu
DEPS_SRC=$HOME/tools/openEMS-Project
BUILD_DIR=$REPO/build
JOBS=16
GPU=0
HIP_ARCH=gfx1100
CUDA_ARCH=
ROCM=
SKIP_DEPS=0
SKIP_PYTHON=0
EXTRA_CMAKE=()
PROTECTED_PREFIX=${PROTECTED_PREFIX:-$HOME/opt/openEMS}

while [ $# -gt 0 ]; do
	case $1 in
		--prefix) PREFIX=$2; shift ;;
		--deps-src) DEPS_SRC=$2; shift ;;
		--build-dir) BUILD_DIR=$2; shift ;;
		--jobs) JOBS=$2; shift ;;
		--skip-deps) SKIP_DEPS=1 ;;
		--skip-python) SKIP_PYTHON=1 ;;
		--gpu)
			GPU=1
			if [ $# -gt 1 ] && [[ $2 == gfx* ]]; then HIP_ARCH=$2; shift; fi ;;
		--cuda)
			GPU=1
			CUDA_ARCH=120
			if [ $# -gt 1 ] && [[ $2 =~ ^[0-9]+[a-z]?$ ]]; then CUDA_ARCH=$2; shift; fi ;;
		--rocm) ROCM=$2; shift ;;
		--cmake-arg) EXTRA_CMAKE+=("$2"); shift ;;
		-h|--help) sed -n '2,24p' "$0"; exit 0 ;;
		*) echo "unknown option: $1" >&2; exit 2 ;;
	esac
	shift
done

die() { echo "build_prefix: $*" >&2; exit 1; }
log() { echo "==> $*"; }

PREFIX=$(realpath -m "$PREFIX")
VENV=$PREFIX/venv
DEPS_BUILD=$PREFIX/build

if [ -n "$CUDA_ARCH" ]; then
	NVCC=$(command -v nvcc || true)
	[ -n "$NVCC" ] || NVCC=/usr/local/cuda/bin/nvcc
	[ -x "$NVCC" ] || die "no nvcc on PATH or in /usr/local/cuda/bin"
	EXTRA_CMAKE+=(-DENABLE_GPU=ON -DGPU_BACKEND=CUDA -DCMAKE_CUDA_COMPILER="$NVCC"
		-DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH")
elif [ $GPU -eq 1 ]; then
	ROCM=${ROCM:-$PREFIX/rocm}
	[ -x "$ROCM/lib/llvm/bin/clang++" ] || die "no ROCm clang in $ROCM; run tests/gpu/env/fetch_rocm.sh"
	EXTRA_CMAKE+=(-DENABLE_GPU=ON -DGPU_BACKEND=HIP -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++"
		-DCMAKE_HIP_ARCHITECTURES="$HIP_ARCH")
fi

# Never build into, or pip-install into, the protected CPU install.
PROT=$(realpath -m "$PROTECTED_PREFIX")
case "$PREFIX/" in
	"$PROT/"*) die "refusing to use $PREFIX: inside protected $PROT" ;;
esac
[ -d "$DEPS_SRC/fparser" ] && [ -d "$DEPS_SRC/CSXCAD" ] || die "no fparser/CSXCAD under $DEPS_SRC"

# Fingerprint the protected install (libraries, binaries, venv extensions).
protected_sums() {
	[ -d "$PROTECTED_PREFIX" ] || return 0
	find "$PROTECTED_PREFIX/lib" "$PROTECTED_PREFIX/bin" \
		"$PROTECTED_PREFIX"/venv/lib/python3*/site-packages/{openEMS,CSXCAD} \
		-type f \( -name '*.so*' -o -perm -u+x \) 2>/dev/null | LC_ALL=C sort | xargs -r sha256sum
}
SUMS_BEFORE=$(protected_sums)

# An inherited venv or library path would mix the two installs.
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH LD_LIBRARY_PATH

cmake_build() {   # srcdir builddir cmake-args...
	local src=$1 bld=$2; shift 2
	mkdir -p "$bld"
	cmake -S "$src" -B "$bld" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" "$@"
	cmake --build "$bld" -j "$JOBS"
	cmake --install "$bld"
}

if [ $SKIP_DEPS -eq 0 ]; then
	log "fparser"
	cmake_build "$DEPS_SRC/fparser" "$DEPS_BUILD/fparser"
	log "CSXCAD"
	cmake_build "$DEPS_SRC/CSXCAD" "$DEPS_BUILD/CSXCAD" -DFPARSER_ROOT_DIR="$PREFIX"
fi

log "openEMS ($REPO) ${EXTRA_CMAKE[*]:-}"
cmake_build "$REPO" "$BUILD_DIR" -DFPARSER_ROOT_DIR="$PREFIX" -DCSXCAD_ROOT_DIR="$PREFIX" \
	-DCMAKE_EXPORT_COMPILE_COMMANDS=ON ${EXTRA_CMAKE[@]+"${EXTRA_CMAKE[@]}"}

if [ $SKIP_PYTHON -eq 0 ]; then
	if [ ! -x "$VENV/bin/python" ]; then
		log "venv $VENV"
		python3 -m venv "$VENV"
		"$VENV/bin/python" -m pip install --upgrade pip
	fi
	export CSXCAD_INSTALL_PATH=$PREFIX OPENEMS_INSTALL_PATH=$PREFIX
	export CSXCAD_PYSRC_PATH=$DEPS_SRC/CSXCAD/python
	if [ $SKIP_DEPS -eq 0 ]; then
		log "CSXCAD python"
		(cd "$DEPS_SRC/CSXCAD/python" && "$VENV/bin/python" -m pip install .)
	fi
	log "openEMS python"
	(cd "$REPO/python" && "$VENV/bin/python" -m pip install .)
	"$VENV/bin/python" -m pip install matplotlib scipy

	# The extensions must resolve every openEMS library from $PREFIX.
	(cd / && "$VENV/bin/python" - "$PREFIX" <<-'EOF'
	import sys, CSXCAD, openEMS, openEMS.openEMS
	prefix = sys.argv[1] + "/"
	libs = set()
	for line in open("/proc/self/maps"):
	    p = line.split()[-1]
	    if any(n in p for n in ("libopenEMS", "libCSXCAD", "libfparser", "libnf2ff")):
	        libs.add(p)
	bad = [p for p in libs if not p.startswith(prefix)]
	print("loaded:", *sorted(libs), sep="\n  ")
	if bad or len(libs) < 4:
	    sys.exit("libraries not from %s: %s" % (prefix, bad or "missing"))
	print("CSXCAD", CSXCAD.__version__, "openEMS", openEMS.__version__)
	EOF
	)
fi

# The ctest entries that need libopenEMS and a python with the openEMS package
# (test_flatten, test_energy_model) default to the venv only if it existed
# when the build was first configured; on a first build it did not.
if [ $GPU -eq 1 ] && [ -x "$VENV/bin/python" ] \
	&& grep -q '^GPU_TEST_PYTHON:FILEPATH=$' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null; then
	log "registering the libopenEMS GPU tests (GPU_TEST_PYTHON=$VENV/bin/python)"
	cmake -DGPU_TEST_PYTHON="$VENV/bin/python" "$BUILD_DIR" > /dev/null
fi

[ "$SUMS_BEFORE" = "$(protected_sums)" ] || die "files under $PROTECTED_PREFIX changed!"
log "done: $PREFIX (venv $VENV); $PROTECTED_PREFIX unchanged"
