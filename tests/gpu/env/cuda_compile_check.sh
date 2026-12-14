#!/usr/bin/env bash
# Compile-only check of the CUDA backend in an nvidia/cuda devel container.
# Nothing runs on a GPU; the container needs none and runs with --network none.
#
# Two passes:
#  direct  every FDTD/gpu/*.cu with nvcc for sm_ARCH, with the device flags
#          FDTD/gpu/CMakeLists.txt uses (-ftz=true and -ftz=false) and all
#          warnings as errors; the unit tests and bench_core compiled with the
#          container's g++ and linked against the static CUDA runtime.
#  cmake   the standalone kernel project, exactly as on an NVIDIA machine:
#            cmake -S FDTD/gpu -DGPU_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=ARCH
#          once as written (any warning in the configure or build output
#          fails) and once with -DGPU_WARNINGS_AS_ERRORS=ON
#          -DENABLE_FLUSH_TO_ZERO=OFF. Checks that every nvcc command line
#          carries --fmad=false -prec-div=true -prec-sqrt=true and the -ftz
#          setting, that openEMS_gpu_kernels and all unit-test binaries plus
#          bench_core are built, linked statically against cudart and carry
#          sm_ARCH code, and that ctest registers the 10 kernel tests.
#          The image has no cmake: a Kitware CMake from fetch_cmake.sh is
#          mounted read-only (default: the minimum version, 3.21.7).
#
# Usage: tests/gpu/env/cuda_compile_check.sh [--image IMAGE] [--arch 120]
#          [--cmake DIR] [--only direct|cmake] [--jobs N] [--out DIR]
#   default image nvidia/cuda:12.8.1-devel-ubuntu24.04 (CUDA >= 12.8 for sm_120)
#   --out keeps the logs and compile_commands.json of the cmake pass

set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04
ARCH=120
CMAKE_DIR=
ONLY=
JOBS=8
OUT=
while [ $# -gt 0 ]; do
	case $1 in
		--image) IMAGE=$2; shift ;;
		--arch) ARCH=$2; shift ;;
		--cmake) CMAKE_DIR=$2; shift ;;
		--only) ONLY=$2; shift ;;
		--jobs) JOBS=$2; shift ;;
		--out) OUT=$2; shift ;;
		-h|--help) sed -n '2,25p' "$0"; exit 0 ;;
		*) echo "unknown option: $1" >&2; exit 2 ;;
	esac
	shift
done
case $ONLY in ''|direct|cmake) ;; *) echo "--only: direct or cmake" >&2; exit 2 ;; esac

if [ "$ONLY" != direct ]; then
	[ -n "$CMAKE_DIR" ] || CMAKE_DIR=$("$REPO/tests/gpu/env/fetch_cmake.sh")
	[ -x "$CMAKE_DIR/bin/cmake" ] || { echo "no cmake in $CMAKE_DIR" >&2; exit 2; }
	CMAKE_DIR=$(cd "$CMAKE_DIR" && pwd)
fi
if [ -n "$OUT" ]; then
	mkdir -p "$OUT"
	OUT=$(cd "$OUT" && pwd)
else
	OUT=$(mktemp -d "${TMPDIR:-/tmp}/cuda_check.XXXXXX")
	trap 'rm -rf "$OUT"' EXIT
fi

MOUNTS=(-v "$REPO:/src:ro" -v "$OUT:/out")
[ -n "$CMAKE_DIR" ] && MOUNTS+=(-v "$CMAKE_DIR:/opt/cmake:ro")

docker run --rm --network none --user "$(id -u):$(id -g)" "${MOUNTS[@]}" -w /tmp \
	-e ARCH="$ARCH" -e ONLY="$ONLY" -e JOBS="$JOBS" --entrypoint /bin/bash "$IMAGE" -euo pipefail -c '
nvcc --version | tail -2
TESTS="test_backend test_core test_excitation test_energy test_upml test_gather test_lumpedrlc test_mur test_dispersive test_fd"

if [ "$ONLY" != cmake ]; then
	for ftz in true false; do
		echo "== direct: nvcc -arch=sm_$ARCH -ftz=$ftz"
		for cu in /src/FDTD/gpu/*.cu; do
			nvcc -arch=sm_$ARCH -std=c++17 -O3 --fmad=false -ftz=$ftz -prec-div=true -prec-sqrt=true \
				-Xcompiler -fPIC,-Wall -Werror all-warnings -I/src/FDTD/gpu \
				-c $cu -o $(basename $cu .cu).o
		done
	done
	for t in $TESTS bench_core; do
		src=/src/tests/gpu/unit/$t.cpp
		[ $t = bench_core ] && src=/src/tests/gpu/bench/$t.cpp
		g++ -std=c++11 -O2 -Wall -Werror -ffp-contract=off -I/src/FDTD/gpu -c $src -o $t.o
		nvcc -arch=sm_$ARCH $t.o gpu_backend.o kernels_*.o -cudart static -o $t
		ldd $t | grep -q libcudart && { echo "$t: cudart linked dynamically" >&2; exit 1; }
	done
	cuobjdump --list-elf test_core
	echo "direct pass OK"
fi

if [ "$ONLY" != direct ]; then
	CMAKE=/opt/cmake/bin/cmake
	CTEST=/opt/cmake/bin/ctest
	$CMAKE --version | head -1
	# name, expected -ftz value, extra configure arguments
	cmake_pass() {
		local name=$1 ftz=$2; shift 2
		local b=/tmp/build-$name log=/out/$name
		echo "== cmake: $name: cmake -S FDTD/gpu -DGPU_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=$ARCH $*"
		$CMAKE -S /src/FDTD/gpu -B $b -DGPU_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=$ARCH \
			-DCMAKE_EXPORT_COMPILE_COMMANDS=ON "$@" > $log.configure.log 2>&1 \
			|| { tail -30 $log.configure.log; echo "$name: configure failed" >&2; exit 1; }
		$CMAKE --build $b -j $JOBS -- VERBOSE=1 > $log.build.log 2>&1 \
			|| { grep -B2 -A8 -i error $log.build.log | head -60; echo "$name: build failed" >&2; exit 1; }
		cp $b/compile_commands.json $log.compile_commands.json
		# Warnings of CMake, nvcc, cicc/ptxas and g++. Plain "warnings" (as in
		# -Werror all-warnings on a command line) does not count.
		if grep -E -n "[Ww]arning ?[:#(]|CMake (Deprecation )?Warning|WARNING" $log.configure.log $log.build.log; then
			echo "$name: warnings in the configure or build output" >&2; exit 1
		fi
		local nvcc_lines
		nvcc_lines=$(grep -E "/nvcc .* -c " $log.build.log || true)
		local n_nvcc
		n_nvcc=$(printf "%s\n" "$nvcc_lines" | grep -c . || true)
		[ "$n_nvcc" -ge 6 ] || { echo "$name: expected >= 6 nvcc compile lines, found $n_nvcc" >&2; exit 1; }
		local flag
		for flag in --fmad=false -prec-div=true -prec-sqrt=true -ftz=$ftz; do
			local miss
			miss=$(printf "%s\n" "$nvcc_lines" | grep -v -c -- " $flag" || true)
			[ "$miss" = 0 ] || { echo "$name: $miss nvcc command lines without $flag" >&2; exit 1; }
		done
		printf "%s\n" "$nvcc_lines" | grep -q -- "arch=compute_$ARCH,code=\[compute_$ARCH,sm_$ARCH\]\|arch=compute_$ARCH,code=sm_$ARCH" \
			|| { echo "$name: nvcc lines do not target sm_$ARCH" >&2; exit 1; }
		echo "   $n_nvcc nvcc compile lines, all with --fmad=false -prec-div=true -prec-sqrt=true -ftz=$ftz"
		echo "   example: $(printf "%s\n" "$nvcc_lines" | grep kernels_core | head -1 | sed "s/^ *//")"
		test -f $b/libopenEMS_gpu_kernels.a || { echo "$name: no libopenEMS_gpu_kernels.a" >&2; exit 1; }
		local t
		for t in $TESTS bench_core; do
			local bin=$b/tests/gpu/unit/$t
			[ $t = bench_core ] && bin=$b/tests/gpu/bench/$t
			test -x $bin || { echo "$name: $t not built" >&2; exit 1; }
			ldd $bin | grep -q libcudart && { echo "$name: $t links cudart dynamically" >&2; exit 1; }
		done
		cuobjdump --list-elf $b/tests/gpu/unit/test_core | grep -q "sm_$ARCH" \
			|| { echo "$name: test_core has no sm_$ARCH code" >&2; exit 1; }
		local ntests
		ntests=$(cd $b && $CTEST -N | sed -n "s/^Total Tests: //p")
		[ "$ntests" = 10 ] || { echo "$name: ctest registers $ntests tests, expected 10" >&2; exit 1; }
		echo "   libopenEMS_gpu_kernels.a, 10 unit tests + bench_core built (static cudart, sm_$ARCH); ctest lists $ntests tests"
	}
	cmake_pass plain true
	cmake_pass werror false -DGPU_WARNINGS_AS_ERRORS=ON -DENABLE_FLUSH_TO_ZERO=OFF
	echo "cmake pass OK"
fi
echo "CUDA compile check passed (sm_$ARCH, $(nvcc --version | sed -n "s/.*release \([0-9.]*\).*/\1/p"))"
'
