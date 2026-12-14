#!/usr/bin/env bash
# The NVIDIA run-book's build, rehearsed without an NVIDIA card: in a Fedora
# container with only the run-book's dnf packages plus the CUDA toolkit
# (copied from an nvidia/cuda image, nvcc not on PATH), build fparser, CSXCAD
# and this tree with build_prefix.sh --cuda, then check what runs without a
# GPU:
#   - no compiler warnings in the build;
#   - libopenEMS does not link the CUDA runtime dynamically;
#   - ctest registers all 14 GPU tests;
#   - the CPU engines of that library: basic and sse bitwise identical to
#     multithreaded (compare.py, two models);
#   - --engine=gpu without a GPU: refused at setup with exit code 4.
#
# Usage: tests/gpu/env/fedora_cuda_build_check.sh [--fedora fedora:44]
#          [--cuda-image nvidia/cuda:13.4.2-devel-ubuntu24.04] [--cuda-version 13.4]
#          [--deps-src DIR] [--jobs N] [--out DIR]
#   --deps-src   openEMS-Project checkout with fparser/ and CSXCAD/
#                (default ~/tools/openEMS-Project)
#   --out        work directory, kept (default: a new one, deleted on success)
# Needs docker and network access (dnf, PyPI). The working tree is used as
# it is, uncommitted changes included.

set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
FEDORA=fedora:44
CUDA_IMAGE=nvidia/cuda:13.4.2-devel-ubuntu24.04
CUDA_VERSION=13.4
DEPS_SRC=$HOME/tools/openEMS-Project
JOBS=8
OUT=
# Keep in sync with step 0 of tests/gpu/nvidia_runbook.md.
PACKAGES="gcc-c++ make cmake git boost-devel tinyxml-devel vtk-devel hdf5-devel CGAL-devel python3-devel"

while [ $# -gt 0 ]; do
	case $1 in
		--fedora) FEDORA=$2; shift ;;
		--cuda-image) CUDA_IMAGE=$2; shift ;;
		--cuda-version) CUDA_VERSION=$2; shift ;;
		--deps-src) DEPS_SRC=$2; shift ;;
		--jobs) JOBS=$2; shift ;;
		--out) OUT=$2; shift ;;
		-h|--help) sed -n '2,21p' "$0"; exit 0 ;;
		*) echo "unknown option: $1" >&2; exit 2 ;;
	esac
	shift
done
[ -d "$DEPS_SRC/fparser" ] && [ -d "$DEPS_SRC/CSXCAD" ] || { echo "no fparser/CSXCAD under $DEPS_SRC" >&2; exit 2; }

KEEP=1
if [ -z "$OUT" ]; then
	OUT=$(mktemp -d "${TMPDIR:-/tmp}/fedora_cuda.XXXXXX")
	KEEP=0
fi
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
TAG=openems-gpu-check:$(echo "${FEDORA}-cuda${CUDA_VERSION}" | tr ':/' '--')

echo "== image $TAG ($FEDORA + /usr/local/cuda-$CUDA_VERSION from $CUDA_IMAGE)"
mkdir -p "$OUT/image"
cat > "$OUT/image/Dockerfile" <<EOF
FROM $CUDA_IMAGE AS cuda
FROM $FEDORA
RUN dnf install -y $PACKAGES && dnf clean all
COPY --from=cuda /usr/local/cuda-$CUDA_VERSION /usr/local/cuda-$CUDA_VERSION
RUN ln -s /usr/local/cuda-$CUDA_VERSION /usr/local/cuda
EOF
docker build -q -t "$TAG" "$OUT/image" > "$OUT/image.log" 2>&1 || { tail -20 "$OUT/image.log"; exit 1; }

echo "== sources: working tree of $(git -C "$REPO" describe --tags --always --dirty), fparser and CSXCAD from $DEPS_SRC"
rm -rf "$OUT/src" && mkdir -p "$OUT/src/openEMS-GPU" "$OUT/src/deps/fparser" "$OUT/src/deps/CSXCAD"
# Tracked and untracked files that git does not ignore: no build output.
(cd "$REPO" && git ls-files -z --cached --others --exclude-standard | tar --no-recursion --null -T - -cf -) \
	| tar -C "$OUT/src/openEMS-GPU" -xf -
for d in fparser CSXCAD; do
	git -C "$DEPS_SRC/$d" archive HEAD | tar -C "$OUT/src/deps/$d" -xf -
done

cat > "$OUT/src/run.sh" <<'EOF'
#!/bin/bash
set -euo pipefail
export HOME=/work
P=/work/opt/openEMS-gpu; B=$P/build/openEMS-cuda; R=/work/src/openEMS-GPU; PY=$P/venv/bin/python
g++ --version | head -1; cmake --version | head -1; /usr/local/cuda/bin/nvcc --version | tail -1
command -v nvcc >/dev/null && echo "note: nvcc is on PATH"
cd $R
CSXCAD_NOSCM=1 OPENEMS_NOSCM=1 tests/gpu/env/build_prefix.sh --cuda --deps-src /work/src/deps \
	--build-dir $B --jobs $JOBS > /work/build.log 2>&1 || { tail -40 /work/build.log; echo "build failed"; exit 1; }
fail=0
if grep -n -E "warning:|warning #" /work/build.log; then echo "FAIL: compiler warnings"; fail=1; else echo "ok: no compiler warnings"; fi
if ldd $P/lib/libopenEMS.so.0 | grep -q libcudart; then echo "FAIL: libcudart linked dynamically"; fail=1; else echo "ok: CUDA runtime linked statically"; fi
n=$(ctest --test-dir $B -N | sed -n 's/^Total Tests: //p')
if [ "$n" = 14 ]; then echo "ok: ctest registers 14 tests"; else echo "FAIL: ctest registers $n tests, expected 14"; fail=1; fi
banner=$($P/bin/openEMS 2>&1 || true)
grep "gpu -- CUDA" <<< "$banner" || { echo "FAIL: no CUDA gpu line in the banner"; fail=1; }
mkdir -p /work/t && cd /work/t
if $PY $R/tests/gpu/compare.py --ref multithreaded --cmp basic sse --model pec_cavity:dirac --model lumped_port_r:R50 > /work/cpu_engines.log 2>&1; then
	echo "ok: basic, sse == multithreaded (pec_cavity:dirac, lumped_port_r:R50)"
else
	echo "FAIL: CPU engines differ (/work/cpu_engines.log)"; fail=1
fi
set +e
$PY $R/tests/gpu/compare.py --cmp gpu --model pec_cavity:dirac --keep --work /work/nogpu > /work/nogpu.log 2>&1
set -e
if grep -q "exit code 4, no time loop" /work/nogpu.log && grep -q "Engine_GPU: Error: no GPU device found" /work/nogpu/pec_cavity/dirac/gpu.log; then
	echo "ok: --engine=gpu without a GPU: exit 4, $(grep -o 'no GPU device found.*' /work/nogpu/pec_cavity/dirac/gpu.log | cut -c1-90)"
else
	echo "FAIL: --engine=gpu without a GPU did not end with exit 4 (/work/nogpu.log)"; fail=1
fi
exit $fail
EOF
chmod +x "$OUT/src/run.sh"

echo "== build and checks (logs in $OUT)"
set +e
docker run --rm --user "$(id -u):$(id -g)" -e JOBS="$JOBS" -v "$OUT:/work" -w /work "$TAG" /work/src/run.sh
rc=$?
set -e
if [ $rc -eq 0 ]; then
	echo "Fedora CUDA build check passed ($FEDORA, CUDA $CUDA_VERSION)"
	[ $KEEP -eq 1 ] || rm -rf "$OUT"
else
	echo "Fedora CUDA build check FAILED (logs in $OUT)"
fi
exit $rc
