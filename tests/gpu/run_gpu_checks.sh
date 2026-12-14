#!/usr/bin/env bash
# Run the GPU engine's checks on a machine with a built GPU prefix, one step
# after the other, and print a PASS/FAIL table at the end. Backend neutral:
# the same steps validate an AMD (HIP) and an NVIDIA (CUDA) build; it is the
# executable part of tests/gpu/nvidia_runbook.md.
#
# Usage: tests/gpu/run_gpu_checks.sh [options] [step...]
#   --prefix DIR      install prefix (default ~/opt/openEMS-gpu)
#   --build-dir DIR   the GPU build directory, for ctest and bench_core
#                     (default PREFIX/build/openEMS-cuda, else PREFIX/build/openEMS-hip)
#   --gpu-device D    GPU to use: index, pci:BB[:DD] or auto (default auto)
#   --out DIR         logs (default: a new directory under $TMPDIR or /tmp)
#   --threads N       threads of the multithreaded reference engine (default 8)
#   --min-gcells X    the perf step's throughput floor in Gcell/s (default 2.2,
#                     the plan's figure for an RTX 5060 Ti; 4.5 on an RX 7900 XTX)
#   --cpu-lib DIR     an ENABLE_GPU=OFF build directory, for test_engine_select's
#                     CPU-only checks (skipped without it)
#   --list            print the steps and exit
#   step...           run only these steps (default: all, in this order)
#
# Steps:
#   kernels      ctest in the build directory: kernel unit tests vs the scalar
#                reference, bitwise; the coefficient upload through libopenEMS
#   zoo          compare.py --cmp gpu --all --mirror footprint full: every zoo
#                case bitwise identical to the multithreaded engine, both
#                host mirror modes (the G16 acceptance criterion)
#   coeff        the same with OPENEMS_GPU_COEFF=arrays and =compressed
#   fd           compare.py, FD dump models, device and host FD paths
#   engine       test_engine_select.py: selection, refusal, failure paths
#   endcrit      test_endcriteria.py: device energy and end criteria
#   mirror       test_mirror.py: footprint host mirror
#   testfd       test_fd.py: frequency-domain dumps
#   pysuite      run_python_suite_gpu.sh: python/Tests under OPENEMS_ENGINE=gpu
#   perf         test_user_scale.py --only perf: user_pcb_12M (12 M cells),
#                20000 steps, Gcell/s >= --min-gcells, device memory limit
#   bench        bench_core: launch-shape sweep, stream roofline and the
#                compressed-table size study for a LAUNCH_TABLE entry
#                (informational: it fails only if bench_core fails)
# Exit 0 when every step passed, 1 otherwise.

set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PREFIX=$HOME/opt/openEMS-gpu
BUILD=
DEV=auto
OUT=
THREADS=8
MIN_GCELLS=2.2
CPU_LIB=
ALL_STEPS="kernels zoo coeff fd engine endcrit mirror testfd pysuite perf bench"
STEPS=()

while [ $# -gt 0 ]; do
	case $1 in
		--prefix) PREFIX=$2; shift ;;
		--build-dir) BUILD=$2; shift ;;
		--gpu-device) DEV=$2; shift ;;
		--out) OUT=$2; shift ;;
		--threads) THREADS=$2; shift ;;
		--min-gcells) MIN_GCELLS=$2; shift ;;
		--cpu-lib) CPU_LIB=$2; shift ;;
		--list) echo "$ALL_STEPS"; exit 0 ;;
		-h|--help) sed -n '2,38p' "$0"; exit 0 ;;
		-*) echo "unknown option: $1" >&2; exit 2 ;;
		*)
			[[ " $ALL_STEPS " == *" $1 "* ]] || { echo "unknown step: $1 (steps: $ALL_STEPS)" >&2; exit 2; }
			STEPS+=("$1") ;;
	esac
	shift
done
[ ${#STEPS[@]} -gt 0 ] || read -r -a STEPS <<< "$ALL_STEPS"

PY=$PREFIX/venv/bin/python
[ -x "$PY" ] || { echo "no venv python in $PREFIX/venv (run tests/gpu/env/build_prefix.sh)" >&2; exit 2; }
if [ -z "$BUILD" ]; then
	for b in "$PREFIX/build/openEMS-cuda" "$PREFIX/build/openEMS-hip"; do
		[ -f "$b/CMakeCache.txt" ] && { BUILD=$b; break; }
	done
fi
if [ -z "$OUT" ]; then
	OUT=$(mktemp -d "${TMPDIR:-/tmp}/gpu_checks.XXXXXX")
fi
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
T=$REPO/tests/gpu
# The harness must not run from inside python/ (it would import the source tree).
cd "$OUT"

echo "openEMS GPU checks: $(git -C "$REPO" describe --tags --always --dirty 2>/dev/null || echo "$REPO")"
echo "  prefix $PREFIX, build ${BUILD:-none}, device $DEV, logs $OUT"
"$PREFIX/bin/openEMS" --help >/dev/null 2>&1 || true
if command -v nvidia-smi >/dev/null 2>&1; then
	nvidia-smi --query-gpu=index,name,pci.bus_id,memory.used,memory.total,driver_version --format=csv,noheader \
		| sed 's/^/  nvidia-smi: /'
fi

declare -A RESULT
run_step() {   # name command...
	local name=$1; shift
	local log=$OUT/$name.log t0=$SECONDS
	printf '== %-8s %s\n' "$name" "$*" | tee "$log.cmd"
	"$@" > "$log" 2>&1
	local rc=$?
	local dt=$((SECONDS - t0))
	if [ $rc -eq 0 ]; then RESULT[$name]="PASS (${dt} s)"; else RESULT[$name]="FAIL rc=$rc (${dt} s, $log)"; fi
	echo "   ${RESULT[$name]}"
	tail -4 "$log" | sed 's/^/   | /'
	return 0
}
need_build() {
	[ -n "$BUILD" ] && [ -f "$BUILD/CMakeCache.txt" ] && return 0
	RESULT[$1]="FAIL (no GPU build directory, use --build-dir)"
	echo "== $1: ${RESULT[$1]}"
	return 1
}

step_kernels() { need_build kernels && run_step kernels env OPENEMS_GPU_TEST_DEVICE="$DEV" ctest --test-dir "$BUILD" --output-on-failure; }
step_zoo() { run_step zoo "$PY" "$T/compare.py" --cmp gpu --gpu-device "$DEV" --threads "$THREADS" --all --mirror footprint full; }
step_coeff() {
	run_step coeff_arrays "$PY" "$T/compare.py" --cmp gpu --gpu-device "$DEV" --threads "$THREADS" --all --cmp-env OPENEMS_GPU_COEFF=arrays
	run_step coeff_compressed "$PY" "$T/compare.py" --cmp gpu --gpu-device "$DEV" --threads "$THREADS" --all --cmp-env OPENEMS_GPU_COEFF=compressed
}
step_fd() { run_step fd "$PY" "$T/compare.py" --cmp gpu --gpu-device "$DEV" --threads "$THREADS" --model nf2ff_monopole_fd --model fd_dumps --fd device host; }
step_engine() {
	local extra=()
	[ -n "$CPU_LIB" ] && extra=(--cpu-lib "$CPU_LIB")
	run_step engine "$PY" "$T/test_engine_select.py" --gpu-device "$DEV" ${extra[@]+"${extra[@]}"}
}
step_endcrit() { run_step endcrit "$PY" "$T/test_endcriteria.py" --gpu-device "$DEV" --threads "$THREADS"; }
step_mirror() { run_step mirror "$PY" "$T/test_mirror.py" --gpu-device "$DEV" --threads "$THREADS"; }
step_testfd() { run_step testfd "$PY" "$T/test_fd.py" --gpu-device "$DEV" --threads "$THREADS"; }
step_pysuite() { run_step pysuite "$T/run_python_suite_gpu.sh" --python "$PY" --gpu-device "$DEV" --out "$OUT/pysuite"; }
step_perf() { run_step perf "$PY" "$T/test_user_scale.py" --only perf --gpu-device "$DEV" --min-gcells "$MIN_GCELLS" --work "$OUT/perf" --keep; }
bench_all() {
	local bc=$BUILD/tests/gpu/bench/bench_core g=251x251x191 rows order
	echo "### launch shapes and stream roofline, PML_8, a 4571-row table"
	"$bc" --device "$DEV" --grid $g --pml 8 --table 4571 --sweep --stream || return 1
	echo "### fused E+H step, no PML and PML_8, a 4571-row table"
	"$bc" --device "$DEV" --grid $g --table 4571 --fused || return 1
	"$bc" --device "$DEV" --grid $g --pml 8 --table 4571 --fused || return 1
	echo "### coefficient arrays"
	"$bc" --device "$DEV" --grid $g || return 1
	for order in linear random; do
		for rows in 65536 262144 524288 1048576 1572864 2097152 4194304; do
			echo "### table $rows rows, $order order"
			"$bc" --device "$DEV" --grid $g --table $rows --order $order || return 1
		done
	done
}
step_bench() { need_build bench && run_step bench bench_all; }

for s in "${STEPS[@]}"; do
	"step_$s"
done

echo
echo "Summary ($OUT)"
fail=0
for s in "${STEPS[@]}"; do
	names=$s
	[ "$s" = coeff ] && names="coeff_arrays coeff_compressed"
	for n in $names; do
		printf '  %-17s %s\n' "$n" "${RESULT[$n]:-not run}"
		[[ "${RESULT[$n]:-}" == PASS* ]] || fail=1
	done
done
exit $fail
