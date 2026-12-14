#!/bin/bash
# Host-side AddressSanitizer run of the GPU engine: builds openEMS with
# -fsanitize=address (host code only: libopenEMS, and the host side of the
# kernel library through -Xarch_host; device code is not instrumented) in its
# own build directory, never installed. Then runs test_excitation,
# test_energy, test_upml, test_lumpedrlc, test_mur, test_dispersive, test_fd and the openEMS CLI on small zoo
# models with
# --engine=gpu: a normal run, shared excitation edges, the OPENEMS_GPU_FAULT
# path, lossy_cavity with --exact-endcriteria (the device energy reduction
# every Nyquist interval) with and without OPENEMS_GPU_FAULT=energy, pml_box
# (the fused UPML) and pml_box with a priority that outranks the UPML (setup
# refused, exit 4), and the footprint host mirror: test_gather,
# late_start_dump:pec (late dumps miss the footprint: whole-field copies,
# the footprint grows), lumped_port_r:R50 at --verbose=2 (gathered probes,
# an RLC extension with no entries), pec_cavity with
# OPENEMS_GPU_MIRROR=full, and lumped_rlc:overlap_pml at --verbose=1 (RLC
# entries, two on each of three edges), and mur_exc_face at --verbose=1
# (two Mur faces, one held off by the excitation on it), drude_box:multi at
# --verbose=1 (the Lorentz/Drude voltage ADE, two orders, the pole term) and
# cond_sheet_msl:copper (the conducting sheet), and the frequency-domain
# dumps: test_fd, nf2ff_monopole_fd:f51 at --verbose=1 (ten NF2FF faces
# accumulated on the device), the same with OPENEMS_GPU_FAULT at timestep
# 200 (PostProcess reads the device accumulators back after an engine
# failure) and with OPENEMS_GPU_FAULT=fd-vram (every dump falls back to the
# host), fd_dumps:device (none/node/cell, a VTK dump) and fd_dumps:host
# (J, rot(H), D, B, sub-sampled: the host path). Any ASan report, or a leak
# outside lsan_gpu.supp, fails the run.
#
#   tests/gpu/env/asan_check.sh [--gpu-device N] [--skip-build] [--jobs N]
#
# ASan's dlopen interceptor hides libamdhip64's RUNPATH, so the ROCm lib
# directory goes on LD_LIBRARY_PATH (else HIP cannot load comgr and finds
# no device).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
P=${OPENEMS_GPU_PREFIX:-$HOME/opt/openEMS-gpu}
B=$P/build/openEMS-hip-asan
DEV=auto
JOBS=16
BUILD=1
while [ $# -gt 0 ]; do
	case "$1" in
		--gpu-device) DEV=$2; shift 2 ;;
		--skip-build) BUILD=0; shift ;;
		--jobs) JOBS=$2; shift 2 ;;
		*) echo "usage: $0 [--gpu-device N] [--skip-build] [--jobs N]" >&2; exit 2 ;;
	esac
done

if [ $BUILD = 1 ]; then
	cmake -S "$REPO" -B "$B" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_INSTALL_PREFIX="$P/asan-not-installed" \
		-DFPARSER_ROOT_DIR="$P" -DCSXCAD_ROOT_DIR="$P" -DENABLE_GPU=ON -DGPU_BACKEND=HIP \
		-DCMAKE_HIP_COMPILER="$P/rocm/lib/llvm/bin/clang++" -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
		-DCMAKE_CXX_FLAGS="-fsanitize=address -fno-omit-frame-pointer" \
		-DCMAKE_HIP_FLAGS="-Xarch_host -fsanitize=address -Xarch_host -fno-omit-frame-pointer" \
		-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address -DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=address \
		-DGPU_TEST_PYTHON= > "$B.configure.log"
	cmake --build "$B" -j"$JOBS" --target openEMS_bin test_excitation test_energy test_upml test_gather test_lumpedrlc test_mur test_dispersive \
		test_fd
fi

W=$(mktemp -d /tmp/gpu_asan_XXXXXX)
(cd "$W" && "$P/venv/bin/python" -c "
import sys; sys.path.insert(0, '$REPO/tests/gpu'); import compare
compare.write_model_xml('pec_cavity', 'soft', '$W/pec_cavity.xml')
compare.write_model_xml('exc_duplicates', 'default', '$W/exc_duplicates.xml')
compare.write_model_xml('pml_box', 'default', '$W/pml_box.xml')
compare.write_model_xml('late_start_dump', 'pec', '$W/late_start_dump.xml')
compare.write_model_xml('lumped_port_r', 'R50', '$W/lumped_port_r.xml')
compare.write_model_xml('lumped_rlc', 'overlap_pml', '$W/lumped_rlc.xml')
compare.write_model_xml('mur_exc_face', 'default', '$W/mur_exc_face.xml')
compare.write_model_xml('drude_box', 'multi', '$W/drude_box.xml')
compare.write_model_xml('cond_sheet_msl', 'copper', '$W/cond_sheet_msl.xml')
compare.write_model_xml('nf2ff_monopole_fd', 'f51', '$W/nf2ff_monopole_fd.xml')
compare.write_model_xml('fd_dumps', 'device', '$W/fd_dumps_device.xml')
compare.write_model_xml('fd_dumps', 'host', '$W/fd_dumps_host.xml')
import xml.etree.ElementTree as ET
compare.write_model_xml('lossy_cavity', 'default', '$W/lossy_cavity.xml')
t = ET.parse('$W/lossy_cavity.xml'); fd = t.getroot().find('FDTD')
fd.set('endCriteria', '1e-4'); fd.set('NumberOfTimesteps', '100000')
t.write('$W/lossy_cavity.xml', encoding='UTF-8', xml_declaration=True)
" > /dev/null)

export LD_LIBRARY_PATH=$P/rocm/lib
export ASAN_OPTIONS=detect_leaks=1:abort_on_error=0:exitcode=99
export LSAN_OPTIONS=suppressions=$HERE/lsan_gpu.supp:print_suppressions=0

fail=0
ARGS=	# extra openEMS options of the next run()s
RC=0	# expected exit code of the next run()s
run() {	# name expect_ts [env...]
	local name=$1 ts=$2; shift 2
	local xml=$W/${name%%+*}.xml log=$W/$name.log
	(cd "$W" && env "$@" "$B/openEMS" "$xml" --engine=gpu --gpu-device="$DEV" $ARGS > "$log" 2>&1) && rc=0 || rc=$?
	local got
	got=$(grep -oE 'Time for [0-9]+ iterations' "$log" | grep -oE '[0-9]+' || true)
	if [ $rc -ne $RC ] || grep -q 'ERROR: AddressSanitizer\|ERROR: LeakSanitizer' "$log" || [ "$got" != "$ts" ]; then
		echo "FAIL $name: exit $rc (expected $RC), ${got:-no} timesteps (expected ${ts:-none}), log $log"
		grep -E 'ERROR|SUMMARY|Error' "$log" | head -5 | sed 's/^/    /'
		fail=1
	else
		echo "ok   $name: exit $rc, ${got:-no} timesteps, no ASan report, no leak outside the suppressions"
	fi
}
for t in test_excitation test_energy test_upml test_gather test_lumpedrlc test_mur test_dispersive test_fd; do
	if (cd "$W" && "$B/tests/gpu/unit/$t" --device "$DEV" > "$W/$t.log" 2>&1) \
		&& ! grep -q 'ERROR: AddressSanitizer\|ERROR: LeakSanitizer' "$W/$t.log"; then
		echo "ok   $t: passed, no ASan report"
	else
		echo "FAIL $t: log $W/$t.log"
		fail=1
	fi
done
run pec_cavity 2000
run exc_duplicates 1500
run pec_cavity+fault 100 OPENEMS_GPU_FAULT=1
ARGS=--exact-endcriteria	# lossy_cavity reaches -40 dB at timestep 1210
run lossy_cavity 1210
run lossy_cavity+energyfault 22 OPENEMS_GPU_FAULT=energy
ARGS=
run pml_box 2000
RC=4	# SetupFDTD refuses an extension that outranks the UPML
run pml_box+order '' OPENEMS_GPU_FAULT=priority:1000001
RC=0
run late_start_dump 2000
if [ "$(grep -c 'outside the footprint' "$W/late_start_dump.log")" != 1 ]; then
	echo "FAIL late_start_dump: expected exactly one footprint warning, log $W/late_start_dump.log"
	fail=1
fi
ARGS=--verbose=2
run lumped_port_r 8000
ARGS=
run pec_cavity+full 2000 OPENEMS_GPU_MIRROR=full
ARGS=--verbose=1
run lumped_rlc 8000
ARGS=
if ! grep -q 'lumped RLC: 6 entries on 3 edges' "$W/lumped_rlc.log"; then
	echo "FAIL lumped_rlc: no 'lumped RLC: 6 entries on 3 edges' line, log $W/lumped_rlc.log"
	fail=1
fi
ARGS=--verbose=1
run mur_exc_face 2000
ARGS=
if ! grep -q 'Mur-ABC #2-0 found.*switched on after excitation is done at' "$W/mur_exc_face.log" \
	|| [ "$(grep -c 'GPU engine: Mur ABC: ' "$W/mur_exc_face.log")" != 2 ]; then
	echo "FAIL mur_exc_face: no start-TS warning for face #2-0 or not two 'Mur ABC' lines, log $W/mur_exc_face.log"
	fail=1
fi
ARGS=--verbose=1
run drude_box 2500
ARGS=
if ! grep -q 'Drude/Lorentz Dispersive Material Extension: 2 orders with the voltage ADE, .*pole term in 1 order' \
	"$W/drude_box.log"; then
	echo "FAIL drude_box: no 'Drude/Lorentz Dispersive Material Extension: 2 orders ...' line, log $W/drude_box.log"
	fail=1
fi
run cond_sheet_msl 4000
ARGS=--verbose=1
run nf2ff_monopole_fd 3000
run nf2ff_monopole_fd+fault 200 OPENEMS_GPU_FAULT=1 OPENEMS_GPU_FAULT_STEP=200
run nf2ff_monopole_fd+vram 3000 OPENEMS_GPU_FAULT=fd-vram
run fd_dumps_device 1500
run fd_dumps_host 1500
ARGS=
for n in nf2ff_monopole_fd:10:0 nf2ff_monopole_fd+fault:10:0 nf2ff_monopole_fd+vram:0:10 fd_dumps_device:10:0 \
		fd_dumps_host:0:6; do
	IFS=: read -r name ndev nhost <<< "$n"
	d=$(grep -c "FD dump '.*': device accumulation" "$W/$name.log" || true)
	h=$(grep -c "FD dump '.*': host accumulation" "$W/$name.log" || true)
	if [ "$d" != "$ndev" ] || [ "$h" != "$nhost" ]; then
		echo "FAIL $name: $d FD dumps on the device, $h on the host (expected $ndev, $nhost), log $W/$name.log"
		fail=1
	fi
done
if [ $fail = 0 ]; then
	rm -rf "$W"
	echo PASS
else
	echo "FAIL (work directory $W)"
fi
exit $fail
