#!/usr/bin/env bash
# Check that ENABLE_GPU=OFF builds exactly what the tree built before the GPU
# work: configure a base revision and the current working tree (uncommitted
# changes included) in the same scratch paths and compare the compile
# commands, the per-target flags and the libopenEMS link line. With --build,
# also build both and compare libopenEMS.so byte for byte. That byte
# comparison holds only up to the GPU backend layer: since the engine was
# wired into openems.cpp and main.cpp, an OFF build rejects --engine=gpu, so
# its library differs from the base on purpose. The compile command and flag
# comparisons still apply.
#
# Both copies are exported without .git, so GIT_VERSION is the same default
# string in both and the comparison needs no normalisation.
#
# Usage: tests/gpu/env/check_build_parity.sh [--base REV] [--build] [--jobs N]
#   --base REV   default: the parent of the first commit that added
#                FDTD/gpu/CMakeLists.txt (HEAD while that is uncommitted)

set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
PREFIX=$HOME/opt/openEMS-gpu
BASE=
BUILD=0
JOBS=16
while [ $# -gt 0 ]; do
	case $1 in
		--base) BASE=$2; shift ;;
		--build) BUILD=1 ;;
		--jobs) JOBS=$2; shift ;;
		-h|--help) sed -n '2,19p' "$0"; exit 0 ;;
		*) echo "unknown option: $1" >&2; exit 2 ;;
	esac
	shift
done

cd "$REPO"
if [ -z "$BASE" ]; then
	first=$(git log --diff-filter=A --format=%H -- FDTD/gpu/CMakeLists.txt | tail -1)
	BASE=${first:+$first^}
	BASE=${BASE:-HEAD}
fi
BASE_SHA=$(git rev-parse --verify "$BASE^{commit}")

WORK=$(mktemp -d "${TMPDIR:-/tmp}/build_parity.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
SRC=$WORK/src
BLD=$WORK/build

export_base() {
	rm -rf "$SRC"; mkdir -p "$SRC"
	git archive "$BASE_SHA" | tar -x -C "$SRC"
}
export_current() {
	rm -rf "$SRC"; mkdir -p "$SRC"
	git ls-files -z --cached --others --exclude-standard | while IFS= read -r -d '' f; do
		[ -e "$f" ] && printf '%s\0' "$f"
	done | tar --null -T - -c | tar -x -C "$SRC"
}

# configure (and maybe build) $SRC in $BLD, then save what we compare in $1
snapshot() {
	local out=$WORK/$1; shift
	rm -rf "$BLD"
	cmake -S "$SRC" -B "$BLD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
		-DFPARSER_ROOT_DIR="$PREFIX" -DCSXCAD_ROOT_DIR="$PREFIX" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
		"$@" > "$WORK/cmake_$(basename "$out").log"
	mkdir -p "$out"
	cp "$BLD/compile_commands.json" "$out/"
	(cd "$BLD" && find . -name flags.make -o -name link.txt | LC_ALL=C sort | while read -r f; do
		echo "== $f"; grep -v '^#' "$f"; done) > "$out/flags_and_links.txt"
	if [ $BUILD -eq 1 ]; then
		cmake --build "$BLD" -j "$JOBS" > "$WORK/build_$(basename "$out").log"
		sha256sum "$BLD"/libopenEMS.so.* "$BLD"/nf2ff/libnf2ff.so.* | sed "s|$BLD/||" > "$out/libs.sha256"
	fi
}

echo "base:    $(git log -1 --format='%h %s' "$BASE_SHA")"
echo "current: working tree of $(git log -1 --format='%h' HEAD) ($(git status --porcelain | wc -l) changed paths)"
export_base
snapshot base
export_current
snapshot current -DENABLE_GPU=OFF

rc=0
for f in compile_commands.json flags_and_links.txt $( [ $BUILD -eq 1 ] && echo libs.sha256 ); do
	if diff -u "$WORK/base/$f" "$WORK/current/$f"; then
		echo "identical: $f"
	else
		echo "DIFFERENT: $f"; rc=1
	fi
done
[ $BUILD -eq 1 ] && cat "$WORK/current/libs.sha256"
exit $rc
