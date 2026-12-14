#!/usr/bin/env bash
# Unpack a pinned Kitware CMake release (self-contained, glibc only) into a
# private prefix, without apt or root.
#
# Why: the nvidia/cuda devel images have no cmake, and cuda_compile_check.sh
# runs them with --network none. It mounts this CMake read-only instead, so
# the standalone kernel project (cmake -S FDTD/gpu) can be built there.
#
# Usage: tests/gpu/env/fetch_cmake.sh [--prefix DIR] [--version 3.21.7]
#   installs DIR/tools/cmake-VERSION-linux-x86_64 (default prefix
#   ~/opt/openEMS-gpu) and prints its path. The tarball is checked against the
#   release's SHA-256 list. Run it once per version; it is a no-op afterwards.

set -euo pipefail

PREFIX=$HOME/opt/openEMS-gpu
VERSION=3.21.7

while [ $# -gt 0 ]; do
	case $1 in
		--prefix) PREFIX=$2; shift ;;
		--version) VERSION=$2; shift ;;
		-h|--help) sed -n '2,12p' "$0"; exit 0 ;;
		*) echo "unknown option: $1" >&2; exit 2 ;;
	esac
	shift
done

NAME=cmake-$VERSION-linux-x86_64
DEST=$PREFIX/tools/$NAME
if [ -x "$DEST/bin/cmake" ]; then
	echo "$DEST"
	exit 0
fi

CACHE=$PREFIX/tools/dl
mkdir -p "$CACHE"
URL=https://github.com/Kitware/CMake/releases/download/v$VERSION
curl -fsSL "$URL/$NAME.tar.gz" -o "$CACHE/$NAME.tar.gz"
curl -fsSL "$URL/cmake-$VERSION-SHA-256.txt" -o "$CACHE/cmake-$VERSION-SHA-256.txt"
(cd "$CACHE" && grep " $NAME.tar.gz\$" "cmake-$VERSION-SHA-256.txt" | sha256sum -c --quiet -) \
	|| { echo "SHA-256 mismatch for $NAME.tar.gz" >&2; exit 1; }
tar -C "$PREFIX/tools" -xzf "$CACHE/$NAME.tar.gz"
"$DEST/bin/cmake" --version | head -1 >&2
echo "$DEST"
