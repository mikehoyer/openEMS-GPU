#!/usr/bin/env bash
# Unpack a pinned ROCm (HIP runtime, ROCr, comgr, ROCm clang and device libs)
# from AMD's apt repository into a private prefix, without apt or root.
#
# Why: Ubuntu 24.04's own ROCm 5.7 runtime cannot create a queue on recent
# kernels (dmesg: "amdgpu: Queue memory allocated to wrong device", HSA
# "Queue create failed at hsaKmtCreateQueue"), so nothing can run on the GPU
# with it. A current ROCm in its own directory leaves the system untouched.
#
# Usage: tests/gpu/env/fetch_rocm.sh [--prefix DIR] [--version 7.2.4]
#   installs DIR/rocm-VERSION (default ~/opt/openEMS-gpu/rocm-7.2.4) and the
#   symlink DIR/rocm. Packages are checked against the repo's SHA256 sums.
#
# Configure openEMS with
#   -DCMAKE_HIP_COMPILER=DIR/rocm/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=DIR/rocm

set -euo pipefail

PREFIX=$HOME/opt/openEMS-gpu
VERSION=7.2.4
DIST=noble
PACKAGES="rocm-core hsa-rocr hsa-rocr-dev comgr rocprofiler-register hip-runtime-amd hip-dev
	rocm-llvm rocm-device-libs rocminfo hipcc"

while [ $# -gt 0 ]; do
	case $1 in
		--prefix) PREFIX=$2; shift ;;
		--version) VERSION=$2; shift ;;
		-h|--help) sed -n '2,16p' "$0"; exit 0 ;;
		*) echo "unknown option: $1" >&2; exit 2 ;;
	esac
	shift
done

REPO=https://repo.radeon.com/rocm/apt/$VERSION
DEST=$PREFIX/rocm-$VERSION
CACHE=$PREFIX/build/rocm-debs-$VERSION
mkdir -p "$CACHE"

curl -fsS "$REPO/dists/$DIST/main/binary-amd64/Packages" -o "$CACHE/Packages"

# name -> "filename sha256" from the index
lookup() {
	awk -v want="$1" '
		/^Package: / { pkg = $2 }
		/^Filename: / { file = $2 }
		/^SHA256: / { sha = $2 }
		/^$/ { if (pkg == want) { print file, sha; exit } pkg = "" }
		END { if (pkg == want) print file, sha }' "$CACHE/Packages"
}

STAGE=$(mktemp -d "$PREFIX/build/rocm-stage.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT
for p in $PACKAGES; do
	read -r file sha < <(lookup "$p") || { echo "fetch_rocm: $p not in $REPO" >&2; exit 1; }
	deb=$CACHE/$(basename "$file")
	if ! echo "$sha  $deb" | sha256sum -c --status 2>/dev/null; then
		echo "==> $p ($(basename "$file"))"
		curl -fsS "$REPO/$file" -o "$deb"
		echo "$sha  $deb" | sha256sum -c --quiet
	fi
	dpkg-deb -x "$deb" "$STAGE"
done

# The packages install into /opt/rocm-$VERSION; move that tree into place.
src=$(echo "$STAGE"/opt/rocm-*)
[ -d "$src" ] || { echo "fetch_rocm: no opt/rocm-* in the packages" >&2; exit 1; }
rm -rf "$DEST"
mv "$src" "$DEST"
ln -sfn "rocm-$VERSION" "$PREFIX/rocm"

"$DEST/lib/llvm/bin/clang++" --version | head -1
echo "==> ROCm $VERSION in $DEST"
