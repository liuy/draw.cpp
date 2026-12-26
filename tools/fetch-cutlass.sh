#!/usr/bin/env bash
# Fetch CUTLASS v3.7.0 (header-only, BSD-3-Clause / Apache-2.0) into
# third_party/cutlass/. Only include/ and LICENSE.txt are kept; the sources the
# int8 fused-epilogue GEMM needs are entirely header-based (see
# src/cutlass_gemm.cu and third_party/cutlass_extensions/).
set -euo pipefail
TAG="v3.7.0"
COMMIT="b78588d1630aa6643bf021613717bafb705df4ef"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="$root/third_party/cutlass"
if [[ -f "$dest/include/cutlass/cutlass.h" ]]; then
  echo "cutlass already unpacked at $dest"
  exit 0
fi
mkdir -p "$dest"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
echo "cloning cutlass $TAG"
git clone --depth 1 --branch "$TAG" https://github.com/NVIDIA/cutlass.git "$tmp/cutlass"
got="$(git -C "$tmp/cutlass" rev-parse HEAD)"
if [[ "$got" != "$COMMIT" ]]; then
  echo "tag $TAG moved to $got, expected $COMMIT" >&2
  exit 1
fi
cp -r "$tmp/cutlass/include" "$dest/include"
cp "$tmp/cutlass/LICENSE.txt" "$dest/LICENSE.txt"
echo "cutlass $TAG ready at $dest"
