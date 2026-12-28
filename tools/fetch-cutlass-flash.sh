#!/usr/bin/env bash
# Fetch CUTLASS v4.6.1 (header-only, BSD-3-Clause / Apache-2.0) into
# third_party/cutlass-flash/. This is the exact cutlass pin of pytorch v2.14.0
# (third_party/cutlass @ e05f953a in the v2.14.0 tree), which is the header set
# the wheel's flash-attention kernels were compiled against - the flash vendor
# in third_party/flash-attn/ must see these and only these cutlass headers.
# Only include/ and LICENSE.txt are kept. This tree is separate from
# third_party/cutlass (v3.7.0, used by cutlass_gemm.cu); the two pins must not
# be mixed, see CMakeLists.txt FLASH_NVCC.
set -euo pipefail
TAG=""
COMMIT="e05f953a5b3d38adc240df2ff928e0421c2abba3"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="$root/third_party/cutlass-flash"
if [[ -f "$dest/include/cutlass/cutlass.h" ]]; then
  echo "cutlass-flash already unpacked at $dest"
  exit 0
fi
mkdir -p "$dest"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
echo "cloning cutlass @ $COMMIT (pytorch v2.14.0 pin)"
git clone --filter=blob:none --no-checkout https://github.com/NVIDIA/cutlass.git "$tmp/cutlass"
git -C "$tmp/cutlass" checkout "$COMMIT"
got="$(git -C "$tmp/cutlass" rev-parse HEAD)"
if [[ "$got" != "$COMMIT" ]]; then
  echo "checked out $got, expected $COMMIT" >&2
  exit 1
fi
cp -r "$tmp/cutlass/include" "$dest/include"
cp "$tmp/cutlass/LICENSE.txt" "$dest/LICENSE.txt"
echo "cutlass-flash ready at $dest"
