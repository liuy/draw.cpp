#!/usr/bin/env bash
# draw_core include-surface audit: the platform-agnostic pipeline layer must not see
# torch/ATen/CUDA/backend/compat headers. One documented whitelist (see CMakeLists.txt).
set -u
root="${1:?usage: check_draw_core_includes.sh <repo-root>}"
fail=0
for f in "$root"/src/draw_core/*.cpp "$root"/src/draw_core/*.h; do
  [ -e "$f" ] || continue
  while IFS= read -r inc; do
    case "$inc" in
      *c10/util/Exception.h*) continue ; ;;  # the OOM error contract (see CMakeLists)
    esac
    echo "ESCAPED $f: $inc"
    fail=1
  done < <(grep -E '^\s*#\s*include\s+[<"](torch|ATen|c10/|cuda|cudnn|cublas|backend|compat|lt\.h|elt\.h|norm\.h|conv\.h|create\.h|upsample\.h|pool\.h|rng\.h|kernels\.h|kitchen|sdpa|quant_bridge)' "$f")
done
if [ "$fail" -ne 0 ]; then
  echo "draw_core include audit FAILED"
  exit 1
fi
echo "draw_core include audit: clean"
