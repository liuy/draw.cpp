#!/usr/bin/env bash
# Fetch and unpack libtorch 2.14.0+cu126 into third_party/libtorch/.
#
# The two URLs below were verified against download.pytorch.org (HTTP 200 + content-length).
# Naming gotchas, both measured on this machine:
#   * Linux shared packages >=2.10 have NO "cxx11-abi-" prefix (the old name 404s).
#   * Windows is "libtorch-win-shared-with-deps-*"; "...%2Bcu126-win.zip" 404s.
set -euo pipefail

URL_LINUX="https://download.pytorch.org/libtorch/cu126/libtorch-shared-with-deps-2.14.0%2Bcu126.zip"
URL_WIN="https://download.pytorch.org/libtorch/cu126/libtorch-win-shared-with-deps-2.14.0%2Bcu126.zip"
SIZE_LINUX=2437789760
SIZE_WIN=5158591794

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="$root/third_party"
platform="linux"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --platform) platform="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$platform" in
  linux) url="$URL_LINUX"; want="$SIZE_LINUX"; probe="lib/libtorch.so" ;;
  win)   url="$URL_WIN";   want="$SIZE_WIN";   probe="lib/torch.dll" ;;
  *) echo "--platform must be linux or win" >&2; exit 2 ;;
esac

zip="$dest/libtorch-${platform}.zip"
mkdir -p "$dest"

if [[ -f "$dest/libtorch/$probe" ]]; then
  echo "libtorch already unpacked at $dest/libtorch"
  exit 0
fi

echo "downloading $url"
# -C - resumes a partial download; the zip is 2.4-4.8 GB so interruptions are routine.
curl -fL -C - --retry 5 --retry-delay 5 -o "$zip" "$url"

got=$(stat -c%s "$zip" 2>/dev/null || stat -f%z "$zip")
if [[ "$got" != "$want" ]]; then
  echo "size mismatch: got $got want $want (re-run to resume)" >&2
  exit 1
fi

echo "unpacking"
unzip -q -o "$zip" -d "$dest"

if [[ ! -f "$dest/libtorch/$probe" ]]; then
  echo "expected $dest/libtorch/$probe after unpack" >&2
  exit 1
fi
echo "ok: $dest/libtorch"
