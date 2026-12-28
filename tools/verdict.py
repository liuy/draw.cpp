#!/usr/bin/env python3
"""Per-suite verdict cache (Bazel-style "change what, run what").

A suite's verdict is keyed on everything that can change its outcome:
  md5(test binary content)   - the linker already computed the source closure for us:
                               a static archive contributes only the objects the test
                               references, so the binary content IS that closure
  [md5(draw)                 - test_serve execs the real binary instead of calling in]
  fixtures stat manifest     - (relpath, size, mtime_ns) over the fixture tree
  env fingerprint            - libtorch .so stats, both nvcc versions, GPU name+driver,
                               CMakeCache key lines; the mem lane adds the sanitizer,
                               the lint lane swaps in the clang-tidy version
Green runs only: the verdict file (.verdicts/<lane>/<suite>, gitignored) stores the key;
a mismatch (or a red run) means the suite runs again. Lanes namespace the same binary
run under different env (unit vs e2e vs memcheck).

Force a full rerun with DRAW_FORCE=1 (the same env-var posture as DRAW_E2E). Manual
single-suite runs: --only test_quant keeps the same key discipline.
"""

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VERDICTS = REPO / ".verdicts"
KITCHEN_NVCC = Path.home() / "apps" / "cuda-12.8" / "bin" / "nvcc"

# Files the suites WRITE back into the fixture tree (test_pipeline / test_ref_pipeline
# drop their baseline PNGs there for make align). They are outputs, not inputs: a fresh
# mtime on them must not invalidate every suite's key. A future suite writing a new
# file into the tree registers it here (until then the cache degrades to permanent
# misses - the safe direction).
FIXTURE_OUTPUTS = {"large/draw_baseline.png", "large/draw_baseline_ref.png"}

# Suites that exercise the product binary rather than their own: the key has to hash
# what actually runs, or a draw-side change would leave the verdict stale.
EXTRA_BINARIES = {"test_serve": ["draw"]}

CMAKE_CACHE_KEYS = [
    "CMAKE_BUILD_TYPE",
    "CMAKE_CXX_COMPILER",
    "CMAKE_CXX_FLAGS",
    "CMAKE_CUDA_COMPILER",
    "CMAKE_CUDA_FLAGS",
    "CMAKE_GENERATOR",
    "CMAKE_HOME_DIRECTORY",
]


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_blob(text):
    return hashlib.md5(text.encode()).hexdigest()


def fixtures_manifest(fixture_dir):
    """Stat-only manifest of the fixture tree: content-hashing 5.7 GB per suite would
    dominate the key computation, while (path, size, mtime) catches every dump the
    make fixtures target can produce. Memoized per directory - 24 suites walk the
    same tree, once."""
    root = Path(fixture_dir)
    if not root.is_dir():
        return "absent"
    cached = _MANIFEST_CACHE.get(fixture_dir)
    if cached is not None:
        return cached
    entries = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if rel in FIXTURE_OUTPUTS:
                continue
            st = p.stat()
            entries.append(f"{rel}:{st.st_size}:{st.st_mtime_ns}")
    manifest = md5_blob("\n".join(entries))
    _MANIFEST_CACHE[fixture_dir] = manifest
    return manifest


_MANIFEST_CACHE = {}


def run_cmd(cmd, timeout=15):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (out.stdout.strip() or out.stderr.strip() or "empty")
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"unavailable: {e}"


def libtorch_stats():
    lines = []
    for so in sorted(glob.glob(str(REPO / "third_party/libtorch/lib/*.so*"))):
        st = os.stat(so)
        lines.append(f"{os.path.basename(so)}:{st.st_size}:{st.st_mtime_ns}")
    return "\n".join(lines) or "absent"


def cmake_cache_lines(build_dir):
    cache = Path(build_dir) / "CMakeCache.txt"
    if not cache.is_file():
        return "absent"
    want = tuple(f"{k}:" for k in CMAKE_CACHE_KEYS)
    return "\n".join(l.rstrip("\n") for l in cache.open() if l.startswith(want))


def env_fingerprint(build_dir, extra=""):
    parts = [
        "torch:" + libtorch_stats(),
        "nvcc:" + run_cmd(["nvcc", "--version"]).splitlines()[-1],
        "kitchen-nvcc:" + (run_cmd([str(KITCHEN_NVCC), "--version"]).splitlines()[-1]
                           if KITCHEN_NVCC.exists() else "absent"),
        "gpu:" + run_cmd(["nvidia-smi", "--query-gpu=name,driver_version",
                          "--format=csv,noheader"]),
        "cmake:" + cmake_cache_lines(build_dir),
    ]
    if extra:
        parts.append(extra)
    return md5_blob("\n".join(parts))


def suite_key(lane, suite, binaries, fixture_dir, env_fp):
    lines = []
    for b in binaries:
        p = Path(b)
        lines.append(f"binary {os.path.basename(b)}:" +
                     (md5_file(p) if p.is_file() else "absent"))
    lines.append(f"fixtures:{fixtures_manifest(fixture_dir)}")
    lines.append(f"env:{env_fp}")
    return md5_blob("\n".join(lines) + f"\nlane-context:{lane}")


def verdict_path(lane, suite):
    return VERDICTS / lane / suite


def load_verdict(lane, suite):
    try:
        return verdict_path(lane, suite).read_text().strip()
    except OSError:
        return None


def store_verdict(lane, suite, key):
    verdict_path(lane, suite).parent.mkdir(parents=True, exist_ok=True)
    verdict_path(lane, suite).write_text(key + "\n")


def drop_verdict(lane, suite):
    try:
        verdict_path(lane, suite).unlink()
    except OSError:
        pass


def forced():
    return os.environ.get("DRAW_FORCE") == "1"


def list_suites(build_dir, label=None):
    cmd = ["ctest", "--test-dir", str(build_dir), "-N", "--show-only=json-v1"]
    if label:
        cmd += ["-L", label]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return [(t["name"], t["command"][0]) for t in json.loads(out.stdout)["tests"]]


def parse_junit(path):
    """name -> passed; a suite absent from the file did not run (ctest aborted)."""
    results = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        failed = any(child.tag in ("failure", "error") for child in case)
        results[case.get("name")] = not failed and case.get("skipped") is None
    return results


def cmd_run(args):
    lane = args.lane
    suites = list_suites(args.build, "e2e" if lane == "e2e" else None)
    if args.only:
        wanted = set(args.only.split(","))
        unknown = wanted - {name for name, _ in suites}
        if unknown:
            sys.exit(f"unknown suite(s) {sorted(unknown)}; lane has {[n for n, _ in suites]}")
        suites = [(n, b) for n, b in suites if n in wanted]
    fixture_dir = os.environ.get("DRAW_FIXTURE_DIR", "tests/fixtures")
    env_fp = env_fingerprint(args.build)

    hits, run_set = [], []
    for name, binary in suites:
        binaries = [binary] + [str(Path(args.build) / extra)
                               for extra in EXTRA_BINARIES.get(name, [])]
        key = suite_key(lane, name, binaries, fixture_dir, env_fp)
        if not forced() and load_verdict(lane, name) == key:
            hits.append(name)
            print(f"suite {name}: verdict cache hit")
        else:
            run_set.append((name, key))

    total = len(suites)
    if not run_set:
        print(f"verdict cache: {len(hits)}/{total} suites skipped (hits), 0 run")
        return 0

    pattern = "^(" + "|".join(n for n, _ in run_set) + ")$"
    junit = "/tmp/draw_verdicts_junit.xml"
    # A previous invocation's junit must never be mistaken for this one's (a ctest that
    # dies before writing results reads as "everything failed", not as stale passes).
    Path(junit).unlink(missing_ok=True)
    cmd = ["ctest", "--test-dir", str(args.build), "--output-on-failure",
           "--output-junit", junit, "-R", pattern]
    if args.jobs:
        cmd += ["--parallel", str(args.jobs)]
    if args.resource_spec:
        cmd += ["--resource-spec-file", args.resource_spec]
    t0 = time.monotonic()
    rc = subprocess.run(cmd).returncode
    elapsed = time.monotonic() - t0

    results = parse_junit(junit) if Path(junit).is_file() else {}
    passed = failed = 0
    for name, key in run_set:
        if results.get(name) is True:
            store_verdict(lane, name, key)
            passed += 1
        else:
            # Red invalidates: a stale matching verdict must not mask the failure on
            # the next run (the flaky case - binary unchanged, run failed).
            drop_verdict(lane, name)
            failed += 1
    print(f"verdict cache: {len(hits)}/{total} suites skipped (hits), "
          f"{len(run_set)} run ({passed} passed, {failed} failed/not-run) "
          f"in {elapsed:.1f}s")
    return rc


def cmd_mem(args):
    if not args.cmd:
        sys.exit("mem lane needs the sanitizer command after --")
    fixture_dir = os.environ.get("DRAW_FIXTURE_DIR", "tests/fixtures")
    # the command line IS gate state: the --test-case whitelist decides which cases
    # run, so it belongs in the key alongside the sanitizer version.
    env_fp = env_fingerprint(args.build,
                             extra="sanitizer:" + run_cmd(["compute-sanitizer", "--version"]) +
                                   "\ncmd:" + " ".join(args.cmd))
    binaries = [str(Path(args.build) / "test_quant")]
    key = suite_key("mem", "test_quant", binaries, fixture_dir, env_fp)
    if not forced() and load_verdict("mem", "test_quant") == key:
        print("suite test_quant: verdict cache hit")
        print("ERROR SUMMARY: 0 errors (mem verdict cache hit, key matches)")
        print("verdict cache: 1/1 suites skipped (hits), 0 run")
        return 0
    t0 = time.monotonic()
    proc = subprocess.run(args.cmd, capture_output=True, text=True)
    elapsed = time.monotonic() - t0
    # Echo the child's output (the Makefile's redirect lands it in
    # /tmp/draw_memcheck.log) and gate on the CAPTURED text: reading the log file back
    # could pick up a previous invocation's summary when the child wrote nothing.
    sys.stdout.write(proc.stdout)
    sys.stdout.flush()
    if proc.stderr:
        sys.stderr.write(proc.stderr)
        sys.stderr.flush()
    summary_ok = "ERROR SUMMARY: 0 errors" in proc.stdout
    # The documented gate (AGENTS.md) is exit 0 AND a clean ERROR SUMMARY: the
    # sanitizer propagates the app's exit code, so the count is checked here.
    if proc.returncode == 0 and summary_ok:
        store_verdict("mem", "test_quant", key)
        state = "passed"
    else:
        drop_verdict("mem", "test_quant")
        state = "failed" if proc.returncode != 0 else "failed (nonzero ERROR SUMMARY)"
    print(f"verdict cache: 0/1 suites skipped, 1 run ({state}) in {elapsed:.1f}s")
    return 0 if state == "passed" else 1


def cmd_lint(args):
    # Key over the analysis INPUTS: the sources clang-tidy reads (src/*.cpp TUs and
    # their headers, plus tests/*.h per the lane contract), the .inc tables those
    # headers include, the vendored single-header libraries, the
    # compile_commands.json flags it type-checks under, the check config, and the
    # tool itself.
    src_units = sorted(glob.glob(str(REPO / "src/*.cpp")) + glob.glob(str(REPO / "src/*.h")) +
                       glob.glob(str(REPO / "src/*.inc")) + glob.glob(str(REPO / "tests/test_*.h")) +
                       glob.glob(str(REPO / "third_party/cpp-httplib/httplib.h")) +
                       glob.glob(str(REPO / "third_party/doctest/doctest.h")) +
                       glob.glob(str(REPO / "third_party/nlohmann/json.hpp")) +
                       glob.glob(str(REPO / "third_party/stb/*.h")))
    compile_db = Path(args.build) / "compile_commands.json"
    parts = [f"{Path(u).relative_to(REPO)}:{md5_file(u)}" for u in src_units]
    parts.append(f".clang-tidy:{md5_file(REPO / '.clang-tidy')}")
    parts.append(f"compile-commands:{md5_file(compile_db) if compile_db.is_file() else 'absent'}")
    parts.append("clang-tidy:" + run_cmd(["clang-tidy", "--version"]))
    key = md5_blob("\n".join(parts))

    if not forced() and load_verdict("lint", "lint") == key:
        print("suite lint: verdict cache hit")
        print("clang-tidy warnings: 0 (verdict cache hit, details: /tmp/draw_lint_uniq.log)")
        return 0

    t0 = time.monotonic()
    tus = [u for u in src_units if u.endswith(".cpp")]
    with open("/tmp/draw_lint.log", "w") as raw_log, \
            ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda src: subprocess.run(
            ["clang-tidy", "-p", str(args.build), "-quiet", src],
            stdout=raw_log, stderr=subprocess.DEVNULL), tus))
    lines = sorted(set(open("/tmp/draw_lint.log").read().splitlines()))
    Path("/tmp/draw_lint_uniq.log").write_text("\n".join(lines) + ("\n" if lines else ""))
    warnings = sum(1 for l in lines if "warning:" in l)
    if warnings == 0:
        store_verdict("lint", "lint", key)
    else:
        drop_verdict("lint", "lint")
    print(f"clang-tidy warnings: {warnings} (details: /tmp/draw_lint_uniq.log)")
    print(f"verdict cache: lint miss -> {len(tus)} translation units checked "
          f"in {time.monotonic() - t0:.1f}s, {warnings} warnings")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="lane_cmd", required=True)

    run = sub.add_parser("run", help="ctest lanes (unit / e2e)")
    run.add_argument("--lane", required=True, choices=["unit", "e2e"])
    run.add_argument("--build", default="build")
    run.add_argument("--jobs", type=int, default=0)
    run.add_argument("--resource-spec")
    run.add_argument("--only", help="comma-separated suites (manual single-suite runs)")
    run.set_defaults(func=cmd_run)

    mem = sub.add_parser("mem", help="the sanitizer lane (test_quant under memcheck)")
    mem.add_argument("--build", default="build")
    mem.set_defaults(func=cmd_mem)

    lint = sub.add_parser("lint", help="the clang-tidy lane")
    lint.add_argument("--build", default="build")
    lint.add_argument("--jobs", type=int, default=os.cpu_count())
    lint.set_defaults(func=cmd_lint)

    args, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    if args.lane_cmd == "mem":
        if not rest:
            sys.exit("mem lane needs the sanitizer command after --")
        args.cmd = rest
    elif rest:
        sys.exit(f"unrecognized arguments: {rest}")
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
