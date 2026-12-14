#!/usr/bin/env bash
# Run the Python full-simulation suite (python/Tests/run_testsuite.py) on the
# GPU engine through OPENEMS_ENGINE=gpu, with the scripts unmodified.
#
#   - Every script not in tests/gpu/expected_fail.txt must PASS, and every
#     engine banner in its output must be the GPU's ('Create FDTD engine (GPU'),
#     at least one per script.
#   - 'refused' scripts must exit with code 4 within 30 s, printing
#     'not supported by the GPU engine' and the extension named in the list.
#   - 'broken' scripts must fail the same way on the GPU and the multithreaded
#     engine, before any engine is created.
#
# Usage: tests/gpu/run_python_suite_gpu.sh [options] [name...]
#   --python PY       python of the install under test
#                     (default ~/opt/openEMS-gpu/venv/bin/python)
#   --gpu-device N    exported as OPENEMS_GPU_DEVICE (default: the library's auto)
#   --out DIR         logs (default: a new directory under $TMPDIR or /tmp)
#   --timeout S       per-script timeout of run_testsuite.py (default 1800)
#   --only-expected   skip the suite, check only the expected failures
#   --skip-expected   skip the expected failures
#   name...           limit both parts to scripts whose name contains one of these
# Exit 0 when everything holds, 1 otherwise.

set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PY=$HOME/opt/openEMS-gpu/venv/bin/python
DEVICE=
OUT=
TIMEOUT=1800
SUITE=1
EXPECTED=1
NAMES=()

while [ $# -gt 0 ]; do
	case $1 in
		--python) PY=$2; shift ;;
		--gpu-device) DEVICE=$2; shift ;;
		--out) OUT=$2; shift ;;
		--timeout) TIMEOUT=$2; shift ;;
		--only-expected) SUITE=0 ;;
		--skip-expected) EXPECTED=0 ;;
		-h|--help) sed -n '2,23p' "$0"; exit 0 ;;
		-*) echo "unknown option: $1" >&2; exit 2 ;;
		*) NAMES+=("$1") ;;
	esac
	shift
done

[ -n "$OUT" ] || OUT=$(mktemp -d "${TMPDIR:-/tmp}/gpu_pysuite_XXXXXX")
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
[ -n "$DEVICE" ] && export OPENEMS_GPU_DEVICE=$DEVICE
unset OPENEMS_ENGINE

# Python does the work; bash only parses the options. The cwd is the log
# directory, never python/ (from there 'import openEMS' finds the source tree).
cd "$OUT"
exec "$PY" -c '
import os, re, subprocess, sys, time

repo, out, timeout, suite, expected = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4] == "1", sys.argv[5] == "1"
names = sys.argv[6:]
tests_dir = os.path.join(repo, "python", "Tests")
runner = os.path.join(tests_dir, "run_testsuite.py")
GPU_BANNER = "Create FDTD engine (GPU"
REFUSED_TEXT = "not supported by the GPU engine"
REFUSE_S = 30.0

def wanted(name):
    return not names or any(n in name for n in names)

# --- the expected-fail list
expect = {}
for line in open(os.path.join(repo, "tests", "gpu", "expected_fail.txt")):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    script, kind, text, why = [f.strip() for f in line.split("|")]
    if kind not in ("refused", "broken"):
        sys.exit("expected_fail.txt: unknown kind %r for %s" % (kind, script))
    expect[script] = (kind, text, why)

scripts = sorted(e[:-3] for e in os.listdir(tests_dir)
                 if e.endswith(".py") and not e.startswith(("test_", "_")) and e != "run_testsuite.py")
problems = []
for s in expect:
    if s not in scripts:
        problems.append("expected_fail.txt names %s, which is not a script in python/Tests" % s)

env = dict(os.environ, OPENEMS_ENGINE="gpu", PYTHONUNBUFFERED="1")
print("*** OPENEMS_ENGINE=gpu, OPENEMS_GPU_DEVICE=%s, python %s, logs in %s"
      % (env.get("OPENEMS_GPU_DEVICE", "(auto)"), sys.executable, out), flush=True)

# --- 1: the suite, minus the expected failures
if suite:
    run = [s for s in scripts if s not in expect and wanted(s)]
    patterns = ["simulations/" + s for s in run]
    # run_testsuite.py matches by substring: make sure the patterns select
    # exactly these scripts (Coax also matches Coaxial_Resonator, both run)
    listed = subprocess.run([sys.executable, runner, "--list"] + patterns, env=env,
                            stdout=subprocess.PIPE, universal_newlines=True).stdout
    got = sorted(l.strip()[len("simulations/"):] for l in listed.splitlines()
                 if l.strip().startswith("simulations/"))
    if got != run:
        sys.exit("run_testsuite.py would run %s, not %s" % (got, run))
    log = os.path.join(out, "suite.log")
    print("*** run_testsuite.py -v: %d scripts, log %s" % (len(run), log), flush=True)
    t0 = time.time()
    with open(log, "w") as fh:
        p = subprocess.Popen([sys.executable, runner, "-v", "--timeout=%g" % timeout] + patterns,
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             universal_newlines=True, errors="replace")
        for line in p.stdout:
            fh.write(line)
            if re.match(r"\[\s*\d+/", line) or "==>" in line or "passed," in line:
                sys.stdout.write(line)
                sys.stdout.flush()
        rc = p.wait()
    text = open(log, errors="replace").read()
    sections = re.split(r"^\[\s*\d+/\s*\d+\] (\S+)\s*$", text, flags=re.M)
    seen = {}
    for i in range(1, len(sections) - 1, 2):
        seen[sections[i]] = sections[i + 1]
    for s in run:
        sec = seen.get("simulations/" + s)
        if sec is None:
            problems.append("%s: not in the suite log" % s)
            continue
        m = re.search(r"==> simulations/%s: (\S+) \(([\d.]+) s\)" % re.escape(s), sec)
        status = m.group(1) if m else "?"
        banners = [l for l in sec.splitlines() if l.startswith("Create FDTD engine")]
        gpu = [b for b in banners if b.startswith(GPU_BANNER)]
        other = [b for b in banners if not b.startswith(GPU_BANNER)]
        ok = status == "PASS" and gpu and not other
        print("  %-34s %-6s %s s, %d GPU engine banner(s)%s" % (s, status, m.group(2) if m else "?", len(gpu),
              ", %d other: %s" % (len(other), other[0]) if other else ""))
        if status != "PASS":
            problems.append("%s: %s under OPENEMS_ENGINE=gpu" % (s, status))
        if not gpu:
            problems.append("%s: no GPU engine banner" % s)
        if other:
            problems.append("%s: %d engine banner(s) that are not the GPU (%s)" % (s, len(other), other[0]))
    if rc != 0 and not problems:
        problems.append("run_testsuite.py exited %d" % rc)
    print("*** suite: %.0f s" % (time.time() - t0), flush=True)

def run_script(name, engine):
    work = os.path.join(out, "%s.%s" % (name, engine))
    os.makedirs(work, exist_ok=True)
    e = dict(env, OPENEMS_ENGINE=engine, TMPDIR=work, TMP=work, TEMP=work, MPLBACKEND="Agg")
    for var in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM"):
        e.pop(var, None)
    t0 = time.time()
    p = subprocess.Popen([sys.executable, os.path.join(tests_dir, name + ".py")], cwd=work, env=e,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, errors="replace")
    try:
        text, rc = p.communicate(timeout=120)[0], p.returncode
    except subprocess.TimeoutExpired:
        p.kill()
        text, rc = p.communicate()[0] + "\n*** killed after 120 s\n", None
    secs = time.time() - t0
    with open(work + ".log", "w") as fh:
        fh.write(text)
    return rc, secs, text

# --- 2: the expected failures, each started on its own
if expected:
    print("*** expected failures", flush=True)
    for s, (kind, match, why) in sorted(expect.items()):
        if not wanted(s):
            continue
        rc, secs, text = run_script(s, "gpu")
        banners = [l for l in text.splitlines() if l.startswith("Create FDTD engine")]
        if kind == "refused":
            fails = []
            if rc != 4:
                fails.append("exit %s, not 4" % rc)
            if secs > REFUSE_S:
                fails.append("%.1f s, more than %.0f s" % (secs, REFUSE_S))
            line = next((l for l in text.splitlines() if REFUSED_TEXT in l), "")
            if not line:
                fails.append("no %r line" % REFUSED_TEXT)
            elif match not in line:
                fails.append("the refusal does not name %r: %s" % (match, line.strip()))
            print("  %-34s refused  exit %s in %4.1f s  %s%s" % (s, rc, secs, line.strip()[:110],
                  ("  FAIL: " + "; ".join(fails)) if fails else ""))
            if [b for b in banners if not b.startswith(GPU_BANNER)]:
                fails.append("a CPU engine ran")
            problems += ["%s: %s" % (s, f) for f in fails]
        else:
            rc2, secs2, text2 = run_script(s, "multithreaded")
            fails = []
            for eng, r, t, b in (("gpu", rc, text, banners),
                                 ("multithreaded", rc2, text2, [l for l in text2.splitlines() if l.startswith("Create FDTD engine")])):
                if r in (0, 4, None):
                    fails.append("%s: exit %s" % (eng, r))
                if match not in t:
                    fails.append("%s: no %r" % (eng, match))
                if b:
                    fails.append("%s: an engine was created" % eng)
            print("  %-34s broken   exit %s (gpu) / %s (multithreaded), %r on both%s" % (s, rc, rc2, match,
                  ("  FAIL: " + "; ".join(fails)) if fails else ""))
            problems += ["%s: %s" % (s, f) for f in fails]

print("")
if problems:
    for p in problems:
        print("FAIL: " + p)
    sys.exit(1)
print("*** run_python_suite_gpu: all checks passed (logs in %s)" % out)
' "$REPO" "$OUT" "$TIMEOUT" "$SUITE" "$EXPECTED" ${NAMES[@]+"${NAMES[@]}"}
