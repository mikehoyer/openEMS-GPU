#!/usr/bin/env python3
"""Run an unmodified openEMS Python script (e.g. python/Tests/LumpedRLC.py) on a chosen engine.

  run_python_test.py [--engine gpu] [--gpu-device N] [--verbose N] [--expect-runs N] [--log FILE] SCRIPT [ARGS...]

Every openEMS.Run() of the script gets engine=ENGINE (and gpu_device for the
GPU, and verbose with --verbose) unless the script passes its own. The
library's OPENEMS_ENGINE default does the same; this wrapper also counts the
Run() calls: it subclasses openEMS.openEMS in a child python, overrides Run()
to add the keyword defaults, and runs the script there with runpy as
__main__. --engine defaults to $OPENEMS_ENGINE, else gpu.

The verdict:
  - the script's exit code is 0 (its own closed-form assertions passed);
  - each Run() printed the engine banner of the requested engine
    ('Create FDTD engine (GPU' for gpu), counted against the Run() calls;
  - with --expect-runs N, exactly N Run() calls were made.
Exit 0 on pass, 1 on fail. The combined output goes to stdout and, with
--log, to a file.

Run it from anywhere but python/ (from there `import openEMS` picks up the
source tree), with the python of the install under test, e.g.
  cd /tmp && ~/opt/openEMS-gpu/venv/bin/python <repo>/tests/gpu/run_python_test.py \\
      --gpu-device 1 --expect-runs 7 <repo>/python/Tests/LumpedRLC.py
"""

import argparse
import os
import re
import subprocess
import sys
import time

BANNERS = {
    'gpu': 'Create FDTD engine (GPU',
    'multithreaded': 'Create FDTD engine (compressed SSE + multi-threading)',
    'fastest': 'Create FDTD engine (compressed SSE + multi-threading)',
    'sse-compressed': 'Create FDTD engine (compressed SSE)',
    'sse': 'Create FDTD engine (SSE)',
    'basic': 'Create FDTD engine',
}

RUN_MARK = '@@run_python_test: Run('

# Runs in the child python: argv = [script, args...]; env carries the defaults.
BOOTSTRAP = r'''
import os, runpy, sys
import openEMS
_base = openEMS.openEMS
_engine = os.environ['RUN_PYTHON_TEST_ENGINE']
_device = os.environ.get('RUN_PYTHON_TEST_GPU_DEVICE', '')
_verbose = os.environ.get('RUN_PYTHON_TEST_VERBOSE', '')

class openEMS_engine_default(_base):
    def Run(self, sim_path, *args, **kw):
        kw.setdefault('engine', _engine)
        if kw['engine'] == 'gpu' and _device:
            kw.setdefault('gpu_device', _device)
        if _verbose:
            kw.setdefault('verbose', int(_verbose))
        print('@@run_python_test: Run(%s, engine=%s)' % (sim_path, kw['engine']), flush=True)
        sys.stdout.flush()
        return _base.Run(self, sim_path, *args, **kw)

openEMS.openEMS = openEMS_engine_default
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name='__main__')
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--engine', default=os.environ.get('OPENEMS_ENGINE') or 'gpu')
    ap.add_argument('--gpu-device', default='', help="passed as gpu_device (default: the library's 'auto')")
    ap.add_argument('--verbose', type=int, default=None, help='verbose= for every Run() that does not set it')
    ap.add_argument('--expect-runs', type=int, default=None)
    ap.add_argument('--log', default=None)
    ap.add_argument('--timeout', type=float, default=3600)
    ap.add_argument('script')
    ap.add_argument('args', nargs=argparse.REMAINDER)
    a = ap.parse_args()

    if a.engine not in BANNERS:
        ap.error('unknown engine %r' % a.engine)
    env = dict(os.environ)
    env['RUN_PYTHON_TEST_ENGINE'] = a.engine
    env['RUN_PYTHON_TEST_GPU_DEVICE'] = str(a.gpu_device)
    env['RUN_PYTHON_TEST_VERBOSE'] = '' if a.verbose is None else str(a.verbose)
    env.setdefault('MPLBACKEND', 'Agg')
    env['PYTHONUNBUFFERED'] = '1'
    cmd = [sys.executable, '-c', BOOTSTRAP, os.path.abspath(a.script)] + a.args

    t0 = time.time()
    log = open(a.log, 'w') if a.log else None
    out = []
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
                         errors='replace')
    try:
        for line in p.stdout:
            out.append(line)
            sys.stdout.write(line)
            if log:
                log.write(line)
        rc = p.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = 'timeout'
    if log:
        log.close()
    text = ''.join(out)

    runs = text.count(RUN_MARK)
    banner = BANNERS[a.engine]
    if a.engine == 'basic':
        banners = len(re.findall(r'^Create FDTD engine$', text, re.M))
    else:
        banners = text.count(banner)
    problems = []
    if rc != 0:
        problems.append('the script exited with %s' % rc)
    if runs == 0:
        problems.append('the script never called openEMS.Run()')
    if banners != runs:
        problems.append("%d Run() calls but %d '%s' banners" % (runs, banners, banner))
    if a.expect_runs is not None and runs != a.expect_runs:
        problems.append('%d Run() calls, expected %d' % (runs, a.expect_runs))
    print('\n@@run_python_test: %s, engine %s: %d Run() calls, %d engine banners, exit %s, %.0f s'
          % (os.path.basename(a.script), a.engine, runs, banners, rc, time.time() - t0))
    if problems:
        print('@@run_python_test: FAIL: ' + '; '.join(problems))
        return 1
    print('@@run_python_test: PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
