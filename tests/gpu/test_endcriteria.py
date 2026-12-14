#!/usr/bin/env python3
"""End-criteria checks of the GPU engine (G06), with the openEMS command line
tool on tests/gpu/models/lossy_cavity.py.

  exact      lossy_cavity with --exact-endcriteria and EndCriteria=1e-4
             (-40 dB), NrTS 100000, run with the basic engine (FTZ/DAZ
             preloaded, as compare.py runs it), the multithreaded engine and
             the GPU engine. Pass: every run reaches the end criterion; the
             GPU stops at exactly the basic engine's timestep (both evaluate
             the same double formula on bitwise identical fields); the GPU is
             within one end-criteria interval (the excitation's Nyquist
             number) of the multithreaded engine, whose energy is summed in
             float lanes. The raw basic engine (no FTZ) is run for the record.
  wallclock  the 'large' lossy_cavity (about 1.2 M cells) with the default,
             wall-clock throttled end criteria (EndCriteria=1e-5), GPU only.
             Pass: at least 3 progress lines, each with a finite positive
             energy and a -dB value; after the energy peak the -dB values
             only grow; the run ends with 'end-criteria of -50dB reached' at
             the timestep of the last progress line, the first below -50 dB.
  fault      the 'exact' run on the GPU with OPENEMS_GPU_FAULT=energy (the
             first energy reduction fails). Pass: the engine error is
             reported, RunFDTD stops with 'the engine failed' and does not
             claim the end criterion, the process does not crash.

  test_endcriteria.py [--gpu-device N] [--threads N] [--only NAME...] [--keep]

Exit 0 when every check that ran passed. Run it with the prefix's venv python
from outside python/.
"""

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare  # noqa: E402

END_RE = re.compile(r'end-criteria of -([\d.]+)dB reached after (\d+) timesteps \(-([\d.]+)dB\)')
INTERVAL_RE = re.compile(r'Exact-endcriteria: evaluating the end criteria every (\d+) timestep')
NYQUIST_RE = re.compile(r'Nyquist rate: (\d+) timesteps')
ITER_RE = re.compile(r'Time for (\d+) iterations')
PROGRESS_RE = re.compile(r'Timestep:\s+(\d+) .*\|\| Energy: ~\s*(\S+) \(-\s*([\d.]+|inf|nan)dB\)')


class Failed(Exception):
    pass


def write_xml(case, path, end_criteria, nrts):
    fdtd, _ = compare.write_model_xml('lossy_cavity', case, path)
    tree = ET.parse(path)
    fd = tree.getroot().find('FDTD')
    fd.set('endCriteria', repr(end_criteria))
    fd.set('NumberOfTimesteps', str(nrts))
    tree.write(path, encoding='UTF-8', xml_declaration=True)
    del fdtd


def run(args, xml, rdir, engine, extra=(), env_extra=None, ftz=False):
    os.makedirs(rdir)
    env = dict(os.environ)
    env.update(env_extra or {})
    if ftz:
        env['LD_PRELOAD'] = args.ftz_lib
    cmd = [args.openems, xml, '--engine=' + engine] + list(extra)
    if engine == 'multithreaded' and args.threads:
        cmd.append('--numThreads=%d' % args.threads)
    if engine == 'gpu' and args.gpu_device is not None:
        cmd.append('--gpu-device=%s' % args.gpu_device)
    log = rdir + '.log'
    with open(log, 'w') as f:
        p = subprocess.run(cmd, cwd=rdir, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=args.timeout)
    out = open(log, errors='replace').read()
    banners = re.findall(r'^Create FDTD engine.*$', out, re.M)
    if len(banners) != 1 or not re.match(compare.ENGINE_BANNER[engine], banners[0]):
        raise Failed('%s: the log shows %r instead of the %s engine (%s)' % (engine, banners, engine, log))
    return p.returncode, out, log


def stop_step(engine, out, log):
    m = END_RE.search(out)
    if not m:
        raise Failed('%s: no "end-criteria ... reached" line (%s)' % (engine, log))
    return int(m.group(2)), float(m.group(3))


def check_exact(args, work):
    xml = os.path.join(work, 'exact.xml')
    write_xml('default', xml, 1e-4, 100000)
    res = {}
    for tag, engine, ftz in (('basic', 'basic', True), ('multithreaded', 'multithreaded', False),
                             ('gpu', 'gpu', False), ('basic_raw', 'basic', False)):
        rc, out, log = run(args, xml, os.path.join(work, 'exact_' + tag), engine, ['--exact-endcriteria'], ftz=ftz)
        if rc != 0:
            raise Failed('%s: exit code %d (%s)' % (tag, rc, log))
        m = INTERVAL_RE.search(out)
        if not m:
            raise Failed('%s: no exact-endcriteria line (%s)' % (tag, log))
        ts, db = stop_step(tag, out, log)
        res[tag] = (ts, db, int(m.group(1)))
        print('  %-14s stopped at timestep %6d (-%s dB), end criteria every %d timesteps' % (
            tag, ts, db, int(m.group(1))), flush=True)
    interval = res['gpu'][2]
    if any(r[2] != interval for r in res.values()):
        raise Failed('the engines report different end-criteria intervals: %s' % res)
    gpu, basic, mt = res['gpu'][0], res['basic'][0], res['multithreaded'][0]
    if gpu != basic:
        raise Failed('GPU stopped at %d, the basic engine at %d' % (gpu, basic))
    if abs(gpu - mt) > interval:
        raise Failed('GPU stopped at %d, multithreaded at %d: more than one interval (%d) apart'
                     % (gpu, mt, interval))
    if gpu >= 100000:
        raise Failed('the GPU run hit NrTS')
    return 'GPU %d == basic %d; multithreaded %d (|diff| %d <= %d); raw basic %d' % (
        gpu, basic, mt, abs(gpu - mt), interval, res['basic_raw'][0])


def check_wallclock(args, work):
    xml = os.path.join(work, 'wallclock.xml')
    write_xml('large', xml, 1e-5, 1000000)
    rc, out, log = run(args, xml, os.path.join(work, 'wallclock_gpu'), 'gpu')
    if rc != 0:
        raise Failed('exit code %d (%s)' % (rc, log))
    rows = [(int(t), float(e), float(d)) for t, e, d in PROGRESS_RE.findall(out)]
    for t, e, d in rows:
        print('  timestep %7d  energy %.3e  -%.2f dB' % (t, e, d), flush=True)
    ts, db = stop_step('gpu', out, log)
    print('  stopped at timestep %d (-%.2f dB)' % (ts, db), flush=True)
    if len(rows) < 3:
        raise Failed('only %d progress lines; the run was too short to test the wall-clock path (%s)'
                     % (len(rows), log))
    for t, e, d in rows:
        if not (math.isfinite(e) and e > 0 and math.isfinite(d) and d >= 0):
            raise Failed('timestep %d: energy %g, -%g dB (%s)' % (t, e, d, log))
    peak = max(range(len(rows)), key=lambda i: rows[i][1])
    after = [d for _, _, d in rows[peak:]]
    if any(b < a for a, b in zip(after, after[1:])):
        raise Failed('-dB values do not grow after the energy peak: %s' % after)
    # the wall-clock path evaluates the criterion only in a progress report:
    # the last one is the one that crossed -50 dB, the one before it did not
    if not (db >= 50 and abs(rows[-1][2] - db) < 0.01 and rows[-1][0] == ts and rows[-2][2] < 50):
        raise Failed('stop at timestep %d, -%.2f dB; last two progress lines %s' % (ts, db, rows[-2:]))
    return '%d progress lines, energy %.2e -> %.2e, -dB %.2f -> %.2f, stopped at %d (-%.2f dB)' % (
        len(rows), rows[0][1], rows[-1][1], rows[0][2], rows[-1][2], ts, db)


def check_fault(args, work):
    xml = os.path.join(work, 'fault.xml')
    write_xml('default', xml, 1e-4, 100000)
    rc, out, log = run(args, xml, os.path.join(work, 'fault_gpu'), 'gpu', ['--exact-endcriteria'],
                       env_extra={'OPENEMS_GPU_FAULT': 'energy'})
    if rc < 0:
        raise Failed('openEMS crashed (signal %d, %s)' % (-rc, log))
    if 'injected device error (OPENEMS_GPU_FAULT=energy)' not in out:
        raise Failed('no injected-error message (%s)' % log)
    m = re.search(r'RunFDTD: Error: the engine failed, stopping after (\d+) timesteps', out)
    if not m:
        raise Failed('RunFDTD did not stop with an engine error (%s)' % log)
    if END_RE.search(out):
        raise Failed('the run claims the end criterion although the energy failed (%s)' % log)
    it = ITER_RE.search(out)
    return 'exit code %d, stopped after %s timesteps with the engine error, %s iterations reported' % (
        rc, m.group(1), it.group(1) if it else '?')


CHECKS = [('exact', check_exact), ('wallclock', check_wallclock), ('fault', check_fault)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gpu-device', help='passed as --gpu-device to the gpu engine')
    ap.add_argument('--threads', type=int, default=8, help='multithreaded engine threads (default %(default)s)')
    ap.add_argument('--only', nargs='+', choices=[n for n, _ in CHECKS])
    ap.add_argument('--openems', default=os.path.join(compare.PREFIX, 'bin', 'openEMS'))
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--keep', action='store_true', help='keep the work directory')
    args = ap.parse_args()

    work = tempfile.mkdtemp(prefix='gpu_endcrit_')
    args.ftz_lib = compare.build_ftz_preload(work)
    print('work dir %s' % work, flush=True)
    fails = 0
    for name, fn in CHECKS:
        if args.only and name not in args.only:
            continue
        print('%s:' % name, flush=True)
        try:
            print('  PASS  %s' % fn(args, work), flush=True)
        except (Failed, subprocess.TimeoutExpired, compare.RunError) as e:
            print('  FAIL  %s' % e, flush=True)
            fails += 1
    if fails or args.keep:
        print('work dir kept: %s' % work)
    else:
        shutil.rmtree(work, ignore_errors=True)
    print('%s' % ('FAIL' if fails else 'PASS'))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
