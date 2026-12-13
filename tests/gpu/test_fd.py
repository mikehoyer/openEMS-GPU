#!/usr/bin/env python3
"""Checks of the GPU engine's frequency-domain field dumps (G12): E and H
dumps accumulate on the device (ProcessFieldsFD_GPU), everything else on
the host through the mirror.

  nf2ff    nf2ff_monopole_fd:f1 and :f51 (NF2FF box, dump types 10/11, node
           interpolation, 1 and 51 frequencies) through compare.py:
           multithreaded vs gpu with the FD dumps on the device and with
           OPENEMS_GPU_FD=host; pass if both are bitwise identical to the
           CPU (every FD dataset, the nf2ff results), every dump of the
           device run says 'device accumulation' and every dump of the host
           run 'host accumulation', the device run's mirror footprint does
           not hold the box faces, and the nf2ff Dmax and Prad of every run
           are within 1e-6 (relative) of the CPU's (printed).
  dumps    fd_dumps:device and :host through compare.py the same way: E and
           H dumps with no, node and cell interpolation, a sub-box, a plane,
           a late start and a VTK file accumulate on the device; J, rot(H),
           D, B, a sub-sampled and an optimal-resolution box on the host,
           each saying why. Pass if all runs are bitwise identical to the
           CPU and every dump took the expected path.
  vram     nf2ff_monopole_fd:f1 with OPENEMS_GPU_FAULT=fd-vram (the dumps
           see no free device memory): pass if every dump warns and falls
           back to the host, and the run is bitwise identical to the CPU.
  bench    bench_box at --mcells (default 12) with an NF2FF box recording
           --freqs (default 101) frequencies, --nrts steps (default 2000),
           at --verbose=1: pass if the FD cost per sample, summed over the
           twelve dumps (device time of each sample's kernels, the batch
           accumulation included, plus the host time of Process), is under
           --max-ms (default 5).
  antennas python/Tests/NF2FF_Antennas.py on the GPU (run_python_test.py,
           TMPDIR in the work directory): pass if the script passes its own
           assertions, both Run() calls ran on the GPU, and the monopole's
           FD dumps accumulated on the device.

  test_fd.py [--gpu-device N] [--only NAME...] [--mcells M] [--freqs F] [--nrts N]
             [--max-ms MS] [--threads N] [--keep]

Exit 0 when every check that ran passed. Run it with the prefix's venv python
from outside python/.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'models'))
import compare  # noqa: E402

DEVICE_RE = re.compile(r"^GPU engine: FD dump '([^']+)': device accumulation", re.M)
HOST_RE = re.compile(r"^GPU engine: FD dump '([^']+)': host accumulation through the mirror \((.*)\)$", re.M)
STATS_RE = re.compile(r"^GPU engine: FD dump '([^']+)': (\d+) samples, device ([\d.]+) ms \(([\d.]+) ms per sample\), "
                      r"host ([\d.]+) ms \(([\d.]+) ms per sample\), read back in ([\d.]+) ms$", re.M)
FOOTPRINT_RE = re.compile(r'footprint (\d+)(?: \(whole field\))? volt \+ (\d+)(?: \(whole field\))? curr values')
FALLBACK = 'it accumulates on the host instead'
ITER_RE = re.compile(r'Time for (\d+) iterations')
NF2FF_TOL = 1e-6

# fd_dumps: dumps that remain on the host path (sub-sampled / opt-res);
# J, rot(H), D, B now accumulate on the device alongside E and H.
HOST_REASON = {'Ef_subsampled': 'a sub-sampled box',
               'Hf_optres': 'a box with an optimal resolution'}


class Check:
    def __init__(self, name):
        self.name, self.fails = name, []

    def expect(self, cond, what):
        print('  %s %s' % ('ok  ' if cond else 'FAIL', what), flush=True)
        if not cond:
            self.fails.append(what)


def run_compare(args, work, models, extra):
    cmd = [sys.executable, os.path.join(HERE, 'compare.py'), '--cmp', 'gpu', '--gpu-device', str(args.gpu_device),
           '--keep', '--work', work] + extra
    for m in models:
        cmd += ['--model', m]
    p = subprocess.run(cmd, capture_output=True, text=True, errors='replace', timeout=args.timeout)
    for l in p.stdout.splitlines():
        if l.strip().startswith(('IDENTICAL', 'DIFF', 'first', 'ran', 'physics', 'ERROR')):
            print('    ' + l.strip())
    return p


def read(path):
    return open(path, errors='replace').read() if os.path.exists(path) else ''


def dumps_of(model, case):
    if model == 'fd_dumps':
        import fd_dumps
        return sorted(fd_dumps.DUMPS[case])
    return sorted('nf2ff_%s_%d' % (f, n) for f in 'EH' for n in range(5))


def check_paths(c, label, log, model, case, mode):
    """Every dump of the run took the expected path."""
    dev = set(DEVICE_RE.findall(log))
    host = dict(HOST_RE.findall(log))
    names = dumps_of(model, case)
    if mode == 'host':
        c.expect(not dev and all(host.get(n) == 'OPENEMS_GPU_FD=host' for n in names),
                 '%s: all %d dumps on the host (OPENEMS_GPU_FD=host)' % (label, len(names)))
    elif model == 'fd_dumps' and case == 'host':
        exp_host = set(HOST_REASON.keys())
        exp_dev = set(names) - exp_host
        bad_host = [n for n in exp_host if host.get(n) != HOST_REASON[n]]
        c.expect(dev == exp_dev and not bad_host and set(host.keys()) == exp_host,
                 '%s: %d dumps on device (%s) and %d on host (%s)' % (
                     label, len(exp_dev), ', '.join(sorted(exp_dev)),
                     len(exp_host), '; '.join('%s: %s' % (n, host.get(n)) for n in sorted(exp_host))))
    else:
        c.expect(dev == set(names) and not host, '%s: all %d dumps on the device' % (label, len(names)))


def check_nf2ff(args, work):
    c = Check('nf2ff')
    cw = os.path.join(work, 'nf2ff')
    p = run_compare(args, cw, ['nf2ff_monopole_fd'], ['--fd', 'device', 'host'])
    c.expect(p.returncode == 0, 'compare.py: multithreaded, gpu FD device and gpu FD host bitwise identical at 1 and '
             '51 frequencies (FD datasets and nf2ff results; exit %d)' % p.returncode)
    import nf2ff_monopole_fd as model
    for case in ('f1', 'f51'):
        cdir = os.path.join(cw, 'nf2ff_monopole_fd', case)
        logs = {m: read(os.path.join(cdir, 'gpu_gpu_fd-%s.log' % m)) for m in ('device', 'host')}
        for m in ('device', 'host'):
            check_paths(c, '%s, FD %s' % (case, m), logs[m], 'nf2ff_monopole_fd', case, m)
        fp = {m: FOOTPRINT_RE.search(logs[m]) for m in logs}
        if fp['device'] and fp['host']:
            dv = int(fp['device'].group(1)) + int(fp['device'].group(2))
            hv = int(fp['host'].group(1)) + int(fp['host'].group(2))
            c.expect(dv < 100 and hv > 1000, '%s: mirror footprint %d values with the FD dumps on the device, %d on '
                     'the host (the box faces)' % (case, dv, hv))
        else:
            c.expect(False, '%s: mirror summary lines found' % case)
        # nf2ff of each run against the CPU's
        fdtd, ctx = model.build(case)
        res = {}
        for tag in ('multithreaded', 'gpu_gpu_fd-device', 'gpu_gpu_fd-host'):
            rd = os.path.join(cdir, tag)
            if os.path.isdir(rd):
                r = model.post(rd, case, ctx)
                res[tag] = (float(np.ravel(r['dmax'])[0]), float(np.ravel(r['prad'])[0]))
        del fdtd
        ref = res.get('multithreaded')
        for tag in ('gpu_gpu_fd-device', 'gpu_gpu_fd-host'):
            if ref and tag in res:
                dd = abs(res[tag][0] / ref[0] - 1)
                dp = abs(res[tag][1] / ref[1] - 1)
                c.expect(dd <= NF2FF_TOL and dp <= NF2FF_TOL,
                         '%s %s: Dmax %.9g vs %.9g (rel. diff %.3g), Prad %.9g vs %.9g W (rel. diff %.3g), limit %g'
                         % (case, tag, res[tag][0], ref[0], dd, res[tag][1], ref[1], dp, NF2FF_TOL))
            else:
                c.expect(False, '%s %s: nf2ff results' % (case, tag))
    if c.fails:
        print(p.stdout[-3000:])
    return c


def check_dumps(args, work):
    c = Check('dumps')
    cw = os.path.join(work, 'dumps')
    p = run_compare(args, cw, ['fd_dumps'], ['--fd', 'device', 'host'])
    c.expect(p.returncode == 0, 'compare.py: multithreaded, gpu FD device and gpu FD host bitwise identical, both '
             'cases (exit %d)' % p.returncode)
    for case in ('device', 'host'):
        cdir = os.path.join(cw, 'fd_dumps', case)
        for m in ('device', 'host'):
            check_paths(c, '%s, FD %s' % (case, m), read(os.path.join(cdir, 'gpu_gpu_fd-%s.log' % m)),
                        'fd_dumps', case, m)
    if c.fails:
        print(p.stdout[-3000:])
    return c


def check_vram(args, work):
    c = Check('vram')
    cw = os.path.join(work, 'vram')
    p = run_compare(args, cw, ['nf2ff_monopole_fd:f1'], ['--cmp-env', 'OPENEMS_GPU_FAULT=fd-vram'])
    c.expect(p.returncode == 0, 'compare.py: multithreaded vs gpu with no device memory for the FD dumps, '
             'bitwise identical (exit %d)' % p.returncode)
    log = read(os.path.join(cw, 'nf2ff_monopole_fd', 'f1', 'gpu_gpu_fault-fd-vram.log'))
    names = dumps_of('nf2ff_monopole_fd', 'f1')
    n = log.count(FALLBACK)
    c.expect(n == len(names), '%d of %d dumps warn that they accumulate on the host instead' % (n, len(names)))
    for l in log.splitlines():
        if FALLBACK in l:
            print('    ' + l.strip())
            break
    host = dict(HOST_RE.findall(log))
    c.expect(set(host) == set(names) and not DEVICE_RE.findall(log), 'every dump on the host')
    return c


def check_bench(args, work):
    c = Check('bench')
    xml_dir = os.path.join(work, 'bench')
    p = subprocess.run([sys.executable, os.path.join(HERE, 'unit', 'write_model_xml.py'), '--out', xml_dir,
                        '--nrts', str(args.nrts), '--nf2ff', str(args.freqs), 'bench_box:%g' % args.mcells],
                       capture_output=True, text=True, errors='replace')
    xml = os.path.join(xml_dir, 'bench_box_%g_nf2ff%d.xml' % (args.mcells, args.freqs))
    c.expect(p.returncode == 0 and os.path.exists(xml), 'bench_box XML with an NF2FF box written')
    if c.fails:
        print(p.stdout + p.stderr)
        return c
    run_dir = os.path.join(work, 'bench_run')
    os.makedirs(run_dir)
    cmd = [args.openems, xml, '--engine=gpu', '--gpu-device=%s' % args.gpu_device, '--verbose=1']
    if args.threads:
        cmd.append('--numThreads=%d' % args.threads)
    p = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True, errors='replace', timeout=args.timeout)
    out = p.stdout + p.stderr
    with open(run_dir + '.log', 'w') as f:
        f.write(out)
    m = ITER_RE.findall(out)
    c.expect(p.returncode == 0 and m and int(m[-1]) == args.nrts, 'the run reached NrTS %d (exit %d)'
             % (args.nrts, p.returncode))
    cells = re.search(r'Time for \d+ iterations with (\S+) cells : (\S+) sec', out)
    speed = re.search(r'Speed: ([\d.]+) MCells/s', out)
    if cells and speed:
        print('    %s cells, time loop %s s, %s MCells/s' % (cells.group(1), cells.group(2), speed.group(1)))
    dev = DEVICE_RE.findall(out)
    stats = STATS_RE.findall(out)
    c.expect(len(dev) == 12 and len(stats) == 12, '12 dumps on the device (%d), 12 statistics lines (%d)'
             % (len(dev), len(stats)))
    if stats:
        samples = sorted(set(int(s[1]) for s in stats))
        d = sum(float(s[3]) for s in stats)
        h = sum(float(s[5]) for s in stats)
        rb = sum(float(s[6]) for s in stats)
        tot = sum(float(s[2]) + float(s[4]) for s in stats)
        print('    %s samples per dump; per sample, all 12 dumps: device %.3f ms + host %.3f ms = %.3f ms; '
              'read back at the end %.0f ms' % ('/'.join(map(str, samples)), d, h, d + h, rb))
        if cells:
            print('    FD total %.3f s = %.1f %% of the time loop' % (tot / 1e3, 100 * tot / 1e3 / float(cells.group(2))))
        c.expect(d + h < args.max_ms, 'FD cost per sample %.3f ms at %d frequencies (limit %.1f ms)'
                 % (d + h, args.freqs, args.max_ms))
    return c


def check_antennas(args, work):
    c = Check('antennas')
    tmp = os.path.join(work, 'antennas')
    os.makedirs(tmp)
    env = dict(os.environ, TMPDIR=tmp, OPENEMS_ENGINE='gpu')
    cmd = [sys.executable, os.path.join(HERE, 'run_python_test.py'), '--gpu-device', str(args.gpu_device),
           '--verbose', '1', '--expect-runs', '2', '--log', tmp + '.log',
           os.path.join(REPO, 'python', 'Tests', 'NF2FF_Antennas.py')]
    p = subprocess.run(cmd, capture_output=True, text=True, errors='replace', timeout=args.timeout, cwd=work, env=env)
    out = p.stdout
    for l in out.splitlines():
        if l.startswith(('PASS', 'FAIL', '@@run_python_test:')) or 'Dmax' in l or 'P_rad' in l:
            print('    ' + l.strip())
    c.expect(p.returncode == 0 and '@@run_python_test: PASS' in out,
             'NF2FF_Antennas.py passes on the GPU, 2 Run() calls (exit %d)' % p.returncode)
    dev = DEVICE_RE.findall(out)
    c.expect(len(dev) == 10 and all(n.startswith('nf2ff_') for n in dev) and not HOST_RE.findall(out),
             'the monopole\'s FD dumps accumulated on the device (%d dumps)' % len(dev))
    return c


CHECKS = {'nf2ff': check_nf2ff, 'dumps': check_dumps, 'vram': check_vram, 'bench': check_bench,
          'antennas': check_antennas}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gpu-device', default='auto', help='GPU (default %(default)s)')
    ap.add_argument('--only', nargs='+', choices=sorted(CHECKS), help='run only these checks')
    ap.add_argument('--mcells', type=float, default=12, help='bench_box size in M cells (default %(default)s)')
    ap.add_argument('--freqs', type=int, default=101, help='bench_box NF2FF frequencies (default %(default)s)')
    ap.add_argument('--nrts', type=int, default=2000, help='bench_box timesteps (default %(default)s)')
    ap.add_argument('--max-ms', type=float, default=5.0, help='bench limit per FD sample (default %(default)s)')
    ap.add_argument('--threads', type=int, default=16,
                    help='operator setup threads for bench_box (default %(default)s; 0 = openEMS default)')
    ap.add_argument('--openems', default=os.environ.get('OPENEMS_BIN', os.path.join(compare.PREFIX, 'bin', 'openEMS')))
    ap.add_argument('--timeout', type=int, default=3600)
    ap.add_argument('--keep', action='store_true', help='keep the work directory')
    args = ap.parse_args()

    work = tempfile.mkdtemp(prefix='gpu_fd_')
    results = []
    for name in args.only or list(CHECKS):
        print('%s:' % name, flush=True)
        results.append(CHECKS[name](args, work))
    bad = [r.name for r in results if r.fails]
    print('\n%s' % ('FAIL: ' + ' '.join(bad) if bad else 'PASS (%d checks)' % len(results)))
    if bad or args.keep:
        print('work directory: %s' % work)
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
