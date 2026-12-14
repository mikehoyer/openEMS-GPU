#!/usr/bin/env python3
"""Throughput benchmark model: an air box with PML_8 on all faces, a lumped
port feeding a short PEC dipole, and a dielectric slab. Uniform mesh, fixed
step count, end criterion off.

  bench_box.py run --mcells 12 [--engine multithreaded] [--threads N]
      Run once in this process and print a RESULT line.
  bench_box.py baseline --mcells 2 12 --out FILE
      Run each size in a child process and write a summary table.

openEMS reports the operator creation time (CalcECOperator, compression,
extensions; needs verbose>=1) and the time-loop time and speed; peak RSS is
the child's ru_maxrss.
"""

import argparse
import datetime
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time

UNIT = 1e-3     # mm
DELTA = 1.0     # mesh step, mm (lambda/30 at F_MAX)
F_MAX = 10e9


def grid_lines(mcells):
    """Line counts (nx, ny, nz) with nz ~ 0.76 nx and nx*ny*nz ~ mcells*1e6."""
    n = round((mcells * 1e6 / 0.76) ** (1 / 3))
    return n, n, round(0.76 * n)


def build(mcells, nrts=2000, nf2ff=0):
    """The box; with nf2ff > 0 also an NF2FF box recording that many
    frequencies (1..10 GHz) in the frequency domain."""
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    nx, ny, nz = grid_lines(mcells)
    fdtd = openEMS(NrTS=nrts, EndCriteria=0)
    fdtd.SetGaussExcite(F_MAX / 2, F_MAX / 2)
    fdtd.SetBoundaryCond(['PML_8'] * 6)

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(UNIT)
    for ax, n in zip('xyz', (nx, ny, nz)):
        mesh.SetLines(ax, [DELTA * (i - (n - 1) / 2) for i in range(n)])

    # Dielectric slab across the lower quarter of the box, inside the PML.
    lz = DELTA * (nz - 1) / 2
    sub = csx.AddMaterial('slab', epsilon=4.3, kappa=1e-3)
    sub.AddBox([-1e4, -1e4, -1e4], [1e4, 1e4, -lz / 2])

    # 50 Ohm port in the centre feeding a z-directed PEC dipole.
    arm = DELTA * round(nz / 8)
    pec = csx.AddMetal('dipole')
    pec.AddBox([-DELTA, -DELTA, DELTA], [DELTA, DELTA, arm])
    pec.AddBox([-DELTA, -DELTA, -arm], [DELTA, DELTA, -DELTA])
    fdtd.AddLumpedPort(1, 50, [-DELTA, -DELTA, -DELTA], [DELTA, DELTA, DELTA], 'z', excite=1)
    if nf2ff:
        fdtd.CreateNF2FFBox(frequency=[1e9 + 9e9 * k / max(nf2ff - 1, 1) for k in range(nf2ff)])
    return fdtd, (nx, ny, nz)


def cmd_run(args):
    sim_path = args.sim_path or tempfile.mkdtemp(prefix='bench_box_')
    t0 = time.perf_counter()
    fdtd, lines = build(args.mcells, args.nrts, args.nf2ff)
    t1 = time.perf_counter()
    kw = dict(verbose=1, engine=args.engine)
    if args.threads:
        kw['numThreads'] = args.threads
    sys.stdout.flush()
    ec = fdtd.Run(sim_path, cleanup=True, **kw) or 0  # None on success
    t2 = time.perf_counter()
    if not args.sim_path:
        shutil.rmtree(sim_path, ignore_errors=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print('RESULT lines=%dx%dx%d model_s=%.3f run_s=%.3f peak_rss_mb=%.1f exit=%s'
          % (lines + (t1 - t0, t2 - t1, rss, ec)), flush=True)
    return 0 if not ec else 1


PATTERNS = {
    'cells': r'FDTD simulation size: .* --> (\S+) FDTD cells',
    'threads': r'Multithreaded operator using (\d+) threads',
    'op_s': r'Creation time for operator: (\S+) s',
    'steps': r'Time for (\d+) iterations',
    'loop_s': r'Time for \d+ iterations with \S+ cells : (\S+) sec',
    'mcs': r'Speed: (\S+) MCells/s',
    'run_s': r'RESULT .*run_s=(\S+)',
    'rss': r'RESULT .*peak_rss_mb=(\S+)',
    'exit': r'RESULT .*exit=(\S+)',
}


def parse(out):
    res = {}
    for k, p in PATTERNS.items():
        m = re.search(p, out)
        res[k] = m.group(1) if m else None
    return res


def busy_jiffies():
    """System-wide busy CPU time in seconds (all CPUs), from /proc/stat."""
    with open('/proc/stat') as f:
        v = [int(x) for x in f.readline().split()[1:]]
    # user nice system idle iowait irq softirq steal
    return (v[0] + v[1] + v[2] + v[5] + v[6] + v[7]) / os.sysconf('SC_CLK_TCK')


def heavy_processes():
    """Other processes using more than one core right now (program + first arg)."""
    out = subprocess.run(['top', '-b', '-c', '-n', '2', '-d', '0.5', '-w', '512'],
                         capture_output=True, text=True).stdout
    last = out.split('\n\n')[-1] if out else ''
    res = set()
    for line in last.splitlines():
        f = line.split(None, 11)
        if len(f) == 12 and f[0].isdigit() and float(f[8]) > 100:
            argv = f[11].split()
            res.add(' '.join([os.path.basename(argv[0])] + argv[1:2]))
    return res


def cmd_baseline(args):
    import openEMS
    info = [
        'date: %s' % datetime.datetime.now().isoformat(timespec='seconds'),
        'host: %s, %s, %d logical CPUs' % (platform.node(), _cpu_model(), os.cpu_count()),
        'openEMS: %s (%s)' % (openEMS.__version__, os.path.dirname(openEMS.__file__)),
        'model: bench_box.py, engine %s, NrTS %d, EndCriteria 0, PML_8 on all faces, '
        'lumped port + PEC dipole + dielectric slab, uniform %.1f mm mesh'
        % (args.engine, args.nrts, DELTA),
        'command: bench_box.py %s' % ' '.join(sys.argv[1:]),
    ]
    rows = []
    for mc in args.mcells:
        for threads in args.threads:
            for rep in range(args.repeat):
                rows.append(_baseline_run(args, mc, threads, rep))

    lines = ['%-5s %-9s %-7s %-7s %-8s %-8s %-8s %-10s %s' % (
        'size', 'cells', 'threads', 'MC/s', 'loop_s', 'setup_s', 'other_s', 'peakRSS_MB', 'bg_cores')]
    for r in rows:
        lines.append('%-5s %-9.0f %-7s %-7.1f %-8.2f %-8.2f %-8.2f %-10.0f %-5.1f' % (
            '%gM' % r['mc'], float(r['cells']), r['threads'], float(r['mcs']),
            float(r['loop_s']), float(r['op_s']), float(r['run_s']) - float(r['loop_s']),
            float(r['rss']), r['bg']))
    lines += [
        '',
        'MC/s, loop_s: openEMS "Time for N iterations" (time loop only).',
        'setup_s: openEMS "Creation time for operator" (CalcECOperator, compression,',
        '         extension setup, excitation).',
        'other_s: Run() wall time minus loop_s (setup_s plus engine creation,',
        '         processing init and teardown).',
        'peakRSS_MB: ru_maxrss of the run process.',
        'bg_cores: average CPU cores busy with other work during the run',
        '          (system busy time minus this run\'s own CPU time, over wall time).',
    ]
    busy = sorted(set().union(*(r['busy'] for r in rows)))
    if busy:
        lines.append('Other processes using more than one core during the runs:')
        lines += ['  ' + b for b in busy]
    text = '\n'.join(l.rstrip() for l in info + [''] + lines) + '\n'
    print(text)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(text)
    return 0


def _baseline_run(args, mc, threads, rep):
    busy = heavy_processes()
    c0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    b0, w0 = busy_jiffies(), time.time()
    cmd = [sys.executable, os.path.abspath(__file__), 'run', '--mcells', str(mc),
           '--engine', args.engine, '--nrts', str(args.nrts), '--threads', str(threads)]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd='/')
    b1, w1 = busy_jiffies(), time.time()
    c1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    own = (c1.ru_utime - c0.ru_utime) + (c1.ru_stime - c0.ru_stime)
    bg = (b1 - b0 - own) / (w1 - w0)
    busy |= heavy_processes()
    out = p.stdout + p.stderr
    if args.log_dir:
        os.makedirs(args.log_dir, exist_ok=True)
        name = 'bench_box_%gM_t%d_%d.log' % (mc, threads, rep)
        with open(os.path.join(args.log_dir, name), 'w') as f:
            f.write(out)
    r = parse(out)
    if p.returncode or r['exit'] != '0' or None in (r['mcs'], r['op_s'], r['run_s'], r['rss']):
        sys.stderr.write(out[-4000:])
        sys.exit('run %gM/%d threads failed (rc %d)' % (mc, threads, p.returncode))
    r.update(mc=mc, bg=bg, busy=busy)
    print('%gM, %s threads: %s MC/s, setup %s s, peak RSS %s MB, %.1f background cores'
          % (mc, r['threads'], r['mcs'], r['op_s'], r['rss'], bg), flush=True)
    return r


def _cpu_model():
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'baseline'):
        s = sub.add_parser(name)
        s.add_argument('--engine', default='multithreaded')
        s.add_argument('--nrts', type=int, default=2000)
        if name == 'run':
            s.add_argument('--mcells', type=float, required=True)
            s.add_argument('--threads', type=int, default=0,
                           help='0 = openEMS default (starts at 1 thread and ramps up)')
            s.add_argument('--sim-path', help='keep the run output here')
            s.add_argument('--nf2ff', type=int, default=0, metavar='F',
                           help='add an NF2FF box recording F frequencies in the frequency domain')
        else:
            s.add_argument('--mcells', type=float, nargs='+', default=[2, 12])
            s.add_argument('--threads', type=int, nargs='+', default=[24])
            s.add_argument('--repeat', type=int, default=1)
            s.add_argument('--out', help='write the summary here')
            s.add_argument('--log-dir', help='keep each run log here')
    args = ap.parse_args()
    return cmd_run(args) if args.cmd == 'run' else cmd_baseline(args)


if __name__ == '__main__':
    sys.exit(main())
