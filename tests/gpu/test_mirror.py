#!/usr/bin/env python3
"""Checks of the GPU engine's footprint host mirror (G08), with the openEMS
command line tool. Bitwise identity of the two mirror modes on the whole zoo
is compare.py's job (--mirror footprint full); these are the rest.

  d2h    lumped_port_r:R50 in footprint mode at --verbose=2: every chunk end
         logs its mirror transfer; pass if there is one log line per chunk
         end, every transfer is gathered (no whole field) and at most
         64 KiB, and the run reaches NrTS.
  late   late_start_dump:pec and :default (dumps and a probe with a start
         time; PEC walls, and MUR walls as the model was written) through
         compare.py, multithreaded vs gpu in footprint and full mode; pass if
         all three are bitwise identical, each footprint run warns exactly
         once about values outside the footprint and counts at least one
         whole-field copy, and the full run never warns.
  bench  bench_box at --mcells (default 12) for --nrts steps (default 2000)
         in footprint mode at --verbose=1; pass if the mean chunk-end
         refresh is under 0.2 ms and the footprint bitmap takes under 10 MB
         of host memory. The engine queues the gather and its transfer
         behind the chunk's kernels and waits once, so the refresh costs the
         device time between two events around it plus the host time of the
         scatter after the wait; it reports the sum.

  test_mirror.py [--gpu-device N] [--only NAME...] [--mcells M] [--nrts N]
                 [--threads N] [--keep]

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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare  # noqa: E402

CHUNK_RE = re.compile(r'^GPU engine: chunk end at timestep (\d+): mirror D2H (\d+) bytes \((.*)\) in ([\d.]+) ms '
                      r'\(device [\d.]+, host [\d.]+\)$', re.M)
SUMMARY_RE = re.compile(r'^GPU engine: host mirror \((\w+)\): (\d+) chunk ends, D2H up to (\d+) bytes, '
                        r'chunk-end mean ([\d.]+) ms, max ([\d.]+) ms(.*)$', re.M)
BITMAP_RE = re.compile(r'^GPU engine: host mirror: footprint mode, bitmap (\d+) bytes .* for (\d+) values$', re.M)
MISS_COPIES_RE = re.compile(r'(\d+) whole-field copies after footprint misses')
WARN = 'outside the footprint'
ITER_RE = re.compile(r'Time for (\d+) iterations')

D2H_LIMIT = 64 * 1024
CHUNK_MS_LIMIT = 0.2
BITMAP_LIMIT = 10e6


class Check:
    def __init__(self, name):
        self.name, self.fails = name, []

    def expect(self, cond, what):
        print('  %s %s' % ('ok  ' if cond else 'FAIL', what), flush=True)
        if not cond:
            self.fails.append(what)


def run_cli(xml, run_dir, args, verbose, env_extra=None, extra=()):
    os.makedirs(run_dir)
    env = dict(os.environ)
    env.update(env_extra or {})
    cmd = [args.openems, xml, '--engine=gpu', '--gpu-device=%s' % args.gpu_device, '--verbose=%d' % verbose]
    cmd += list(extra)
    p = subprocess.run(cmd, cwd=run_dir, env=env, capture_output=True, text=True, errors='replace',
                       timeout=args.timeout)
    with open(run_dir + '.log', 'w') as f:
        f.write(p.stdout + p.stderr)
    return p.returncode, p.stdout, p.stderr


def check_d2h(args, work):
    c = Check('d2h')
    xml = os.path.join(work, 'lumped_port_r_R50.xml')
    fdtd, _ = compare.write_model_xml('lumped_port_r', 'R50', xml)
    del fdtd
    nrts = compare.xml_nrts(xml)
    rc, out, err = run_cli(xml, os.path.join(work, 'd2h'), args, 2)
    m = ITER_RE.findall(out)
    c.expect(rc == 0 and m and int(m[-1]) == nrts, 'the run reached NrTS %d (exit %d)' % (nrts, rc))
    chunks = CHUNK_RE.findall(out)
    s = SUMMARY_RE.search(out)
    c.expect(s is not None and s.group(1) == 'footprint', 'footprint mode (summary line)')
    c.expect(len(chunks) > 0 and s is not None and int(s.group(2)) == len(chunks),
             '%d chunk-end lines, summary counts %s' % (len(chunks), s.group(2) if s else '-'))
    sizes = [int(b) for _, b, _, _ in chunks]
    c.expect(all('whole field' not in d for _, _, d, _ in chunks), 'every chunk end gathers (no whole-field copy)')
    c.expect(sizes and max(sizes) <= D2H_LIMIT,
             'per-chunk D2H at most %d bytes (limit %d): %s' % (max(sizes) if sizes else -1, D2H_LIMIT,
                                                               chunks[0][2] if chunks else '-'))
    if chunks:
        ms = sorted(float(x[3]) for x in chunks)
        print('    %d chunk ends, %d..%d bytes each, %.3f ms median, %.3f ms max' % (
            len(chunks), min(sizes), max(sizes), ms[len(ms) // 2], ms[-1]))
    c.expect(WARN not in err, 'no footprint miss')
    return c


def check_late(args, work):
    c = Check('late')
    cw = os.path.join(work, 'late')
    cmd = [sys.executable, os.path.join(HERE, 'compare.py'), '--cmp', 'gpu', '--gpu-device', str(args.gpu_device),
           '--model', 'late_start_dump:pec', '--model', 'late_start_dump:default', '--mirror', 'footprint', 'full',
           '--keep', '--work', cw]
    p = subprocess.run(cmd, capture_output=True, text=True, errors='replace', timeout=args.timeout)
    print('    ' + '\n    '.join(l for l in p.stdout.splitlines() if l.strip().startswith(('IDENTICAL', 'DIFF',
                                                                                          'first', 'ran'))))
    c.expect(p.returncode == 0, 'compare.py: multithreaded, gpu footprint and gpu full identical, PEC and MUR '
             'walls (exit %d)' % p.returncode)
    for case in ('pec', 'default'):
        logs = {}
        for mode in ('footprint', 'full'):
            f = os.path.join(cw, 'late_start_dump', case, 'gpu_gpu_mirror-%s.log' % mode)
            logs[mode] = open(f, errors='replace').read() if os.path.exists(f) else ''
        n = logs['footprint'].count(WARN)
        c.expect(n == 1, '%s: footprint run: %d warning(s) about values outside the footprint (expected 1)'
                 % (case, n))
        m = MISS_COPIES_RE.search(logs['footprint'])
        c.expect(m is not None and int(m.group(1)) >= 1,
                 '%s: footprint run: %s whole-field copies after misses counted' % (case, m.group(1) if m else 'no'))
        for l in logs['footprint'].splitlines():
            if WARN in l or 'host mirror (' in l:
                print('    %s: %s' % (case, l.strip()))
        c.expect(logs['full'] and WARN not in logs['full'], '%s: full run: no footprint warning' % case)
    if c.fails:
        print(p.stdout[-3000:])
    return c


def check_bench(args, work):
    c = Check('bench')
    xml_dir = os.path.join(work, 'bench')
    p = subprocess.run([sys.executable, os.path.join(HERE, 'unit', 'write_model_xml.py'), '--out', xml_dir,
                        '--nrts', str(args.nrts), 'bench_box:%g' % args.mcells],
                       capture_output=True, text=True, errors='replace')
    xml = os.path.join(xml_dir, 'bench_box_%g.xml' % args.mcells)
    c.expect(p.returncode == 0 and os.path.exists(xml), 'bench_box XML written')
    if c.fails:
        print(p.stdout + p.stderr)
        return c
    rc, out, err = run_cli(xml, os.path.join(work, 'bench_run'), args, 1,
                           extra=['--numThreads=%d' % args.threads] if args.threads else [])
    m = ITER_RE.findall(out)
    c.expect(rc == 0 and m and int(m[-1]) == args.nrts, 'the run reached NrTS %d (exit %d)' % (args.nrts, rc))
    cells = re.search(r'Time for \d+ iterations with (\d+) cells', out)
    b = BITMAP_RE.search(out)
    s = SUMMARY_RE.search(out)
    if cells:
        print('    %s cells' % cells.group(1))
    if s:
        print('    ' + s.group(0))
    c.expect(s is not None and s.group(1) == 'footprint', 'footprint mode')
    if s:
        mean, mx = float(s.group(4)), float(s.group(5))
        c.expect(mean < CHUNK_MS_LIMIT, 'chunk-end refresh %.3f ms on average over %s chunk ends (limit %.1f ms; '
                 'max %.3f ms, D2H up to %s bytes)' % (mean, s.group(2), CHUNK_MS_LIMIT, mx, s.group(3)))
    c.expect(b is not None and int(b.group(1)) < BITMAP_LIMIT,
             'bitmap %s bytes for %s values (limit %d)' % (b.group(1) if b else '-', b.group(2) if b else '-',
                                                          BITMAP_LIMIT))
    speed = re.search(r'Speed: ([\d.]+) MCells/s', out)
    if speed:
        print('    speed %s MCells/s' % speed.group(1))
    c.expect(WARN not in err, 'no footprint miss')
    return c


CHECKS = {'d2h': check_d2h, 'late': check_late, 'bench': check_bench}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gpu-device', default='auto', help='GPU (default %(default)s)')
    ap.add_argument('--only', nargs='+', choices=sorted(CHECKS), help='run only these checks')
    ap.add_argument('--mcells', type=float, default=12, help='bench_box size in M cells (default %(default)s)')
    ap.add_argument('--nrts', type=int, default=2000, help='bench_box timesteps (default %(default)s)')
    ap.add_argument('--threads', type=int, default=16,
                    help='operator setup threads for bench_box (default %(default)s; 0 = openEMS default)')
    ap.add_argument('--openems', default=os.environ.get('OPENEMS_BIN', os.path.join(compare.PREFIX, 'bin', 'openEMS')))
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--keep', action='store_true', help='keep the work directory')
    args = ap.parse_args()

    work = tempfile.mkdtemp(prefix='gpu_mirror_')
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
