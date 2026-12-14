#!/usr/bin/env python3
"""User-scale validation of the GPU engine (G14, validation rung V8): a
10-12 M-cell PCB model, multithreaded engine (reference) against the GPU
engine, with the openEMS command line tool on the XML the model writes.

  bitwise  NrTS --nrts-short (3000), end criteria off: every output file
           (probes, port traces, HDF5 dumps incl. the NF2FF faces), the
           timestep count and the model's post-processed results (S, Z,
           probe spectra, NF2FF) identical, as compare.py defines it.
  long     the same at NrTS --nrts-long (100000). Pass: identical. If not,
           the largest |delta S| over the model's S-parameters is printed
           and the check reports TOLERANCE when it is <= 1e-4 (the plan's
           fallback, which needs a documented cause) and FAIL otherwise.
  endcrit  --exact-endcriteria with the model's END_CRITERIA (or
           --end-criteria), NrTS 1000000: both engines must reach the end
           criterion, and the GPU's stop step must be within one
           end-criteria interval (the excitation's Nyquist number) of the
           multithreaded engine's. When the two stop at the same step, the
           outputs are compared too (reported, not required).
  perf     GPU only, NrTS --nrts-perf (20000), --verbose=1: the time-loop
           speed must be >= --min-gcells (4.5 Gcell/s) and the device memory
           <= 1.5 GB + 13 MB per frequency-domain frequency of the model.
           Device memory is measured two ways: the rise of the card's
           used memory while the run is up (amdgpu: mem_info_vram_used in
           sysfs; NVIDIA: memory.used from nvidia-smi), which includes the
           GPU runtime's own allocations, and the engine's own account (its
           'device memory' line plus the FD dumps' lines). The check uses
           the card's number.

Every check also prints the model's own physics checks (check()) for
both runs; they do not decide pass or fail, the engine comparison does.

The models are compare.py model modules (build/post/check). Default: the
zoo's user_pcb_12M; --model-path adds directories for models outside the
zoo, such as an adapter for a user's own script.

Reference runs are cached in --ref-cache (keyed by the XML without its
display colours, the engine, the thread count and the executable), so the
hour-long CPU runs can be reused while the GPU side is iterated. --ref-openems/--ref-lib run the
reference with a snapshot of the executable and library.

  test_user_scale.py [--model NAME[:CASE] ...] [--model-path DIR] [--gpu-device N]
                     [--only bitwise long endcrit perf] [--threads N] [--ref-cache DIR]
                     [--work DIR] [--keep] [--json FILE]

Exit 0 when every check that ran passed, 1 on a failure, 3 when 'long' is
only within the fallback tolerance. Run it with the prefix's venv python
from outside python/.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare  # noqa: E402

END_RE = re.compile(r'end-criteria of -([\d.]+)dB reached after (\d+) timesteps \(-([\d.]+)dB\)')
INTERVAL_RE = re.compile(r'Exact-endcriteria: evaluating the end criteria every (\d+) timestep')
ITER_RE = re.compile(r'Time for (\d+) iterations with (\S+) cells : (\S+) sec')
SPEED_RE = re.compile(r'^Speed: ([\d.]+) MCells/s', re.M)
DEVMEM_RE = re.compile(r'GPU engine: device memory: ([\d.]+) MiB held by the engine')
FDMEM_RE = re.compile(r"GPU engine: FD dump '[^']+': device accumulation, .*, ([\d.]+) MiB$", re.M)
PCI_RE = re.compile(r'Create FDTD engine \(GPU: .*, pci ([0-9a-f:.]+),')
S_TOL = 1e-4
VRAM_BASE, VRAM_PER_FREQ = 1.5e9, 13e6


class Failed(Exception):
    pass


def xml_for(name, case, path, nrts, end=None):
    """Model XML with a fixed NrTS (end criteria off, as compare.py writes
    it) or, with end, that end criterion."""
    fdtd, ctx = compare.write_model_xml(name, case, path, nrts)
    if end is not None:
        tree = ET.parse(path)
        tree.getroot().find('FDTD').set('endCriteria', repr(float(end)))
        tree.write(path, encoding='UTF-8', xml_declaration=True)
    return fdtd, ctx


def fd_frequencies(path):
    """Largest number of frequencies of any frequency-domain dump."""
    n = 0
    for el in ET.parse(path).getroot().iter('FD_Samples'):
        n = max(n, len([v for v in (el.text or '').split(',') if v.strip()]))
    return n


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# CSXCAD gives each property a random display colour, so two builds of the
# same model differ there; the reference cache ignores it
COLOR_RE = re.compile(rb'<(?:Fill|Edge)Color [^>]*/>')


def model_sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(COLOR_RE.sub(b'', f.read())).hexdigest()


def ref_env(args):
    if not args.ref_lib:
        return {}
    return {'LD_LIBRARY_PATH': ':'.join(x for x in (args.ref_lib, os.environ.get('LD_LIBRARY_PATH')) if x)}


def cached(args, label, xml, engine, run_fn):
    """Run run_fn(run_dir, log) -> dict once per (XML, engine, threads,
    executable) and keep the run directory in --ref-cache."""
    exe = args.ref_openems or args.openems
    key = hashlib.sha256(('%s|%s|%s|%s|%s' % (model_sha(xml), engine, args.threads, sha(exe),
                                               args.ref_lib or '')).encode()).hexdigest()[:12]
    d = os.path.join(args.ref_cache, '%s_%s_%s' % (label, engine, key))
    meta = os.path.join(d, 'done.json')
    if os.path.exists(meta):
        with open(meta) as f:
            info = json.load(f)
        print('  reusing the cached %s run %s (%.0f s when made)' % (engine, d, info.get('wall', 0)), flush=True)
        return info
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    info = run_fn(os.path.join(d, 'run'), os.path.join(d, 'run.log'))
    info['run_dir'], info['log'] = os.path.join(d, 'run'), os.path.join(d, 'run.log')
    with open(meta, 'w') as f:
        json.dump(info, f)
    return info


def fixed_run(args, xml, engine, ref, verbose=0):
    """A fixed-NrTS run through compare.run_engine (banner and step checks)."""
    def fn(run_dir, log):
        wall, nts = compare.run_engine(xml, run_dir, log, engine, args, ref_env(args) if ref else {},
                                       (args.ref_openems if ref else None), verbose)
        out = open(log, errors='replace').read()
        return {'wall': wall, 'nts': nts, 'files': compare.list_files(run_dir), 'speed': _speed(out)}
    return fn


def _speed(out):
    m = SPEED_RE.findall(out)
    return float(m[-1]) if m else None


def compare_runs(mod, case, ctx, ref, cmp):
    diff = compare.Diff()
    compare.compare_dirs(ref['run_dir'], cmp['run_dir'], ref['files'], cmp['files'], diff)
    if ref['nts'] != cmp['nts']:
        diff.add('log', 'timesteps %d (ref) vs %d' % (ref['nts'], cmp['nts']))
    pr = mod.post(ref['run_dir'], case, ctx) if hasattr(mod, 'post') else {}
    pc = mod.post(cmp['run_dir'], case, ctx) if hasattr(mod, 'post') else {}
    compare.compare_post(pr, pc, diff)
    return diff, pr, pc


def report_diff(diff):
    if diff.same:
        print('  IDENTICAL  %d files, %s' % (len([c for c in diff.checked if not c.startswith("post '")]),
                                              compare._summary(diff.checked)), flush=True)
    else:
        f, msg = diff.items[0]
        print('  DIFFERENT  first difference: %s: %s' % (f, msg), flush=True)
        others = sorted(set(x[0] for x in diff.items[1:]) - {f})
        if others:
            print('    also differ: %s' % ', '.join(others))


def physics(mod, case, post, tag):
    for cname, ok, detail in (mod.check(post, case) if hasattr(mod, 'check') else []):
        print('  physics %-14s %s  %s: %s' % (tag, 'ok  ' if ok else 'FAIL', cname, detail), flush=True)


def check_fixed(args, work, name, case, nrts, label):
    mod = compare.load_model(name)
    d = os.path.join(work, '%s_%s_%s' % (name, case, label))
    os.makedirs(d, exist_ok=True)
    xml = os.path.join(d, 'model.xml')
    fdtd, ctx = xml_for(name, case, xml, nrts)
    ref = cached(args, '%s_%s_%s' % (name, case, label), xml, 'multithreaded',
                 fixed_run(args, xml, 'multithreaded', True, getattr(mod, 'VERBOSE', 0)))
    print('  multithreaded  %6d timesteps  %8.1f s  %s MC/s' % (ref['nts'], ref['wall'], ref['speed']), flush=True)
    gdir = os.path.join(d, 'gpu')
    shutil.rmtree(gdir, ignore_errors=True)
    g = fixed_run(args, xml, 'gpu', False, getattr(mod, 'VERBOSE', 0))(gdir, gdir + '.log')
    g['run_dir'], g['log'] = gdir, gdir + '.log'
    print('  gpu            %6d timesteps  %8.1f s  %s MC/s' % (g['nts'], g['wall'], g['speed']), flush=True)
    diff, pr, pc = compare_runs(mod, case, ctx, ref, g)
    report_diff(diff)
    physics(mod, case, pr, 'multithreaded')
    physics(mod, case, pc, 'gpu')
    res = {'nts': nrts, 'identical': diff.same, 'ref_wall_s': ref['wall'], 'gpu_wall_s': g['wall'],
           'ref_mcells': ref['speed'], 'gpu_mcells': g['speed']}
    if not diff.same:
        ds = [float(np.nanmax(np.abs(np.asarray(pc[k]) - np.asarray(pr[k]))))
              for k in pr if k.startswith('S') and k in pc and np.shape(pr[k]) == np.shape(pc[k])]
        res['max_dS'] = max(ds) if ds else None
        print('  max |delta S| %s' % ('%.3g' % res['max_dS'] if ds else 'n/a (no S-parameters)'), flush=True)
    del fdtd
    return res


def check_bitwise(args, work, name, case):
    res = check_fixed(args, work, name, case, args.nrts_short, 'bitwise')
    if not res['identical']:
        raise Failed('not bitwise at %d steps' % args.nrts_short, res)
    return 'bitwise at %d timesteps' % args.nrts_short, res


def check_long(args, work, name, case):
    res = check_fixed(args, work, name, case, args.nrts_long, 'long')
    if res['identical']:
        return 'bitwise at %d timesteps (S-parameters and every output file)' % args.nrts_long, res
    if res.get('max_dS') is not None and res['max_dS'] <= S_TOL:
        res['tolerance'] = True
        return 'NOT bitwise; max |delta S| %.3g <= %g (needs a documented cause)' % (res['max_dS'], S_TOL), res
    raise Failed('not bitwise at %d steps, max |delta S| %s' % (args.nrts_long, res.get('max_dS')), res)


def endcrit_run(args, xml, engine, ref):
    def fn(run_dir, log):
        os.makedirs(run_dir)
        env = dict(os.environ)
        if ref:
            env.update(ref_env(args))
        cmd = [(args.ref_openems if ref and args.ref_openems else args.openems), xml, '--engine=' + engine,
               '--exact-endcriteria']
        if engine == 'multithreaded' and args.threads:
            cmd.append('--numThreads=%d' % args.threads)
        if engine == 'gpu' and args.gpu_device is not None:
            cmd.append('--gpu-device=%s' % args.gpu_device)
        t0 = time.perf_counter()
        with open(log, 'w') as f:
            p = subprocess.run(cmd, cwd=run_dir, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=args.timeout)
        wall = time.perf_counter() - t0
        out = open(log, errors='replace').read()
        banners = re.findall(r'^Create FDTD engine.*$', out, re.M)
        if p.returncode or len(banners) != 1 or not re.match(compare.ENGINE_BANNER[engine], banners[0]):
            raise Failed('%s: exit %d, banner %r (%s)' % (engine, p.returncode, banners, log))
        m, iv = END_RE.search(out), INTERVAL_RE.search(out)
        if not m or not iv:
            raise Failed('%s: no end-criteria/exact-endcriteria line (%s)' % (engine, log))
        return {'wall': wall, 'stop': int(m.group(2)), 'db': float(m.group(3)), 'interval': int(iv.group(1)),
                'nts': int(m.group(2)), 'files': compare.list_files(run_dir), 'speed': _speed(out)}
    return fn


def check_endcrit(args, work, name, case):
    mod = compare.load_model(name)
    end = args.end_criteria if args.end_criteria is not None else getattr(mod, 'END_CRITERIA', 1e-5)
    d = os.path.join(work, '%s_%s_endcrit' % (name, case))
    os.makedirs(d, exist_ok=True)
    xml = os.path.join(d, 'model.xml')
    fdtd, ctx = xml_for(name, case, xml, args.nrts_endcrit, end)
    ref = cached(args, '%s_%s_endcrit' % (name, case), xml, 'multithreaded', endcrit_run(args, xml, 'multithreaded', True))
    gdir = os.path.join(d, 'gpu')
    shutil.rmtree(gdir, ignore_errors=True)
    g = endcrit_run(args, xml, 'gpu', False)(gdir, gdir + '.log')
    g['run_dir'] = gdir
    for tag, r in (('multithreaded', ref), ('gpu', g)):
        print('  %-14s stopped at timestep %7d (-%.2f dB), end criteria every %d timesteps, %.1f s'
              % (tag, r['stop'], r['db'], r['interval'], r['wall']), flush=True)
    res = {'end_criteria': end, 'ref_stop': ref['stop'], 'gpu_stop': g['stop'], 'interval': g['interval'],
           'ref_db': ref['db'], 'gpu_db': g['db'], 'ref_wall_s': ref['wall'], 'gpu_wall_s': g['wall']}
    if ref['interval'] != g['interval']:
        raise Failed('different end-criteria intervals %d vs %d' % (ref['interval'], g['interval']), res)
    if g['stop'] >= args.nrts_endcrit or ref['stop'] >= args.nrts_endcrit:
        raise Failed('a run hit NrTS', res)
    if g['stop'] == ref['stop']:
        diff, _, _ = compare_runs(mod, case, ctx, ref, g)
        report_diff(diff)
        res['identical'] = diff.same
    del fdtd
    if abs(g['stop'] - ref['stop']) > g['interval']:
        raise Failed('GPU stopped at %d, multithreaded at %d: more than one interval (%d) apart'
                     % (g['stop'], ref['stop'], g['interval']), res)
    return 'GPU stop %d, multithreaded %d (|diff| %d <= interval %d), -%g dB' % (
        g['stop'], ref['stop'], abs(g['stop'] - ref['stop']), g['interval'], 10 * np.log10(1 / end)), res


def vram_used_nvidia():
    # memory.used in MiB per card, keyed like the engine's 'pci' field
    # (nvidia-smi writes the domain with 8 digits: 00000000:01:00.0).
    try:
        p = subprocess.run(['nvidia-smi', '--query-gpu=pci.bus_id,memory.used', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    out = {}
    for line in p.stdout.splitlines():
        try:
            bus, used = [x.strip() for x in line.split(',')]
            dom, rest = bus.lower().split(':', 1)
            out['%04x:%s' % (int(dom, 16), rest)] = int(used) * 1048576
        except ValueError:
            pass
    return out


def vram_used():
    out = {}
    for card in sorted(os.listdir('/sys/class/drm')):
        p = os.path.join('/sys/class/drm', card, 'device')
        if not re.match(r'card\d+$', card) or not os.path.exists(os.path.join(p, 'mem_info_vram_used')):
            continue
        try:
            slot = [l.split('=', 1)[1] for l in open(os.path.join(p, 'uevent')).read().split()
                    if l.startswith('PCI_SLOT_NAME=')][0]
            out[slot.lower()] = int(open(os.path.join(p, 'mem_info_vram_used')).read())
        except (OSError, IndexError, ValueError):
            pass
    if shutil.which('nvidia-smi'):
        out.update(vram_used_nvidia())
    return out


def check_perf(args, work, name, case):
    d = os.path.join(work, '%s_%s_perf' % (name, case))
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    xml = os.path.join(d, 'model.xml')
    fdtd, ctx = xml_for(name, case, xml, args.nrts_perf)
    del fdtd
    nf = fd_frequencies(xml)
    base = [vram_used() for _ in range(5)]
    base = {k: min(b[k] for b in base if k in b) for k in base[0]}
    peak = dict(base)
    rdir = os.path.join(d, 'gpu')
    os.makedirs(rdir)
    cmd = [args.openems, xml, '--engine=gpu', '--verbose=1']
    if args.gpu_device is not None:
        cmd.append('--gpu-device=%s' % args.gpu_device)
    log = rdir + '.log'
    with open(log, 'w') as f:
        p = subprocess.Popen(cmd, cwd=rdir, stdout=f, stderr=subprocess.STDOUT)
        while p.poll() is None:
            for k, v in vram_used().items():
                peak[k] = max(peak.get(k, 0), v)
            time.sleep(0.05)
    out = open(log, errors='replace').read()
    it = ITER_RE.findall(out)
    if p.returncode or not it or int(it[-1][0]) != args.nrts_perf:
        raise Failed('the GPU run failed or stopped early (exit %d, %s)' % (p.returncode, log))
    pci = PCI_RE.search(out).group(1).lower()
    speed = _speed(out)
    if pci not in base or pci not in peak:
        raise Failed('cannot read the used memory of card %s (neither amdgpu sysfs nor nvidia-smi has it: %s)'
                     % (pci, sorted(base) or 'no cards'))
    rise = peak[pci] - base[pci]
    eng = float(DEVMEM_RE.search(out).group(1)) * 1048576 if DEVMEM_RE.search(out) else None
    fdb = sum(float(x) for x in FDMEM_RE.findall(out)) * 1048576
    limit = VRAM_BASE + VRAM_PER_FREQ * nf
    cells = float(it[-1][1])
    res = {'cells': cells, 'nts': args.nrts_perf, 'loop_s': float(it[-1][2]), 'gcells': speed / 1e3,
           'vram_rise_bytes': rise, 'engine_bytes': eng, 'fd_bytes': fdb, 'fd_freqs': nf, 'vram_limit_bytes': limit,
           'pci': pci}
    for l in out.splitlines():
        if l.startswith(('GPU engine: device memory', 'GPU engine: UPML', 'GPU engine: host mirror (')):
            print('    ' + l)
    print('  %.0f cells, %d timesteps in %.2f s: %.3f Gcell/s (limit %.1f)' % (
        cells, args.nrts_perf, res['loop_s'], speed / 1e3, args.min_gcells), flush=True)
    print('  device memory: card %s rose by %.1f MB during the run (GPU runtime included); engine %.1f MB + '
          'FD dumps %.1f MB = %.1f MB; limit 1.5 GB + 13 MB x %d frequencies = %.1f MB' % (
              pci, rise / 1e6, (eng or 0) / 1e6, fdb / 1e6, ((eng or 0) + fdb) / 1e6, nf, limit / 1e6), flush=True)
    bad = []
    if speed / 1e3 < args.min_gcells:
        bad.append('%.3f Gcell/s < %.1f' % (speed / 1e3, args.min_gcells))
    if rise > limit:
        bad.append('device memory %.1f MB > %.1f MB' % (rise / 1e6, limit / 1e6))
    if bad:
        raise Failed('; '.join(bad), res)
    return '%.3f Gcell/s, %.1f MB device memory (limit %.1f MB)' % (speed / 1e3, rise / 1e6, limit / 1e6), res


CHECKS = [('bitwise', check_bitwise), ('long', check_long), ('endcrit', check_endcrit), ('perf', check_perf)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', action='append', metavar='NAME[:CASE]', help='model (default user_pcb_12M)')
    ap.add_argument('--model-path', action='append', default=[], metavar='DIR',
                    help='also look for models in DIR; repeatable')
    ap.add_argument('--only', nargs='+', choices=[n for n, _ in CHECKS])
    ap.add_argument('--gpu-device', default='auto')
    ap.add_argument('--threads', type=int, default=24, help='multithreaded engine threads (default %(default)s)')
    ap.add_argument('--nrts-short', type=int, default=3000)
    ap.add_argument('--nrts-long', type=int, default=100000)
    ap.add_argument('--nrts-endcrit', type=int, default=1000000)
    ap.add_argument('--nrts-perf', type=int, default=20000)
    ap.add_argument('--end-criteria', type=float, help="default: the model's END_CRITERIA, else 1e-5")
    ap.add_argument('--min-gcells', type=float, default=4.5)
    ap.add_argument('--openems', default=os.environ.get('OPENEMS_BIN', os.path.join(compare.PREFIX, 'bin', 'openEMS')))
    ap.add_argument('--ref-openems', metavar='EXE', help='run the reference with this executable')
    ap.add_argument('--ref-lib', metavar='DIR', help='LD_LIBRARY_PATH entry for the reference runs '
                    '(a snapshot of libopenEMS)')
    ap.add_argument('--ref-cache', help='directory of cached reference runs (default: in --work)')
    ap.add_argument('--work', help='work directory (default: a new temporary one)')
    ap.add_argument('--timeout', type=int, default=4 * 3600, help='seconds per run (default %(default)s)')
    ap.add_argument('--json', help='append one JSON line per model with the results')
    ap.add_argument('--keep', action='store_true')
    args = ap.parse_args()
    compare.EXTRA_MODEL_DIRS.extend(os.path.abspath(p) for p in args.model_path)
    args.runner, args.ftz_lib = 'cli', None

    work = args.work or tempfile.mkdtemp(prefix='gpu_user_scale_')
    os.makedirs(work, exist_ok=True)
    args.ref_cache = args.ref_cache or os.path.join(work, 'ref_cache')
    os.makedirs(args.ref_cache, exist_ok=True)
    print('work dir %s, reference cache %s' % (work, args.ref_cache), flush=True)
    fails = tol_any = False
    for spec in args.model or ['user_pcb_12M']:
        name, _, case = spec.partition(':')
        case = case or compare.model_cases(name)[0]
        results = {'model': '%s:%s' % (name, case), 'date': time.strftime('%Y-%m-%dT%H:%M:%S')}
        for cname, fn in CHECKS:
            if args.only and cname not in args.only:
                continue
            print('%s:%s %s:' % (name, case, cname), flush=True)
            try:
                msg, res = fn(args, work, name, case)
                tol = res.get('tolerance')
                print('  %s  %s' % ('TOLERANCE' if tol else 'PASS', msg), flush=True)
                res['status'] = 'tolerance' if tol else 'pass'
                tol_any = tol_any or bool(tol)
            except (Failed, compare.RunError, subprocess.TimeoutExpired) as e:
                res = e.args[1] if isinstance(e, Failed) and len(e.args) > 1 else {}
                print('  FAIL  %s' % (e.args[0] if e.args else e), flush=True)
                res['status'] = 'fail'
                fails = True
            except Exception:     # a model's post() or check(): report, go on
                res = {}
                print('  FAIL  %s' % traceback.format_exc(), flush=True)
                res['status'] = 'fail'
                fails = True
            results[cname] = res
        if args.json:
            with open(args.json, 'a') as f:
                f.write(json.dumps(results) + '\n')
    worst = 1 if fails else 3 if tol_any else 0
    if worst or args.keep:
        print('work dir kept: %s' % work)
    else:
        shutil.rmtree(work, ignore_errors=True)
    print('FAIL' if worst == 1 else 'TOLERANCE' if worst == 3 else 'PASS')
    return worst


if __name__ == '__main__':
    sys.exit(main())
