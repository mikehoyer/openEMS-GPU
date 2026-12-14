#!/usr/bin/env python3
"""Run models from the tests/gpu zoo with a reference and a test engine and
check that the outputs are bitwise identical.

  compare.py --ref multithreaded --cmp basic --all
  compare.py --cmp gpu --gpu-device 1 --model pec_cavity
  compare.py --cmp sse --model lumped_port_r:R25 --inject nrts
  compare.py --list
  compare.py --ref-openems OLD/openEMS --cmp multithreaded --all   (old build vs new)
  compare.py --cmp gpu --gpu-device 1 --model pml_box --nrts 3000   (every run, longer)
  compare.py --cmp gpu --gpu-device 1 --all --mirror footprint full  (both host mirror modes)
  compare.py --cmp gpu --gpu-device 1 --model nf2ff_monopole_fd --fd device host  (both FD dump paths)

Each model case is built once in Python and written to one XML file. Every
engine then runs that same file with the openEMS command line tool (or with
--runner python, through openEMS.Run), each in its own directory. Identical
means:

  - the same set of output files;
  - text files (probes, port and excitation traces) byte-identical, apart
    from the header line carrying the wall-clock time of the run;
  - HDF5 files with the same groups, datasets and attributes, every dataset
    np.array_equal (+0 and -0 compare equal, NaN only equals NaN);
  - any other file byte-identical (VTK files apart from the 'Array 0x...'
    names VTK makes of pointer addresses);
  - the same number of timesteps;
  - the same post-processed results (S-parameters, NF2FF), if the model
    defines them.

The first difference is printed with its file and index. Exit codes:
0 identical, 1 different, 2 a run or setup failed, 3 identical but a model's
physics check failed.
"""

import argparse
import importlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, 'models')
PREFIX = os.path.expanduser('~/opt/openEMS-gpu')

# the zoo, in the order --all runs it
MODELS = ['pec_cavity', 'exc_duplicates', 'pml_box', 'engine_compare_cavity', 'lumped_port_r',
          'lumped_rlc', 'cond_sheet_msl', 'msl_ports', 'mur_exc_face',
          'late_start_dump', 'nf2ff_monopole_fd', 'lossy_cavity', 'drude_box', 'fd_dumps']

# '% ... by openEMS v0.37.0 @Sat Oct  3 01:28:18 2026': the only line of a
# probe or port file that differs between two identical runs
STAMP = re.compile(rb'^%.* by openEMS .*@.*$')

# VTK XML writers name unnamed arrays after their address, 'Array 0x5f0ec5e18f10',
# which differs from run to run
VTK_ARRAY_NAME = re.compile(rb'Array 0x[0-9a-f]+')

EXIT_SAME, EXIT_DIFF, EXIT_ERROR, EXIT_PHYSICS = 0, 1, 2, 3

# openEMS ignores an --engine value it does not know and runs its default,
# so every run's log must show the engine that was asked for.
ENGINE_BANNER = {
    'basic': r'Create FDTD engine$',
    'sse': r'Create FDTD engine \(SSE\)$',
    'sse-compressed': r'Create FDTD engine \(compressed SSE\)$',
    'multithreaded': r'Create FDTD engine \(compressed SSE \+ multi-threading\)$',
    'gpu': r'Create FDTD engine \(GPU',
}

# The SSE and multithreaded engines set FTZ/DAZ in MXCSR themselves
# (tools/denormal.h); the basic engine does not, so it keeps subnormal values
# the others flush and drifts from them in the last bits once a field decays
# that far (pml_box does). Preloaded into a basic run, this puts the basic
# engine under the same MXCSR as the others; --no-basic-ftz turns it off.
FTZ_PRELOAD_C = r'''
#include <xmmintrin.h>
__attribute__((constructor)) static void openems_test_ftz(void)
{
	_mm_setcsr(_mm_getcsr() | 0x8040);
}
'''


class RunError(Exception):
    pass


# ---------------------------------------------------------------- models

# directories added with --model-path, searched before the zoo
EXTRA_MODEL_DIRS = []


def load_model(name):
    for d in [MODEL_DIR] + EXTRA_MODEL_DIRS[::-1]:
        if d not in sys.path:
            sys.path.insert(0, d)
    return importlib.import_module(name)


def model_cases(name):
    return list(getattr(load_model(name), 'CASES', ['default']))


def resolve_selection(args):
    """[(model, case)] from --all / --model NAME[:CASE]."""
    names = list(MODELS) if args.all else []
    for m in args.model or []:
        names.append(m)
    if not names:
        sys.exit('nothing to run: give --all or --model NAME[:CASE] (see --list)')
    sel = []
    for m in names:
        name, _, case = m.partition(':')
        cases = model_cases(name)
        if case:
            if case not in cases:
                sys.exit('%s has no case %r (cases: %s)' % (name, case, ', '.join(cases)))
            sel.append((name, case))
        else:
            sel += [(name, c) for c in cases]
    return sel


# Python's EndCriteria=0 turns the end criterion off, but written to XML it
# reads back as 'not set' and becomes the 1e-6 default (openems.cpp,
# ParseFDTDSetup), so an open model would stop at a wall-clock-dependent step.
# A positive value no energy ratio gets below keeps the step count fixed.
NO_END_CRITERIA = '1e-300'


def write_model_xml(name, case, path, nrts=None):
    """Build the model and write its XML (with NrTS replaced if nrts is
    given). Returns the openEMS object, which owns the CSX that the model's
    ports refer to, and the model's context."""
    mod = load_model(name)
    fdtd, ctx = mod.build(case)
    fdtd.Write2XML(path)
    tree = ET.parse(path)
    fd = tree.getroot().find('FDTD')
    if float(fd.get('endCriteria', '0')) != 0:
        raise RunError('%s:%s: comparison models need EndCriteria=0 (a fixed NrTS)' % (name, case))
    fd.set('endCriteria', NO_END_CRITERIA)
    if nrts:
        fd.set('NumberOfTimesteps', str(nrts))
    if hasattr(mod, 'patch_xml'):
        mod.patch_xml(tree.getroot(), case)
    tree.write(path, encoding='UTF-8', xml_declaration=True)
    return fdtd, ctx


def xml_nrts(path):
    return int(float(ET.parse(path).getroot().find('FDTD').get('NumberOfTimesteps')))


# ------------------------------------------------------------- injection

def inject(xml_in, xml_out, what):
    """Write a perturbed copy of the model: one more timestep, or the first
    material's (x-)permittivity changed in the 7th significant digit."""
    tree = ET.parse(xml_in)
    root = tree.getroot()
    if what == 'nrts':
        fdtd = root.find('FDTD')
        n = int(float(fdtd.get('NumberOfTimesteps')))
        fdtd.set('NumberOfTimesteps', str(n + 1))
        desc = 'NrTS %d -> %d' % (n, n + 1)
    elif what == 'material':
        for mat in root.iter('Material'):
            prop = mat.find('Property')
            if prop is not None and prop.get('Epsilon'):
                eps = [float(v) for v in prop.get('Epsilon').split(',')]
                new = eps[0] * (1 + 1e-6)
                prop.set('Epsilon', ','.join(['%.9e' % new] + ['%.9e' % v for v in eps[1:]]))
                desc = "material '%s' epsilon %.7g -> %.9g" % (mat.get('Name'), eps[0], new)
                break
        else:
            raise RunError('--inject material: the model has no material with a permittivity')
    else:
        raise ValueError(what)
    tree.write(xml_out, encoding='UTF-8', xml_declaration=True)
    return desc


# ------------------------------------------------------------------ runs

def run_engine(xml, run_dir, log, engine, args, env_extra, exe=None, verbose=0):
    """Run one engine on xml in run_dir (with the executable exe, default
    --openems) at openEMS verbose level verbose. Returns (wall seconds,
    timesteps)."""
    os.makedirs(run_dir)
    env = dict(os.environ)
    env.update(env_extra)
    if engine == 'basic' and args.ftz_lib:
        env['LD_PRELOAD'] = ' '.join(x for x in (args.ftz_lib, env.get('LD_PRELOAD')) if x)
    if args.runner == 'cli':
        cmd = [exe or args.openems, xml, '--engine=' + engine]
        if engine == 'multithreaded' and args.threads:
            cmd.append('--numThreads=%d' % args.threads)
        if engine == 'gpu' and args.gpu_device is not None:
            cmd.append('--gpu-device=%s' % args.gpu_device)
        if verbose:
            cmd.append('--verbose=%d' % verbose)
    else:
        cmd = [sys.executable, os.path.abspath(__file__), '_pyrun', xml, run_dir, engine,
               str(args.threads or 0), str(args.gpu_device if args.gpu_device is not None else ''),
               str(verbose)]
    t0 = time.perf_counter()
    with open(log, 'w') as f:
        try:
            p = subprocess.run(cmd, cwd=run_dir, env=env, stdout=f, stderr=subprocess.STDOUT,
                               timeout=args.timeout)
        except subprocess.TimeoutExpired:
            raise RunError('%s: timed out after %d s (log %s)' % (engine, args.timeout, log))
    wall = time.perf_counter() - t0
    out = open(log, errors='replace').read()
    m = re.findall(r'Time for (\d+) iterations', out)
    if p.returncode != 0 or not m:
        tail = '\n'.join(out.splitlines()[-15:])
        raise RunError('%s: exit code %d%s (log %s)\n%s' % (
            engine, p.returncode, '' if m else ', no time loop', log, tail))
    banners = re.findall(r'^Create FDTD engine.*$', out, re.M)
    if engine not in ENGINE_BANNER:
        raise RunError('%s: unknown engine, no banner to check it ran (see ENGINE_BANNER)' % engine)
    if len(banners) != 1 or not re.match(ENGINE_BANNER[engine], banners[0]):
        raise RunError('%s: the log shows %s instead of the %s engine (log %s)' % (
            engine, ' / '.join(repr(b) for b in banners) or 'no engine', engine, log))
    nts = int(m[-1])
    if nts != xml_nrts(xml):
        raise RunError('%s: stopped after %d of %d timesteps (log %s)' % (engine, nts, xml_nrts(xml), log))
    return wall, nts


def pyrun(argv):
    """Child process for --runner python: openEMS.Run on the XML file."""
    xml, run_dir, engine, threads, gpu_device, verbose = argv
    from openEMS import openEMS
    fdtd = openEMS()
    fdtd.ReadFromXML(xml)
    kw = dict(engine=engine)
    if engine == 'multithreaded' and int(threads):
        kw['numThreads'] = int(threads)
    if engine == 'gpu' and gpu_device:
        kw['gpu_device'] = gpu_device    # a str, so that '1' is not taken for True
    if int(verbose):
        kw['verbose'] = int(verbose)
    ec = fdtd.Run(run_dir, **kw)
    return int(ec or 0)


# ------------------------------------------------------------ comparison

class Diff:
    """Collects the differences between two run directories."""

    def __init__(self):
        self.items = []     # (file, message), in the order found
        self.checked = []   # descriptions of what was found identical

    def add(self, fname, msg):
        self.items.append((fname, msg))

    @property
    def same(self):
        return not self.items


def list_files(d):
    out = []
    for root, _, files in os.walk(d):
        for f in files:
            out.append(os.path.relpath(os.path.join(root, f), d))
    return sorted(out)


def is_hdf5(path):
    with open(path, 'rb') as f:
        return f.read(8) == b'\x89HDF\r\n\x1a\n'


def is_text(path):
    with open(path, 'rb') as f:
        head = f.read(4096)
    return b'\0' not in head and head[:1] in (b'%', b'0', b'1', b'2', b'3', b'4', b'5', b'6',
                                             b'7', b'8', b'9', b'-', b'#', b' ', b'\t')


def compare_dirs(ref, cmp, fr, fc, diff):
    """Compare the output files fr (in ref) and fc (in cmp)."""
    for f in sorted(set(fr) ^ set(fc)):
        diff.add(f, 'only in the %s run' % ('reference' if f in fr else 'test'))
    for f in [f for f in fr if f in fc]:
        a, b = os.path.join(ref, f), os.path.join(cmp, f)
        if is_hdf5(a):
            compare_hdf5(f, a, b, diff)
        elif is_text(a):
            compare_text(f, a, b, diff)
        else:
            with open(a, 'rb') as fa, open(b, 'rb') as fb:
                da, db = fa.read(), fb.read()
            if f.endswith(('.vtr', '.vts', '.vtu', '.vtp')):
                da, db = VTK_ARRAY_NAME.sub(b'Array 0x', da), VTK_ARRAY_NAME.sub(b'Array 0x', db)
            if da != db:
                n = next((i for i, (x, y) in enumerate(zip(da, db)) if x != y), min(len(da), len(db)))
                diff.add(f, 'binary files differ at byte %d (sizes %d, %d)' % (n, len(da), len(db)))
            else:
                diff.checked.append('%s: %d bytes' % (f, len(da)))


def compare_text(fname, a, b, diff):
    la = open(a, 'rb').read().split(b'\n')
    lb = open(b, 'rb').read().split(b'\n')
    for i, (x, y) in enumerate(zip(la, lb)):
        if x == y or (STAMP.match(x) and STAMP.match(y)):
            continue
        ta, tb = x.split(), y.split()
        col = next((k for k, (p, q) in enumerate(zip(ta, tb)) if p != q), min(len(ta), len(tb)))
        diff.add(fname, 'line %d, column %d: %s != %s\n      ref: %s\n      cmp: %s' % (
            i + 1, col + 1, _tok(ta, col), _tok(tb, col), _short(x), _short(y)))
        return
    if len(la) != len(lb):
        n = min(len(la), len(lb))
        diff.add(fname, 'line %d: only in the %s run (%d lines vs %d)' % (
            n + 1, 'reference' if len(la) > n else 'test', len(la), len(lb)))
        return
    diff.checked.append('%s: %d lines' % (fname, len(la)))


def _tok(t, k):
    return t[k].decode(errors='replace') if k < len(t) else '<end of line>'


def _short(line, n=110):
    s = line.decode(errors='replace')
    return s if len(s) <= n else s[:n] + '...'


def compare_hdf5(fname, a, b, diff):
    import h5py
    with h5py.File(a, 'r') as fa, h5py.File(b, 'r') as fb:
        na, nb = _h5_items(fa), _h5_items(fb)
        for n in sorted(set(na) ^ set(nb)):
            diff.add(fname, "object '%s' only in the %s run" % (n, 'reference' if n in na else 'test'))
            return
        ndata = 0
        first = None
        bad = 0
        for n in sorted(na):
            oa, ob = fa[n] if n else fa, fb[n] if n else fb
            if na[n] != nb[n]:
                diff.add(fname, "'%s' is a %s vs a %s" % (n, na[n], nb[n]))
                return
            msg = _attrs_differ(oa, ob)
            if msg:
                bad += 1
                first = first or "'%s': %s" % (n or '/', msg)
            if na[n] == 'dataset':
                ndata += 1
                msg = _data_differ(oa, ob)
                if msg:
                    bad += 1
                    first = first or "dataset '%s': %s" % (n, msg)
        if first:
            diff.add(fname, first + ('' if bad == 1 else '\n      (%d objects differ)' % bad))
        else:
            diff.checked.append('%s: %d datasets' % (fname, ndata))


def _h5_items(f):
    import h5py
    items = {'': 'group'}
    f.visititems(lambda n, o: items.__setitem__(n, 'dataset' if isinstance(o, h5py.Dataset) else 'group'))
    return items


def _attrs_differ(oa, ob):
    ka, kb = set(oa.attrs), set(ob.attrs)
    if ka != kb:
        return 'attributes %s vs %s' % (sorted(ka), sorted(kb))
    for k in sorted(ka):
        x, y = np.asarray(oa.attrs[k]), np.asarray(ob.attrs[k])
        if x.shape != y.shape or not _equal(x, y):
            return "attribute '%s': %s != %s" % (k, x, y)
    return None


def _equal(x, y):
    if x.dtype.kind in 'fc' and y.dtype.kind in 'fc':
        return np.array_equal(x, y, equal_nan=True)
    return np.array_equal(x, y)


def _data_differ(da, db):
    if da.shape != db.shape or da.dtype != db.dtype:
        return 'shape/dtype %s %s vs %s %s' % (da.shape, da.dtype, db.shape, db.dtype)
    x, y = da[()], db[()]
    if _equal(x, y):
        return None
    if x.dtype.kind in 'fc':
        ne = ~((x == y) | (np.isnan(x) & np.isnan(y)))
    else:
        ne = x != y
    idx = np.unravel_index(np.argmax(ne), x.shape) if x.shape else ()
    msg = 'index %s: %s != %s; %d of %d values differ' % (
        tuple(int(i) for i in idx), _val(x[idx]), _val(y[idx]), int(ne.sum()), x.size)
    if x.dtype.kind in 'fc':
        wide = np.complex128 if x.dtype.kind == 'c' else np.float64
        with np.errstate(invalid='ignore'):
            d = np.nanmax(np.abs(x.astype(wide) - y.astype(wide)))
            r = np.nanmax(np.abs(x.astype(wide)))
        msg += ', max|diff| %.3g (max|ref| %.3g)' % (d, r)
    return msg


def _val(v):
    k = np.asarray(v).dtype.kind
    return '%.9g' % v if k == 'f' else '(%.9g%+.9gj)' % (v.real, v.imag) if k == 'c' else str(v)


def compare_post(pr, pc, diff):
    for k in sorted(set(pr) | set(pc)):
        if k not in pr or k not in pc:
            diff.add('post', "'%s' missing in one run" % k)
            continue
        x, y = np.asarray(pr[k]), np.asarray(pc[k])
        if x.shape != y.shape or not _equal(x, y):
            msg = "'%s' differs" % k
            if x.shape == y.shape and x.dtype.kind in 'fc' and x.size:
                d = np.abs(x - y)
                i = np.unravel_index(np.nanargmax(d), x.shape) if x.shape else ()
                rel = np.nanmax(d) / max(np.nanmax(np.abs(x)), 1e-300)
                msg += ': max|diff| %.3g at %s, relative to max|ref| %.3g' % (np.nanmax(d), i, rel)
            diff.add('post', msg)
        else:
            diff.checked.append("post '%s'" % k)


# ------------------------------------------------------------------ main

def engine_tag(engine, env):
    return engine + ''.join('_%s-%s' % (k.lower().replace('openems_', ''), os.path.basename(v))
                            for k, v in sorted(env.items()) if k != 'LD_PRELOAD')


def build_ftz_preload(work):
    src = os.path.join(work, 'ftz_preload.c')
    lib = os.path.join(work, 'ftz_preload.so')
    with open(src, 'w') as f:
        f.write(FTZ_PRELOAD_C)
    cc = os.environ.get('CC', 'cc')
    p = subprocess.run([cc, '-O2', '-shared', '-fPIC', '-o', lib, src],
                       capture_output=True, text=True)
    if p.returncode:
        sys.exit('building the FTZ preload for the basic engine failed (use --no-basic-ftz):\n'
                 + p.stderr)
    return lib


def parse_env(items):
    env = {}
    for s in items or []:
        k, sep, v = s.partition('=')
        if not sep:
            sys.exit('--ref-env/--cmp-env need KEY=VALUE, got %r' % s)
        env[k] = v
    return env


def run_case(name, case, args, ref_env, cmps, work):
    """Run one model case with every engine and compare; returns the exit code."""
    mod = load_model(name)
    label = '%s:%s' % (name, case)
    cdir = os.path.join(work, name, case)
    shutil.rmtree(cdir, ignore_errors=True)
    os.makedirs(cdir)
    xml = os.path.join(cdir, 'model.xml')
    fdtd, ctx = write_model_xml(name, case, xml, args.nrts)
    cmp_xml, note = xml, ''
    if args.inject:
        cmp_xml = os.path.join(cdir, 'model_injected.xml')
        note = ' [injected into %s: %s]' % (', '.join(args.cmp), inject(xml, cmp_xml, args.inject))

    if args.nrts:
        note = ' [NrTS %d]%s' % (args.nrts, note)
    print('%s%s' % (label, note), flush=True)
    rtag = engine_tag(args.ref, ref_env)
    if args.ref_openems:
        rtag += '_refbin'
    runs = [(rtag, args.ref, xml, ref_env)]
    for eng, env in cmps:
        tag = engine_tag(eng, env)
        if tag == rtag:
            tag += '_cmp'
        runs.append((tag, eng, cmp_xml, env))

    results = {}
    model_warnings = []
    for tag, eng, x, env in runs:
        rdir = os.path.join(cdir, tag)
        wall, nts = run_engine(x, rdir, rdir + '.log', eng, args, env,
                               args.ref_openems if tag == rtag else None, getattr(mod, 'VERBOSE', 0))
        files = list_files(rdir)     # before post() adds its own files
        if tag == rtag:
            # a primitive openEMS ignores means the model is not what it says
            for line in open(rdir + '.log', errors='replace'):
                if 'Unused primitive' in line:
                    model_warnings.append(line.strip())
        try:
            post = mod.post(rdir, case, ctx) if hasattr(mod, 'post') else {}
            checks = mod.check(post, case) if hasattr(mod, 'check') else []
        except Exception:
            raise RunError('%s: post-processing failed\n%s' % (tag, traceback.format_exc()))
        results[tag] = (rdir, files, nts, post, checks)
        args.walls.append((wall, '%s %s' % (label, tag)))
        print('  ran %-28s %6.1f s  %6d timesteps' % (tag, wall, nts), flush=True)

    code = EXIT_SAME
    rdir, rfiles, rnts, rpost, rchecks = results[rtag]
    for tag, _, _, _ in runs[1:]:
        cdir_, cfiles, cnts, cpost, _ = results[tag]
        diff = Diff()
        compare_dirs(rdir, cdir_, rfiles, cfiles, diff)
        if rnts != cnts:
            diff.add('log', 'timesteps %d (ref) vs %d' % (rnts, cnts))
        compare_post(rpost, cpost, diff)
        if diff.same:
            print('  IDENTICAL  %s == %s: %d files, %s' % (
                tag, rtag, len(rfiles), _summary(diff.checked)))
        else:
            code = EXIT_DIFF
            f, msg = diff.items[0]
            print('  DIFFERENT  %s != %s' % (tag, rtag))
            print('    first difference: %s: %s' % (f, msg))
            others = sorted(set(x[0] for x in diff.items[1:]) - {f})
            if others:
                print('    also differ: %s' % ', '.join(others))
            if args.verbose:
                for f2, m2 in diff.items[1:]:
                    print('    %s: %s' % (f2, m2))

    for w in model_warnings:
        print('  model check FAIL: %s' % w)
        if code == EXIT_SAME:
            code = EXIT_PHYSICS
    for tag in results:
        for cname, ok, detail in results[tag][4]:
            if not ok or args.verbose:
                print('  physics %-22s %s  %s: %s' % (tag, 'ok  ' if ok else 'FAIL', cname, detail))
            if not ok and code == EXIT_SAME:
                code = EXIT_PHYSICS
    del fdtd    # kept alive until here: the ports' CSX belongs to it
    if not args.verbose and all(ok for t in results for _, ok, _ in results[t][4]) \
            and rchecks:
        print('  physics ok: %s' % '; '.join('%s %s' % (c, d) for c, _, d in rchecks))
    return code


def _summary(checked):
    ndata = sum(int(m.group(1)) for c in checked for m in [re.search(r': (\d+) datasets', c)] if m)
    nh5 = sum(1 for c in checked if c.endswith(' datasets'))
    npost = sum(1 for c in checked if c.startswith("post '"))
    s = '%d HDF5 datasets in %d files' % (ndata, nh5)
    if npost:
        s += ', %d post-processed results' % npost
    return s


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '_pyrun':
        return pyrun(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ref', default='multithreaded', help='reference engine (default %(default)s)')
    ap.add_argument('--cmp', nargs='+', default=[], help='engine(s) to compare against --ref')
    ap.add_argument('--model', action='append', metavar='NAME[:CASE]',
                    help='model to run, all its cases unless one is named; repeatable')
    ap.add_argument('--all', action='store_true', help='every model in the zoo')
    ap.add_argument('--model-path', action='append', metavar='DIR', default=[],
                    help='also look for --model modules in DIR (for models outside the zoo, '
                         'e.g. an adapter for a user\'s script); repeatable')
    ap.add_argument('--list', action='store_true', help='list the models and their cases')
    ap.add_argument('--threads', type=int, default=8,
                    help='threads for the multithreaded engine (default %(default)s; '
                         '0 = openEMS default, which ramps up slowly)')
    ap.add_argument('--gpu-device', help='passed as --gpu-device to the gpu engine')
    ap.add_argument('--ref-env', action='append', metavar='KEY=VALUE',
                    help='environment for the reference run; repeatable')
    ap.add_argument('--cmp-env', action='append', metavar='KEY=VALUE',
                    help='environment for the test run(s); repeatable')
    ap.add_argument('--mirror', nargs='+', choices=['footprint', 'full'],
                    help='run each gpu engine of --cmp once per host mirror mode '
                         '(OPENEMS_GPU_MIRROR); default: the engine\'s own default, footprint')
    ap.add_argument('--fd', nargs='+', choices=['device', 'host'],
                    help='run each gpu engine of --cmp once per frequency-domain dump path '
                         '(OPENEMS_GPU_FD); default: the engine\'s own default, device')
    ap.add_argument('--inject', choices=['nrts', 'material'],
                    help='perturb the test runs (one more timestep, or the first material\'s '
                         'permittivity); the comparison must then fail')
    ap.add_argument('--nrts', type=int, metavar='N',
                    help="run every model for N timesteps instead of its own NrTS (all engines)")
    ap.add_argument('--no-basic-ftz', dest='basic_ftz', action='store_false',
                    help='run the basic engine without FTZ/DAZ (see FTZ_PRELOAD_C); right for '
                         'an ENABLE_FLUSH_TO_ZERO=OFF build')
    ap.add_argument('--runner', choices=['cli', 'python'], default='cli',
                    help='run the openEMS executable (default), or openEMS.Run in a child process')
    ap.add_argument('--openems', default=os.environ.get('OPENEMS_BIN', os.path.join(PREFIX, 'bin', 'openEMS')),
                    help='openEMS executable (default %(default)s)')
    ap.add_argument('--ref-openems', metavar='EXE',
                    help='run the reference with this openEMS executable instead of --openems, '
                         'e.g. a build of an earlier revision (CLI runner only)')
    ap.add_argument('--work', help='work directory (default: a new temporary one)')
    ap.add_argument('--keep', action='store_true', help='keep the run directories even if identical')
    ap.add_argument('--timeout', type=int, default=900, help='seconds per run (default %(default)s)')
    ap.add_argument('-v', '--verbose', action='store_true', help='print every difference and check')
    args = ap.parse_args()
    EXTRA_MODEL_DIRS.extend(os.path.abspath(d) for d in args.model_path)

    if args.list:
        for name in MODELS:
            mod = load_model(name)
            doc = (mod.__doc__ or '').strip().split('\n')[0]
            print('%-22s %-28s %s' % (name, ','.join(model_cases(name)), doc))
        return EXIT_SAME
    if not args.cmp:
        ap.error('--cmp is required')
    sel = resolve_selection(args)
    ref_env = parse_env(args.ref_env)
    cmps = []   # (engine, environment) of each test run
    for eng in args.cmp:
        env = parse_env(args.cmp_env)
        if eng == 'gpu' and (args.mirror or args.fd):
            for mode in args.mirror or [None]:
                for fd in args.fd or [None]:
                    e = dict(env)
                    if mode:
                        e['OPENEMS_GPU_MIRROR'] = mode
                    if fd:
                        e['OPENEMS_GPU_FD'] = fd
                    cmps.append((eng, e))
        else:
            cmps.append((eng, env))
    if args.runner == 'cli' and not os.access(args.openems, os.X_OK):
        sys.exit('openEMS executable not found: %s (use --openems)' % args.openems)
    if args.ref_openems and (args.runner != 'cli' or not os.access(args.ref_openems, os.X_OK)):
        sys.exit('--ref-openems needs the CLI runner and an executable: %s' % args.ref_openems)

    work = args.work or tempfile.mkdtemp(prefix='gpu_compare_')
    os.makedirs(work, exist_ok=True)
    args.ftz_lib = None
    if args.basic_ftz and 'basic' in [args.ref] + args.cmp:
        args.ftz_lib = build_ftz_preload(work)
    print('ref %s, cmp %s, %d model case(s), work dir %s' % (
        engine_tag(args.ref, ref_env), ', '.join(engine_tag(e, v) for e, v in cmps),
        len(sel), work), flush=True)
    if args.ftz_lib:
        print('basic engine runs with FTZ/DAZ set, like the sse and multithreaded engines '
              '(--no-basic-ftz to turn off)', flush=True)

    codes = {}
    args.walls = []
    for name, case in sel:
        try:
            codes[(name, case)] = run_case(name, case, args, ref_env, cmps, work)
        except RunError as e:
            print('%s:%s ERROR %s' % (name, case, e), flush=True)
            codes[(name, case)] = EXIT_ERROR
        if codes[(name, case)] == EXIT_SAME and not args.keep:
            shutil.rmtree(os.path.join(work, name, case), ignore_errors=True)

    worst = next((c for c in (EXIT_ERROR, EXIT_DIFF, EXIT_PHYSICS) if c in codes.values()), EXIT_SAME)
    print()
    for label, code in (('identical', EXIT_SAME), ('DIFFERENT', EXIT_DIFF),
                        ('physics check failed', EXIT_PHYSICS), ('ERROR', EXIT_ERROR)):
        hits = ['%s:%s' % k for k, c in codes.items() if c == code]
        if hits:
            print('%-21s %d: %s' % (label, len(hits), ' '.join(hits)))
    if args.walls:
        print('%-21s %.1f s (%s)' % ('slowest run', *max(args.walls)))
    if worst == EXIT_SAME and not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    else:
        print('run directories kept in %s' % work)
    return worst


if __name__ == '__main__':
    sys.exit(main())
