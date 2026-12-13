#!/usr/bin/env python3
"""Checks of how the GPU engine is selected and how it fails, through the
Python binding (each check in a child process, so a crash is a failure and
not the end of the run).

  cpu_only    a CPU-only libopenEMS (--cpu-lib DIR, an ENABLE_GPU=OFF build
              directory, loaded through LD_LIBRARY_PATH): Run(engine='gpu')
              raises ValueError naming ENABLE_GPU; the CLI there rejects
              --engine=gpu too
  cylindrical python/Tests/Cylindrical_Cavity.py with engine='gpu': Run returns
              4, stderr names cylindrical coordinates, the interpreter carries on
  tfsf        python/Tests/PlaneWave_TFSF.py with engine='gpu': runs on the GPU
              and the interpreter carries on
  gpu_run     a model with probes and an NF2FF FD box, engine='gpu',
              gpu_device as an int: one 'Create FDTD engine (GPU' banner
              naming the device; with a device error injected at timestep
              200 (OPENEMS_GPU_FAULT) RunFDTD stops with an error there
              (IterateTS false) and PostProcess still writes the FD data;
              the interpreter carries on
  fault       pec_cavity with OPENEMS_GPU_FAULT=1 (a device error injected at
              timestep 100): RunFDTD stops there with an error line, Run
              returns, the dumps hold timesteps up to 100 and another process
              can open them (they are closed); a second Run in the same
              interpreter, without the fault, completes all 2000 timesteps
  upml_order  pml_box with OPENEMS_GPU_FAULT=priority:P, which gives every
              extension but the UPML priority P: above the UPML's 1e6 the
              setup is refused (Run and the CLI return 4, naming the
              extension that outranks the UPML); at 1e6 (a tie the sort
              resolves in the UPML's favour) and below it the run completes
              with the same probe values as without the hook
  debye       python/Tests/Debye_Substrate.py (with float shim) with
              engine='gpu': runs on the GPU and the interpreter carries on
  mu_dispersive
              a Lorentz/Drude slab with a magnetic dispersion (mue_plasma:
              together with eps_plasma, alone, and only in the second of two
              orders) and the electric-only control: every case runs 100
              timesteps on the GPU and matches the multithreaded CPU probe
              files bit-for-bit; the CLI exits 0 on mu_double.xml
  coeff_env   pml_box (CLI, 50 timesteps, --verbose=1) under the tuning
              variables: OPENEMS_GPU_COEFF unset, =compressed and =arrays log
              the coefficient form and give identical probes and dumps (as
              compare.py compares them);
              OPENEMS_GPU_CORE_LAUNCH=64x2 is logged as the launch shape and
              changes nothing else; an invalid OPENEMS_GPU_CORE_LAUNCH is
              ignored with a note; OPENEMS_GPU_COEFF=bogus refuses the setup
              (exit 4) naming the variable

  test_engine_select.py [--cpu-lib DIR] [--gpu-device N] [--only NAME...]

Exit 0 when every check that ran passed. Run it with the prefix's venv python
from outside python/.
"""

import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CYL_SCRIPT = os.path.join(REPO, 'python', 'Tests', 'Cylindrical_Cavity.py')
TFSF_SCRIPT = os.path.join(REPO, 'python', 'Tests', 'PlaneWave_TFSF.py')
DEBYE_SCRIPT = os.path.join(REPO, 'python', 'Tests', 'Debye_Substrate.py')

# Installed in a child before the script under test imports openEMS: every
# Run() gets the engine options, and the first one ends the script after
# reporting what Run returned (the script's own post-processing needs results).
PATCH = textwrap.dedent('''
    import os, sys
    import openEMS as _pkg
    _Base = _pkg.openEMS
    class _GPUopenEMS(_Base):
        def Run(self, sim_path, *a, **kw):
            kw.update(ENGINE_KW)
            ec = _Base.Run(self, sim_path, *a, **kw)
            sys.stdout.flush()
            print('RUN_RETURNED=%r' % (ec,), flush=True)
            raise SystemExit(0)
    _pkg.openEMS = _GPUopenEMS
''')


class Check:
    def __init__(self, name):
        self.name, self.fails = name, []

    def expect(self, cond, what):
        print('  %s %s' % ('ok  ' if cond else 'FAIL', what))
        if not cond:
            self.fails.append(what)


def run_child(code, env_extra=None, cwd=None, timeout=600):
    env = dict(os.environ)
    env.pop('VIRTUAL_ENV', None)
    env['MPLBACKEND'] = 'Agg'
    env['PYTHONUNBUFFERED'] = '1'
    env.update(env_extra or {})
    p = subprocess.run([sys.executable, '-c', code], cwd=cwd, env=env, capture_output=True,
                       text=True, errors='replace', timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def show_tail(out, err, n=12):
    for label, txt in (('stdout', out), ('stderr', err)):
        lines = txt.strip().splitlines()[-n:]
        if lines:
            print('    --- %s (last %d lines)' % (label, len(lines)))
            for l in lines:
                print('    ' + l)


def check_cpu_only(args, work):
    c = Check('cpu_only')
    lib = os.path.realpath(args.cpu_lib)
    code = textwrap.dedent('''
        import os, sys
        from openEMS import openEMS
        from CSXCAD import ContinuousStructure
        maps = open('/proc/self/maps').read()
        print('LIB_FROM_DIR=%%d' %% any(l.endswith('libopenEMS.so.0.37.0') and %r in l for l in maps.splitlines()))
        print('GPU_RUNTIME_LOADED=%%d' %% any(n in maps for n in ('libamdhip64', 'libcuda.so')))
        fdtd = openEMS(NrTS=10, EndCriteria=0)
        fdtd.SetGaussExcite(1e9, 1e9)
        csx = ContinuousStructure()
        fdtd.SetCSX(csx)
        for ax in 'xyz':
            csx.GetGrid().SetLines(ax, [0, 1, 2, 3])
        try:
            fdtd.Run(%r, engine='gpu')
            print('NO_EXCEPTION')
        except ValueError as e:
            print('VALUE_ERROR=%%s' %% e)
        except Exception as e:
            print('OTHER_EXCEPTION=%%s: %%s' %% (type(e).__name__, e))
        print('ALIVE')
    ''' % (lib, os.path.join(work, 'cpu_only')))
    rc, out, err = run_child(code, {'LD_LIBRARY_PATH': lib}, cwd=work)
    c.expect('LIB_FROM_DIR=1' in out, 'libopenEMS loaded from %s' % lib)
    c.expect('GPU_RUNTIME_LOADED=0' in out, 'no GPU runtime (HIP, CUDA driver) in the process (a CPU-only library)')
    m = re.search(r'VALUE_ERROR=(.*)', out)
    c.expect(m is not None, "Run(engine='gpu') raises ValueError")
    c.expect(m is not None and 'ENABLE_GPU' in m.group(1),
             'the message mentions ENABLE_GPU: %r' % (m.group(1) if m else None))
    c.expect(rc == 0 and 'ALIVE' in out, 'the interpreter carries on (exit %d)' % rc)

    exe = os.path.join(lib, 'openEMS')
    if os.access(exe, os.X_OK):
        xml = os.path.join(work, 'cpu_only_cli.xml')
        rc0, out0, err0 = run_child(textwrap.dedent('''
            from openEMS import openEMS
            from CSXCAD import ContinuousStructure
            fdtd = openEMS(NrTS=10, EndCriteria=0)
            fdtd.SetGaussExcite(1e9, 1e9)
            csx = ContinuousStructure()
            fdtd.SetCSX(csx)
            for ax in 'xyz':
                csx.GetGrid().SetLines(ax, [0, 1, 2, 3])
            fdtd.Write2XML(%r)
        ''' % xml), cwd=work)
        p = subprocess.run([exe, xml, '--engine=gpu'], cwd=work, capture_output=True, text=True,
                           errors='replace', env=dict(os.environ, LD_LIBRARY_PATH=lib), timeout=120)
        both = p.stdout + p.stderr
        c.expect(p.returncode != 0 and 'ENABLE_GPU' in both and 'Create FDTD engine' not in both,
                 'CLI %s --engine=gpu fails naming ENABLE_GPU (exit %d)' % (exe, p.returncode))
    else:
        print('  (no %s, CLI not checked)' % exe)
    if c.fails:
        show_tail(out, err)
    return c


def check_cylindrical(args, work):
    c = Check('cylindrical')
    tmp = os.path.join(work, 'cylindrical')
    os.makedirs(tmp, exist_ok=True)
    kw = dict(engine='gpu', gpu_device=args.gpu_device)
    code = 'ENGINE_KW = %r\n' % kw + PATCH + textwrap.dedent('''
        import runpy
        try:
            runpy.run_path(%r, run_name='__main__')
        except SystemExit as e:
            if e.code not in (0, None):
                raise
        print('ALIVE', flush=True)
    ''' % CYL_SCRIPT)
    rc, out, err = run_child(code, {'TMPDIR': tmp, 'TMP': tmp, 'TEMP': tmp}, cwd=tmp)
    m = re.search(r'RUN_RETURNED=(.*)', out)
    c.expect(m is not None and m.group(1) == '4', 'Run returns 4 (got %s)' % (m.group(1) if m else 'nothing'))
    c.expect('not supported by the GPU engine' in err and 'cylindrical coordinates' in err,
             'stderr names cylindrical coordinates')
    line = next((l for l in err.splitlines() if 'cylindrical coordinates' in l), '')
    if line:
        print('    stderr: ' + line.strip())
    c.expect('Setup failed, error code: 4' in out, "Python's Run reports 'Setup failed, error code: 4'")
    c.expect(not re.search(r'^Create FDTD engine \(GPU', out, re.M), 'no GPU engine was created')
    c.expect(rc == 0 and 'ALIVE' in out, 'the interpreter carries on (exit %d)' % rc)
    if c.fails:
        show_tail(out, err)
    return c


def check_tfsf(args, work):
    c = Check('tfsf')
    tmp = os.path.join(work, 'tfsf')
    os.makedirs(tmp, exist_ok=True)
    kw = dict(engine='gpu', gpu_device=args.gpu_device)
    code = 'ENGINE_KW = %r\n' % kw + PATCH + textwrap.dedent('''
        import runpy
        try:
            runpy.run_path(%r, run_name='__main__')
        except SystemExit as e:
            if e.code not in (0, None):
                raise
        print('ALIVE', flush=True)
    ''' % TFSF_SCRIPT)
    rc, out, err = run_child(code, {'TMPDIR': tmp, 'TMP': tmp, 'TEMP': tmp}, cwd=tmp)
    m = re.search(r'RUN_RETURNED=(.*)', out)
    c.expect(m is not None and m.group(1) == 'None', 'Run returns normally (got %s)' % (m.group(1) if m else 'nothing'))
    c.expect(re.search(r'^Create FDTD engine \(GPU', out, re.M) is not None, 'GPU engine was created')
    c.expect('not supported by the GPU engine' not in err, 'no refusal error on stderr')
    c.expect(rc == 0 and 'ALIVE' in out, 'the interpreter carries on (exit %d)' % rc)
    if c.fails:
        show_tail(out, err)
    return c


def check_gpu_run(args, work):
    c = Check('gpu_run')
    sys.path.insert(0, HERE)
    import compare
    run_dir = os.path.join(work, 'gpu_run')
    xml = os.path.join(work, 'nf2ff_monopole_fd_f1.xml')
    compare.write_model_xml('nf2ff_monopole_fd', 'f1', xml)
    dev = int(args.gpu_device) if str(args.gpu_device).isdigit() else args.gpu_device
    code = textwrap.dedent('''
        from openEMS import openEMS
        fdtd = openEMS()
        fdtd.ReadFromXML(%r)
        ec = fdtd.Run(%r, engine='gpu', gpu_device=%r)
        print('RUN_RETURNED=%%r' %% (ec,), flush=True)
        print('ALIVE', flush=True)
    ''' % (xml, run_dir, dev))
    # The model runs on the device (UPML, excitation, an RLC extension with no
    # entries); the engine failure comes from the fault hook.
    rc, out, err = run_child(code, env_extra={'OPENEMS_GPU_FAULT': '1', 'OPENEMS_GPU_FAULT_STEP': '200'}, cwd=work)
    banners = re.findall(r'^Create FDTD engine.*$', out, re.M)
    c.expect(len(banners) == 1 and banners[0].startswith('Create FDTD engine (GPU'),
             'one GPU engine banner: %r' % banners)
    if isinstance(dev, int):
        c.expect(len(banners) == 1 and (', device %d:' % dev) in banners[0],
                 'gpu_device=%d (an int) reached the engine' % dev)
    c.expect('Engine_GPU: Error:' in err and 'RunFDTD: Error: the engine failed' in err,
             'IterateTS returned false and RunFDTD stopped with an error')
    c.expect(re.search(r'Time for 200 iterations', out) is not None, 'RunFDTD left the loop at timestep 200')
    fd = []
    for f in sorted(glob.glob(os.path.join(run_dir, '*.h5'))):
        import h5py
        with h5py.File(f, 'r') as h:
            g = h.get('FieldData/FD')
            if g is not None and len(g.keys()):
                fd.append(os.path.basename(f))
    c.expect(len(fd) > 0, 'PostProcess wrote the FD dumps: %s' % (', '.join(fd) or 'none'))
    m = re.search(r'RUN_RETURNED=(.*)', out)
    c.expect(m is not None and m.group(1) == 'None', 'Run returned normally (%s)' % (m.group(1) if m else '-'))
    c.expect(rc == 0 and 'ALIVE' in out, 'the interpreter carries on (exit %d)' % rc)
    for l in err.splitlines():
        if 'Error' in l:
            print('    stderr: ' + l.strip())
    if c.fails:
        show_tail(out, err)
    return c


# Run in a separate process while the simulating one is still alive: HDF5
# refuses to open a file another process holds open for writing.
H5_READER = textwrap.dedent('''
    import glob, os, sys, h5py
    steps = []
    for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.h5'))):
        with h5py.File(f, 'r') as h:
            td = h.get('FieldData/TD')
            if td is not None:
                steps += [int(k) for k in td.keys()]
    print('H5_FILES=%d' % len(glob.glob(os.path.join(sys.argv[1], '*.h5'))))
    print('H5_STEPS=%d MAX_TS=%d' % (len(steps), max(steps) if steps else -1))
''')


def check_fault(args, work):
    c = Check('fault')
    sys.path.insert(0, HERE)
    import compare
    xml = os.path.join(work, 'pec_cavity_soft.xml')
    compare.write_model_xml('pec_cavity', 'soft', xml)
    dev = int(args.gpu_device) if str(args.gpu_device).isdigit() else args.gpu_device
    d1, d2 = os.path.join(work, 'fault_run'), os.path.join(work, 'fault_rerun')
    code = textwrap.dedent('''
        import os, subprocess, sys
        from openEMS import openEMS
        def run(path):
            fdtd = openEMS()
            fdtd.ReadFromXML(%r)
            return fdtd.Run(path, engine='gpu', gpu_device=%r)
        os.environ['OPENEMS_GPU_FAULT'] = '1'
        print('RUN1_RETURNED=%%r' %% (run(%r),), flush=True)
        r = subprocess.run([sys.executable, '-c', %r, %r], capture_output=True, text=True)
        print(r.stdout + 'READER_EXIT=%%d' %% r.returncode, flush=True)
        sys.stderr.write(r.stderr)
        del os.environ['OPENEMS_GPU_FAULT']
        print('RUN2_RETURNED=%%r' %% (run(%r),), flush=True)
        print('ALIVE', flush=True)
    ''' % (xml, dev, d1, H5_READER, d1, d2))
    rc, out, err = run_child(code, cwd=work)
    c.expect('Engine_GPU: Error: injected device error (OPENEMS_GPU_FAULT) at timestep 100' in err,
             'the injected device error is reported at timestep 100')
    c.expect('RunFDTD: Error: the engine failed, stopping after 100 timesteps' in err,
             'RunFDTD stops with an error line after 100 timesteps')
    times = re.findall(r'Time for (\d+) iterations', out)
    c.expect(times == ['100', '2000'], 'the runs report 100, then 2000 timesteps: %s' % times)
    m = re.search(r'RUN1_RETURNED=(.*)', out)
    c.expect(m is not None and m.group(1) == 'None', 'Run returned after the failure (%s)' % (m.group(1) if m else '-'))
    m = re.search(r'H5_STEPS=(\d+) MAX_TS=(-?\d+)', out)
    c.expect('READER_EXIT=0' in out and m is not None and int(m.group(1)) > 0,
             'another process opens the dumps of the failed run (%s)' % (m.group(0) if m else 'no data'))
    c.expect(m is not None and 0 < int(m.group(2)) <= 100, 'the dumps end by timestep 100 (%s)'
             % (m.group(2) if m else '-'))
    c.expect(err.count('Engine_GPU: Error:') == 1, 'the second run reports no engine error')
    c.expect(rc == 0 and 'ALIVE' in out, 'the interpreter carries on (exit %d)' % rc)
    for l in err.splitlines():
        if 'Error' in l:
            print('    stderr: ' + l.strip())
    if c.fails:
        show_tail(out, err)
    return c


def check_upml_order(args, work):
    c = Check('upml_order')
    sys.path.insert(0, HERE)
    import compare
    xml = os.path.join(work, 'pml_box_50.xml')
    compare.write_model_xml('pml_box', 'default', xml, 50)
    dev = int(args.gpu_device) if str(args.gpu_device).isdigit() else args.gpu_device
    runs = [('above', 'priority:1000001'), ('tie', 'priority:1000000'), ('below', 'priority:999999'),
            ('plain', None)]
    code = textwrap.dedent('''
        import os
        from openEMS import openEMS
        for tag, fault in %r:
            os.environ.pop('OPENEMS_GPU_FAULT', None)
            if fault:
                os.environ['OPENEMS_GPU_FAULT'] = fault
            fdtd = openEMS()
            fdtd.ReadFromXML(%r)
            print('BEGIN %%s' %% tag, flush=True)
            ec = fdtd.Run(os.path.join(%r, 'order_' + tag), engine='gpu', gpu_device=%r)
            print('RUN_%%s=%%r' %% (tag, ec), flush=True)
        print('ALIVE', flush=True)
    ''' % (runs, xml, work, dev))
    rc, out, err = run_child(code, cwd=work)
    m = re.search(r'RUN_above=(.*)', out)
    c.expect(m is not None and m.group(1) == '4', 'priority above the UPML: Run returns 4 (got %s)'
             % (m.group(1) if m else 'nothing'))
    c.expect('must be the highest-priority extension, but Excitation Extension (priority 1000001)' in err,
             'stderr names the extension that outranks the UPML')
    above = out.split('BEGIN above')[-1].split('BEGIN tie')[0]
    c.expect('Setup failed, error code: 4' in above and not re.search(r'^Create FDTD engine', above, re.M),
             "Python reports 'Setup failed, error code: 4' and no engine was created")
    times = re.findall(r'Time for (\d+) iterations', out)
    c.expect(times == ['50', '50', '50'], 'tie, below and plain each run 50 timesteps: %s' % times)
    for tag in ('tie', 'below'):
        m = re.search(r'RUN_%s=(.*)' % tag, out)
        c.expect(m is not None and m.group(1) == 'None', '%s: Run returns normally' % tag)
    plain = os.path.join(work, 'order_plain')
    probes = sorted(f for f in os.listdir(plain) if f.startswith(('e_', 'h_'))) if os.path.isdir(plain) else []
    same = bool(probes)
    for tag in ('tie', 'below'):
        for f in probes:
            a = open(os.path.join(plain, f), 'rb').read().split(b'\n')[1:]
            b = open(os.path.join(work, 'order_' + tag, f), 'rb').read().split(b'\n')[1:]
            same = same and a == b
    c.expect(same, 'tie and below give the probe values of the plain run (%d probe files)' % len(probes))
    c.expect(rc == 0 and 'ALIVE' in out, 'the interpreter carries on (exit %d)' % rc)
    # the CLI returns SetupFDTD's code
    exe = os.path.join(compare.PREFIX, 'bin', 'openEMS')
    env = dict(os.environ, OPENEMS_GPU_FAULT='priority:1000001')
    p = subprocess.run([exe, xml, '--engine=gpu', '--gpu-device=%s' % args.gpu_device], cwd=work, env=env,
                       capture_output=True, text=True, errors='replace', timeout=600)
    c.expect(p.returncode == 4 and 'must be the highest-priority extension' in p.stderr,
             'the CLI exits 4 with the same message (exit %d)' % p.returncode)
    for l in err.splitlines():
        if 'Error' in l:
            print('    stderr: ' + l.strip())
    if c.fails:
        show_tail(out, err)
    return c


def check_debye(args, work):
    c = Check('debye')
    tmp = os.path.join(work, 'debye')
    os.makedirs(tmp, exist_ok=True)
    kw = dict(engine='gpu', gpu_device=args.gpu_device)
    # The script passes numpy.float64 values to SetDispersiveMaterialProperty,
    # which this CSXCAD (0306a9f) rejects (it tests type(val)==float), so on
    # any engine the script stops with a TypeError before its first Run().
    # A subclass that hands it plain floats lets the script reach Run() with
    # its own Debye material; neither the script nor CSXCAD is changed.
    shim = textwrap.dedent('''
        import numbers
        import CSXCAD.CSProperties as _csp
        _DebyeBase = _csp.CSPropDebyeMaterial
        class _DebyeFloats(_DebyeBase):
            def SetDispersiveMaterialProperty(self, order, **kw):
                kw = {k: (float(v) if isinstance(v, numbers.Real) else v) for k, v in kw.items()}
                return _DebyeBase.SetDispersiveMaterialProperty(self, order, **kw)
        _csp.CSPropDebyeMaterial = _DebyeFloats
    ''')
    code = 'ENGINE_KW = %r\n' % kw + PATCH + shim + textwrap.dedent('''
        import runpy
        try:
            runpy.run_path(%r, run_name='__main__')
        except SystemExit as e:
            if e.code not in (0, None):
                raise
        print('ALIVE', flush=True)
    ''' % DEBYE_SCRIPT)
    rc, out, err = run_child(code, {'TMPDIR': tmp, 'TMP': tmp, 'TEMP': tmp}, cwd=tmp)
    m = re.search(r'RUN_RETURNED=(.*)', out)
    c.expect(m is not None and m.group(1) == 'None', 'Run returns normally (got %s)' % (m.group(1) if m else 'nothing'))
    c.expect(re.search(r'^Create FDTD engine \(GPU', out, re.M) is not None, 'GPU engine was created')
    c.expect('not supported by the GPU engine' not in err, 'no refusal error on stderr')
    c.expect(rc == 0 and 'ALIVE' in out, 'the interpreter carries on (exit %d)' % rc)
    if c.fails:
        show_tail(out, err)
    return c


# A 1-D channel (PEC/PMC walls, PML_8 at both ends) with a slab of a Lorentz
# material, for the mu_dispersive check. Each case sets the slab's
# dispersion; 'eps' is the supported electric-only control.
MU_CASES = [
    ('double', 1, [dict(eps_plasma=5e9, eps_relax=1e-7, mue_plasma=5e9, mue_relax=1e-7)]),
    ('mue', 1, [dict(mue_plasma=5e9, mue_relax=1e-9)]),
    ('order2', 2, [dict(eps_plasma=5e9, eps_relax=1e-9), dict(mue_plasma=3e9, mue_pole_freq=2e9, mue_relax=1e-9)]),
    ('eps', 1, [dict(eps_plasma=5e9, eps_relax=1e-9)]),
]


def check_mu_dispersive(args, work):
    c = Check('mu_dispersive')
    dev = int(args.gpu_device) if str(args.gpu_device).isdigit() else args.gpu_device
    code = textwrap.dedent('''
        import os
        import numpy as np
        from CSXCAD import ContinuousStructure
        from CSXCAD.CSProperties import CSPropLorentzMaterial
        from openEMS import openEMS
        for tag, order, props in %r:
            def make_fdtd():
                f = openEMS(NrTS=100, EndCriteria=0)
                f.SetGaussExcite(5e9, 4e9)
                f.SetBoundaryCond(['PEC', 'PEC', 'PMC', 'PMC', 'PML_8', 'PML_8'])
                csx = ContinuousStructure()
                f.SetCSX(csx)
                g = csx.GetGrid()
                g.SetDeltaUnit(1e-3)
                g.SetLines('x', [0, 0.5, 1])
                g.SetLines('y', [0, 0.5, 1])
                g.SetLines('z', np.arange(0, 30.5, 0.5))
                csx.AddExcitation('plane', exc_type=0, exc_val=[1, 0, 0]).AddBox([0, 0, 6], [1, 1, 6])
                csx.AddProbe('et', p_type=2).AddPoint([0.5, 0.5, 20])
                m = CSPropLorentzMaterial(csx.GetParameterSet(), order=order)
                m.SetName('slab_' + tag)
                for o, p in enumerate(props):
                    m.SetDispersiveMaterialProperty(o, **p)
                csx.AddProperty(m)
                m.AddBox([0, 0, 10], [1, 1, 15], priority=10)
                return f
            fdtd = make_fdtd()
            if tag == 'double':
                fdtd.Write2XML(os.path.join(%r, 'mu_double.xml'))
            print('BEGIN %%s' %% tag, flush=True)
            ec = fdtd.Run(os.path.join(%r, 'mu_' + tag), engine='gpu', gpu_device=%r)
            print('RUN_%%s=%%r' %% (tag, ec), flush=True)
            fdtd_cpu = make_fdtd()
            fdtd_cpu.Run(os.path.join(%r, 'mu_cpu_' + tag), engine='multithreaded')
        print('ALIVE', flush=True)
    ''' % (MU_CASES, work, work, dev, work))
    rc, out, err = run_child(code, cwd=work)
    for tag, _, _ in MU_CASES:
        m = re.search(r'RUN_%s=(.*)' % tag, out)
        part = out.split('BEGIN %s' % tag)[-1].split('BEGIN')[0]
        c.expect(m is not None and m.group(1) == 'None' and 'Time for 100 iterations' in part
                 and re.search(r'^Create FDTD engine \(GPU', part, re.M) is not None,
                 '%s: runs 100 timesteps on the GPU' % tag)
        gpu_p = open(os.path.join(work, 'mu_' + tag, 'et'), 'rb').read().split(b'\n')[1:]
        cpu_p = open(os.path.join(work, 'mu_cpu_' + tag, 'et'), 'rb').read().split(b'\n')[1:]
        c.expect(bool(gpu_p) and gpu_p == cpu_p, '%s: GPU probe matches multithreaded CPU bit-for-bit' % tag)
    c.expect(rc == 0 and 'ALIVE' in out, 'the interpreter carries on (exit %d)' % rc)
    sys.path.insert(0, HERE)
    import compare
    exe = os.path.join(compare.PREFIX, 'bin', 'openEMS')
    xml = os.path.join(work, 'mu_double.xml')
    cli_dir = os.path.join(work, 'mu_double_cli')
    os.makedirs(cli_dir, exist_ok=True)
    p = subprocess.run([exe, xml, '--engine=gpu', '--gpu-device=%s' % args.gpu_device], cwd=cli_dir,
                       capture_output=True, text=True, errors='replace', timeout=600)
    c.expect(p.returncode == 0 and 'Time for 100 iterations' in p.stdout,
             'the CLI runs mu_double.xml on GPU (exit %d)' % p.returncode)
    if c.fails:
        show_tail(out, err)
    return c


def check_coeff_env(args, work):
    c = Check('coeff_env')
    sys.path.insert(0, HERE)
    import compare
    xml = os.path.join(work, 'pml_box_coeff_50.xml')
    compare.write_model_xml('pml_box', 'default', xml, 50)
    exe = os.path.join(compare.PREFIX, 'bin', 'openEMS')
    runs = [('auto', {}), ('compressed', {'OPENEMS_GPU_COEFF': 'compressed'}),
            ('arrays', {'OPENEMS_GPU_COEFF': 'arrays'}), ('launch', {'OPENEMS_GPU_CORE_LAUNCH': '64x2'}),
            ('badlaunch', {'OPENEMS_GPU_CORE_LAUNCH': '999x9'}), ('bogus', {'OPENEMS_GPU_COEFF': 'bogus'}),
            ('fused_on', {'OPENEMS_GPU_FUSED': 'on'}), ('fused_off', {'OPENEMS_GPU_FUSED': 'off'}),
            ('fused_bogus', {'OPENEMS_GPU_FUSED': 'bogus'})]
    res = {}
    for tag, extra in runs:
        d = os.path.join(work, 'coeff_' + tag)
        os.makedirs(d, exist_ok=True)
        env = dict(os.environ)
        for k in ('OPENEMS_GPU_COEFF', 'OPENEMS_GPU_CORE_LAUNCH', 'OPENEMS_GPU_FUSED'):
            env.pop(k, None)
        env.update(extra)
        p = subprocess.run([exe, xml, '--engine=gpu', '--gpu-device=%s' % args.gpu_device, '--verbose=1'], cwd=d,
                           env=env, capture_output=True, text=True, errors='replace', timeout=600)
        res[tag] = (p, d)
    launch_re = re.compile(r'GPU engine: core launch shape (\d+)x(\d+) \((.*)\)')
    for tag in ('auto', 'compressed', 'arrays', 'launch', 'badlaunch', 'fused_on', 'fused_off'):
        p, probes = res[tag]
        c.expect(p.returncode == 0 and '50 iterations' in p.stdout, '%s: runs 50 timesteps (exit %d)'
                 % (tag, p.returncode))
    a_out = res['auto'][0].stdout
    c.expect('GPU engine: coefficients compressed: ' in a_out, 'unset: compressed (a small model)')
    c.expect('GPU engine: coefficients compressed: ' in res['compressed'][0].stdout, '=compressed: compressed')
    c.expect('GPU engine: coefficients as arrays (OPENEMS_GPU_COEFF=arrays)' in res['arrays'][0].stdout,
             '=arrays: arrays')
    c.expect('GPU engine: fused E+H stepping active' in res['fused_on'][0].stdout, 'OPENEMS_GPU_FUSED=on: active')
    c.expect('GPU engine: fused E+H stepping active' not in res['fused_off'][0].stdout,
             'OPENEMS_GPU_FUSED=off: split mode')
    m = launch_re.search(a_out)
    # startswith, not 'in': the default message 'default, no table entry for ARCH' contains the same words
    c.expect(m is not None and m.group(3).startswith('table entry for'), 'unset: the launch shape comes from the '
             'architecture table (%s)' % (m.group(0) if m else 'no launch line'))
    m = launch_re.search(res['launch'][0].stdout)
    c.expect(m is not None and m.group(1, 2) == ('64', '2') and m.group(3) == 'OPENEMS_GPU_CORE_LAUNCH',
             'OPENEMS_GPU_CORE_LAUNCH=64x2: logged as the shape (%s)' % (m.group(0) if m else 'no launch line'))
    m = launch_re.search(res['badlaunch'][0].stdout)
    c.expect(m is not None and 'ignored' in m.group(3), 'OPENEMS_GPU_CORE_LAUNCH=999x9: ignored with a note')
    base = res['auto'][1]
    def outputs(d):
        return [f for f in compare.list_files(d) if f.startswith(('e_', 'h_')) or f.endswith('.h5')]
    files = outputs(base)
    for tag in ('compressed', 'arrays', 'launch', 'badlaunch', 'fused_on', 'fused_off'):
        diff = compare.Diff()
        compare.compare_dirs(base, res[tag][1], files, outputs(res[tag][1]), diff)
        c.expect(bool(files) and not diff.items, '%s: the %d probe and dump files identical to the unset run '
                 '(compare.py rules)%s' % (tag, len(files), '' if not diff.items else ': %s' % diff.items[0]))
    p = res['bogus'][0]
    c.expect(p.returncode == 4 and "OPENEMS_GPU_COEFF=bogus: expected 'auto'" in p.stderr,
             'OPENEMS_GPU_COEFF=bogus: setup refused, exit 4 naming the variable (exit %d)' % p.returncode)
    p = res['fused_bogus'][0]
    c.expect(p.returncode == 4 and "OPENEMS_GPU_FUSED=bogus: expected 'auto'" in p.stderr,
             'OPENEMS_GPU_FUSED=bogus: setup refused, exit 4 naming the variable (exit %d)' % p.returncode)
    if c.fails:
        for tag in res:
            print('    [%s]' % tag)
            show_tail(res[tag][0].stdout, res[tag][0].stderr, 6)
    return c


CHECKS = {'cpu_only': check_cpu_only, 'cylindrical': check_cylindrical, 'tfsf': check_tfsf, 'gpu_run': check_gpu_run,
          'fault': check_fault, 'upml_order': check_upml_order, 'debye': check_debye,
          'mu_dispersive': check_mu_dispersive, 'coeff_env': check_coeff_env}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cpu-lib', help='ENABLE_GPU=OFF build directory holding libopenEMS.so.0 (and openEMS)')
    ap.add_argument('--gpu-device', default='auto', help='GPU for the gpu checks (default %(default)s)')
    ap.add_argument('--only', nargs='+', choices=sorted(CHECKS), help='run only these checks')
    ap.add_argument('--work', help='work directory (default: a new temporary one, removed on success)')
    args = ap.parse_args()

    work = args.work or tempfile.mkdtemp(prefix='gpu_select_')
    os.makedirs(work, exist_ok=True)
    names = args.only or list(CHECKS)
    results = []
    for name in names:
        if name == 'cpu_only' and not args.cpu_lib:
            print('%s: skipped (no --cpu-lib)' % name)
            continue
        print('%s:' % name, flush=True)
        results.append(CHECKS[name](args, work))
    bad = [r.name for r in results if r.fails]
    print('\n%s' % ('FAIL: ' + ' '.join(bad) if bad else 'PASS (%d checks)' % len(results)))
    if bad or args.work:
        print('work directory: %s' % work)
    else:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
