# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 openEMS-GPU contributors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# Engine selection from Python: the gpu_device keyword, the OPENEMS_ENGINE and
# OPENEMS_GPU_DEVICE environment defaults, and engine='gpu' on a build without
# the GPU engine. Every run is a child process on a 4x4x4 grid, because the
# engine banner is written by the library to the process's stdout and the
# environment is read there.
#
# Environment of the test itself:
#   OPENEMS_GPU_TEST_DEVICE  GPU index for the runs on a GPU build (default:
#                            the library's 'auto', which skips display cards);
#                            the gpu_device=N check needs it as an integer
#   OPENEMS_TEST_CPU_LIB     on a GPU build, a directory holding a CPU-only
#                            libopenEMS.so.0 (an ENABLE_GPU=OFF build) for the
#                            ValueError check; on a CPU-only build that check
#                            runs against the installed library

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

from openEMS.openEMS import _library_options

MT_BANNER = 'Create FDTD engine (compressed SSE + multi-threading)'
GPU_BANNER = 'Create FDTD engine (GPU'

# argv[1]: the keyword arguments of Run(), argv[2]: 'cyl' for a cylindrical
# model, which the GPU engine refuses before it touches a device
CHILD = textwrap.dedent('''
    import os, sys
    from openEMS import openEMS
    from CSXCAD import ContinuousStructure
    cyl = len(sys.argv) > 2 and sys.argv[2] == 'cyl'
    fdtd = openEMS(NrTS=10, EndCriteria=0, CoordSystem=1 if cyl else 0)
    fdtd.SetGaussExcite(1e9, 1e9)
    csx = ContinuousStructure(CoordSystem=1 if cyl else 0)
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    if cyl:
        grid.SetLines('r', [1, 2, 3, 4])
        grid.SetLines('a', [0, 0.1, 0.2, 0.3])
        grid.SetLines('z', [0, 1, 2, 3])
    else:
        for ax in 'xyz':
            grid.SetLines(ax, [0, 1, 2, 3])
    if os.path.exists('/proc/self/maps'):
        for l in open('/proc/self/maps'):
            if 'libopenEMS.so' in l:
                print('LIBOPENEMS=' + os.path.realpath(l.split()[-1]), flush=True)
                break
    try:
        ret = fdtd.Run(os.path.join(os.getcwd(), 'sim'), **eval(sys.argv[1]))
        print('RUN_RETURNED=%r' % (ret,), flush=True)
    except ValueError as e:
        print('VALUE_ERROR=%s' % e, flush=True)
''')


def run_child(kw, env=None, model='cart', lib_dir=None):
    """Run CHILD with Run(**kw) in a fresh directory; returns (exit code, output).
    env: variables to set (None removes one); OPENEMS_ENGINE and
    OPENEMS_GPU_DEVICE are removed unless given."""
    child_env = dict(os.environ)
    for var in ('OPENEMS_ENGINE', 'OPENEMS_GPU_DEVICE'):
        child_env.pop(var, None)
    for key, val in (env or {}).items():
        if val is None:
            child_env.pop(key, None)
        else:
            child_env[key] = val
    if lib_dir:
        child_env['LD_LIBRARY_PATH'] = lib_dir
    child_env['PYTHONUNBUFFERED'] = '1'
    with tempfile.TemporaryDirectory(prefix='openEMS_engine_option_') as tmp:
        p = subprocess.run([sys.executable, '-c', CHILD, repr(kw), model], cwd=tmp, env=child_env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    return p.returncode, p.stdout.decode('utf-8', 'replace')


def engine_banners(out):
    return [l for l in out.splitlines() if l.startswith('Create FDTD engine')]


_GPU_BUILD = None


def gpu_build():
    """Whether the installed library has the GPU engine: only a CPU-only build
    rejects engine='gpu' while parsing the options, before any setup."""
    global _GPU_BUILD
    if _GPU_BUILD is None:
        code = textwrap.dedent('''
            from openEMS import openEMS
            try:
                openEMS()._SetLibraryArguments({'engine': 'gpu'})
                print('GPU_BUILD=1')
            except ValueError:
                print('GPU_BUILD=0')
        ''')
        env = dict(os.environ)
        env.pop('OPENEMS_ENGINE', None)
        out = subprocess.run([sys.executable, '-c', code], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, env=env, timeout=120).stdout.decode('utf-8', 'replace')
        if 'GPU_BUILD=' not in out:
            raise RuntimeError('cannot tell the build kind:\n' + out)
        _GPU_BUILD = 'GPU_BUILD=1' in out
    return _GPU_BUILD


def test_device():
    return os.environ.get('OPENEMS_GPU_TEST_DEVICE') or 'auto'


class Test_LibraryOptions(unittest.TestCase):
    """The option strings Run() hands to the library."""

    def test_gpu_device_integer(self):
        # gpu-device is an integer option: 1 must not become a bare flag and 0
        # must not be dropped as False
        self.assertEqual(_library_options({'gpu_device': 1}), ['gpu-device=1'])
        self.assertEqual(_library_options({'gpu_device': 0}), ['gpu-device=0'])

    def test_gpu_device_string(self):
        self.assertEqual(_library_options({'gpu_device': 'pci:23'}), ['gpu-device=pci:23'])
        self.assertEqual(_library_options({'gpu_device': 'auto'}), ['gpu-device=auto'])

    def test_engine(self):
        self.assertEqual(_library_options({'engine': 'gpu'}), ['engine=gpu'])

    def test_booleans_unchanged(self):
        # the non-integer options keep their 1/0 -> flag / nothing rule
        self.assertEqual(_library_options({'disable_dumps': 1, 'debug_CSX': 0, 'numThreads': 1}),
                         ['disable-dumps', '', 'numThreads=1'])


class Test_EngineDefault(unittest.TestCase):
    """OPENEMS_ENGINE, on any build."""

    def test_unset_is_multithreaded_cpu(self):
        rc, out = run_child({})
        self.assertEqual(rc, 0, out)
        self.assertEqual(engine_banners(out), [MT_BANNER], out)
        self.assertNotIn('OPENEMS_ENGINE', out)

    def test_empty_is_unset(self):
        rc, out = run_child({}, env={'OPENEMS_ENGINE': ''})
        self.assertEqual(rc, 0, out)
        self.assertEqual(engine_banners(out), [MT_BANNER], out)

    def test_env_sets_engine(self):
        rc, out = run_child({}, env={'OPENEMS_ENGINE': 'basic'})
        self.assertEqual(rc, 0, out)
        self.assertEqual(engine_banners(out), ['Create FDTD engine'], out)
        self.assertIn("engine 'basic' set by OPENEMS_ENGINE", out)

    def test_keyword_wins(self):
        rc, out = run_child({'engine': 'multithreaded'}, env={'OPENEMS_ENGINE': 'basic'})
        self.assertEqual(rc, 0, out)
        self.assertEqual(engine_banners(out), [MT_BANNER], out)

    def test_unknown_raises(self):
        rc, out = run_child({}, env={'OPENEMS_ENGINE': 'gpuu'})
        self.assertIn('VALUE_ERROR=OPENEMS_ENGINE=gpuu: unknown engine', out)
        self.assertEqual(engine_banners(out), [], out)


class Test_CpuOnlyBuild(unittest.TestCase):
    """engine='gpu' on a library built without -DENABLE_GPU=ON."""

    def lib_dir(self):
        if not gpu_build():
            return None
        lib = os.environ.get('OPENEMS_TEST_CPU_LIB')
        if not lib:
            self.skipTest('a GPU build; set OPENEMS_TEST_CPU_LIB to a CPU-only build directory')
        return os.path.realpath(lib)

    def check_loaded(self, out, lib):
        if lib:
            # the CPU-only library is the one that ran, not the installed one
            self.assertIn('LIBOPENEMS=' + lib + os.sep, out)

    def test_keyword_raises(self):
        lib = self.lib_dir()
        rc, out = run_child({'engine': 'gpu'}, lib_dir=lib)
        self.check_loaded(out, lib)
        self.assertIn('VALUE_ERROR=--engine=gpu: openEMS was built without GPU support', out)
        self.assertIn('ENABLE_GPU', out)
        self.assertEqual(engine_banners(out), [], out)

    def test_env_raises(self):
        # no silent fallback to the CPU either
        lib = self.lib_dir()
        rc, out = run_child({}, env={'OPENEMS_ENGINE': 'gpu'}, lib_dir=lib)
        self.check_loaded(out, lib)
        self.assertIn('VALUE_ERROR=OPENEMS_ENGINE=gpu: openEMS was built without GPU support', out)
        self.assertEqual(engine_banners(out), [], out)


class Test_GpuBuild(unittest.TestCase):
    """Runs on the GPU engine; skipped on a CPU-only build."""

    def setUp(self):
        if not gpu_build():
            self.skipTest('openEMS was built without the GPU engine')

    def test_gpu_device_keyword(self):
        dev = test_device()
        if not dev.isdigit():
            self.skipTest('set OPENEMS_GPU_TEST_DEVICE to a GPU index')
        rc, out = run_child({'engine': 'gpu', 'gpu_device': int(dev)})
        self.assertEqual(rc, 0, out)
        banners = engine_banners(out)
        self.assertEqual(len(banners), 1, out)
        self.assertTrue(banners[0].startswith(GPU_BANNER), out)
        self.assertIn(', device %s: ' % dev, banners[0])

    def test_env_gpu(self):
        rc, out = run_child({}, env={'OPENEMS_ENGINE': 'gpu', 'OPENEMS_GPU_DEVICE': test_device()})
        self.assertEqual(rc, 0, out)
        banners = engine_banners(out)
        self.assertEqual(len(banners), 1, out)
        self.assertTrue(banners[0].startswith(GPU_BANNER), out)
        if test_device().isdigit():
            self.assertIn(', device %s: ' % test_device(), banners[0])

    def test_env_refusal_exits(self):
        # a model the GPU engine refuses ends a script that did not ask for the
        # GPU itself with the setup code, instead of post-processing nothing
        rc, out = run_child({}, env={'OPENEMS_ENGINE': 'gpu'}, model='cyl')
        self.assertEqual(rc, 4, out)
        self.assertIn('not supported by the GPU engine: cylindrical coordinates', out)
        self.assertIn('Run: OPENEMS_ENGINE=gpu could not run this model, exiting with code 4', out)
        self.assertNotIn('RUN_RETURNED', out)

    def test_keyword_refusal_returns(self):
        rc, out = run_child({'engine': 'gpu'}, env={'OPENEMS_ENGINE': 'gpu'}, model='cyl')
        self.assertEqual(rc, 0, out)
        self.assertIn('Run: Setup failed, error code: 4', out)
        self.assertIn('RUN_RETURNED=4', out)


if __name__ == '__main__':
    unittest.main()
