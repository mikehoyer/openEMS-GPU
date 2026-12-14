"""Excitation plane lying on a MUR face (the Mur ABC's start-TS gate), TEM channel PEC/PMC/MUR; NrTS 2000.

A rectangular channel with PEC walls normal to x and PMC walls normal to y
carries a TEM wave along z. Its delayed Ex source plane sits on z = 0, which
is also the zmin Mur boundary. Engine_Ext_Mur_ABC finds the excitation on
its plane and keeps that face switched off until the excitation is over
(delay + signal length + 10 timesteps), with a warning naming that
timestep. The zmax Mur face starts at once. Probes along the channel and a
TD dump of the x-z mid plane.

post() also returns the start timestep from the warning (the GPU engine must
log the same line). The check: the face does switch on late, and once it
has, both Mur faces absorb: the far probe sees almost nothing in the last
quarter of the run.
"""

import re

import numpy as np

CASES = ['default']

DELAY = 0.1e-9


def build(case='default'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=2000, EndCriteria=0)
    fdtd.SetGaussExcite(5e9, 5e9)
    fdtd.SetBoundaryCond(['PEC', 'PEC', 'PMC', 'PMC', 'MUR', 'MUR'])

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    grid.SetLines('x', np.arange(0, 10.01, 0.5))
    grid.SetLines('y', np.arange(0, 6.01, 0.5))
    grid.SetLines('z', np.arange(0, 60.01, 0.5))

    exc = csx.AddExcitation('plane', exc_type=0, exc_val=[1, 0, 0], delay=DELAY)
    exc.AddBox([0, 0, 0], [10, 6, 0])

    for z in (5, 30, 55):
        csx.AddProbe('et_%d' % z, p_type=2).AddPoint([5, 3, z])
        csx.AddProbe('ht_%d' % z, p_type=3).AddPoint([5, 3, z])
    csx.AddDump('Et_xz', dump_type=0, dump_mode=0, file_type=1).AddBox([0, 3, 0], [10, 3, 60])
    return fdtd, None


def post(sim_path, case, ctx):
    log = open(sim_path + '.log', errors='replace').read()
    m = re.findall(r'Mur-ABC #(\d)-(\d) found.*switched on after excitation is done at (\d+) timesteps', log)
    start = [int(x[2]) for x in m]
    data = np.loadtxt(sim_path + '/et_55', comments='%')
    return {'mur_start_ts': np.array(start), 'mur_faces': np.array([[int(x[0]), int(x[1])] for x in m]),
            'et_55': data[:, 1]}


def check(res, case):
    e = np.abs(res['et_55'])
    tail = np.max(e[int(0.75 * len(e)):]) / np.max(e)
    faces = res['mur_faces'].tolist()
    return [('gate', faces == [[2, 0]] and res['mur_start_ts'][0] > 10,
             'Mur faces held off: %s, until timestep %s (expected only zmin, #2-0)'
             % (faces, res['mur_start_ts'].tolist())),
            ('absorbed', tail < 0.01, 'last quarter max |Ex| / peak = %.2e (limit 1e-2)' % tail)]
