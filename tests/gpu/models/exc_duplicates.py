"""Excitation entries that share edges: a wire source running over its own edges twice plus a box source on the same line; PEC box, NrTS 1500.

Operator_Ext_Excitation adds one entry per edge for every box (by
coordinate) and one more per edge for every curve segment (the wire path),
so a curve that goes out and back, and a box on the same line, put up to
three entries with different amplitudes and delays on one edge. The engine
then adds them one after another; float addition does not associate, so a
device engine has to keep that order per edge (the serialized path of the
GPU excitation kernel).

An H source in a small box, E and H point probes, a voltage probe along
the wire and a full-volume E dump.

check(): the operator really holds shared edges -- the excitation summary,
logged at verbose level 1, counts 36 E entries on 14 edges.
"""

import re

import numpy as np

CASES = ['default']
VERBOSE = 1     # for the operator's excitation summary


def build(case='default'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=1500, EndCriteria=0)
    fdtd.SetGaussExcite(4e9, 3e9)
    fdtd.SetBoundaryCond(['PEC'] * 6)

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    x = np.round(np.linspace(0, 20, 21), 3)
    y = np.round(np.linspace(0, 16, 17) ** 1.05, 3)
    z = np.round(np.linspace(0, 24, 25), 3)
    grid.SetLines('x', x)
    grid.SetLines('y', y)
    grid.SetLines('z', z)

    # Out along z, along x, back along x and down z again: every edge twice.
    wire = csx.AddExcitation('wire', exc_type=0, exc_val=[1, 1, 1])
    p0, p1, p2 = [x[5], y[6], z[6]], [x[5], y[6], z[14]], [x[11], y[6], z[14]]
    wire.AddCurve(np.array([p0, p1, p2, p1, p0]).T)
    # A delayed box source on the z part of the wire.
    line = csx.AddExcitation('line', exc_type=0, exc_val=[0, 0, -0.7], delay=0.15e-9)
    line.AddBox(p0, p1)
    # H source elsewhere.
    h = csx.AddExcitation('h_src', exc_type=2, exc_val=[0, 1, 0], delay=0.05e-9)
    h.AddBox([x[13], y[9], z[4]], [x[15], y[11], z[8]])

    csx.AddProbe('e_pt', p_type=2).AddPoint([x[8], y[9], z[10]])
    csx.AddProbe('h_pt', p_type=3).AddPoint([x[8], y[9], z[10]])
    csx.AddProbe('u_wire', p_type=0).AddBox(p0, p1)
    full = ([x[0], y[0], z[0]], [x[-1], y[-1], z[-1]])
    csx.AddDump('Et', dump_type=0, dump_mode=0, file_type=1).AddBox(*full)
    return fdtd, None


def post(sim_path, case, ctx):
    log = open(sim_path + '.log', errors='replace').read()
    m = re.search(r'Voltage excitations\s*:\s*(\d+)', log)
    return {'volt_entries': np.array([int(m.group(1)) if m else -1])}


def check(res, case):
    n = int(res['volt_entries'][0])
    # 8 z edges + 6 x edges, the wire covering each twice and the box the z
    # ones once more: 2*(8+6) + 8 = 36 entries on 14 edges.
    return [('shared', n == 36, 'E excitation entries: %d (36 expected: 14 edges, 22 of them shared)' % n)]
