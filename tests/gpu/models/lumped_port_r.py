"""50 Ohm AddLumpedPort into a lumped resistor R = 25/50/100 Ohm, PML_8; checks |S11 - (R-50)/(R+50)| <= 0.01 over 1-5 GHz; NrTS 8000.

Two PEC pads one cell (0.05 mm) apart in z, 0.2 mm wide in y and one cell
long in x, carry the port across their gap at one end and the resistor at
the other: a stub of line far too short to show at 5 GHz, so the port sees R.
Exercises the lumped R folded into the operator (both the port's own 50 Ohm
and the load), the excitation inside a lumped element, port voltage and
current probes, and PML on all faces of a graded mesh.

Measured on the multithreaded engine: max |S11 - (R-50)/(R+50)| is 0.0045,
0.0008 and 0.0064 for R = 25, 50 and 100 Ohm (the residue is the pads' series
inductance and shunt capacitance, and halves with the cell size).
"""

import numpy as np

from _mesh import graded

CASES = ['R25', 'R50', 'R100']

D = 0.05        # mm, cell size around the pads
W = 0.2         # mm, pad width
OUTER = 8.0     # mm, half size of the box (PML inside)
FREQ = np.linspace(1e9, 5e9, 41)
LIMIT = 0.01


def load_r(case):
    return float(case[1:])


def build(case='R50'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    from openEMS.ports import LumpedPort

    fdtd = openEMS(NrTS=8000, EndCriteria=0)
    fdtd.SetGaussExcite(3e9, 4e9)
    fdtd.SetBoundaryCond(['PML_8'] * 6)

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    grid.SetLines('x', graded(0, 5 * D, D, OUTER))
    grid.SetLines('y', graded(-W / 2 - 2 * D, W / 2 + 2 * D, D, OUTER))
    grid.SetLines('z', graded(-2 * D, 3 * D, D, OUTER))

    h, x0, x1 = D, 2 * D, 3 * D
    pec = csx.AddMetal('pads')
    pec.AddBox([x0, -W / 2, 0], [x1, W / 2, 0], priority=10)
    pec.AddBox([x0, -W / 2, h], [x1, W / 2, h], priority=10)
    port = LumpedPort(csx, 1, 50, [x0, -W / 2, 0], [x0, W / 2, h], 'z', excite=1)
    load = csx.AddLumpedElement('load', ny='z', caps=True, R=load_r(case))
    load.AddBox([x1, -W / 2, 0], [x1, W / 2, h], priority=5)
    return fdtd, port


def post(sim_path, case, port):
    port.CalcPort(sim_path, FREQ)
    return {'s11': port.uf_ref / port.uf_inc, 'zin': port.uf_tot / port.if_tot}


def check(res, case):
    r = load_r(case)
    err = np.max(np.abs(res['s11'] - (r - 50) / (r + 50)))
    return [('S11 = (R-50)/(R+50)', err <= LIMIT,
             'max |S11 - %.4f| = %.4f (limit %g)' % ((r - 50) / (r + 50), err, LIMIT))]
