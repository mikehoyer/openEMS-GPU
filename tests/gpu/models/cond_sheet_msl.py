"""Conducting-sheet microstrip (AddConductingSheet strip and MSL ports) on a dielectric substrate, PML_8/PEC; NrTS 4000.

A shortened matlab/examples/transmission_lines/MSL_Losses.m: a 10 mm, 50 Ohm
strip modelled as a 35 um conducting sheet (the Lorentz/dispersive ADE
extension with order 2), on 0.508 mm of eps_r 3.66 over a PEC ground, with
MSL ports at both ends whose own metal is the same sheet. The user's PCB
models are built this way.

Cases: 'copper' (41 MS/m) and 'resistive' (1 MS/m). The copper line loses
too little over 10 mm (~0.003 dB) to measure against the S-parameter noise,
so its check is only a matched, passive line; the resistive sheet's loss
(0.035 dB at 1 GHz, 0.10 dB at 10 GHz on the multithreaded engine) must rise
with frequency and lie in 0.05..0.2 dB at 10 GHz.
"""

import numpy as np

CASES = ['copper', 'resistive']

UNIT = 1e-3
F_MAX = 10e9
FREQ = np.linspace(1e9, F_MAX, 91)
C0 = 299792458.0

SUB_T, SUB_EPS = 0.508, 3.66
STRIP_W = 1.1
SIGMA = {'copper': 41e6, 'resistive': 1e6}
THICK = 35e-6
LINE_L, PORT_L = 10.0, 12.0     # line between the ports; each port section, which
                                # must reach past the 8 PML cells and the feed


def build(case='copper'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=4000, EndCriteria=0)
    fdtd.SetGaussExcite(F_MAX / 2, F_MAX / 2)
    fdtd.SetBoundaryCond(['PML_8', 'PML_8', 'PML_8', 'PML_8', 'PEC', 'PML_8'])

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(UNIT)
    res = C0 / (F_MAX * np.sqrt(SUB_EPS)) / UNIT / 20
    xe = LINE_L / 2 + PORT_L
    grid.AddLine('x', [-xe, 0, xe])
    grid.AddLine('y', [-12, -STRIP_W / 2 - res / 3, -STRIP_W / 2, 0,
                       STRIP_W / 2, STRIP_W / 2 + res / 3, 12])
    grid.AddLine('z', list(np.linspace(0, SUB_T, 5)) + [12])
    grid.SmoothMeshLines('all', res, ratio=1.4)
    for ax in 'xyz':    # Write2XML keeps 7 digits of the port primitives
        grid.SetLines(ax, np.round(grid.GetLines(ax), 4))

    sub = csx.AddMaterial('substrate', epsilon=SUB_EPS)
    sub.AddBox([-xe, -12, 0], [xe, 12, SUB_T], priority=0)

    sheet = csx.AddConductingSheet('copper', conductivity=SIGMA[case], thickness=THICK)
    p1 = fdtd.AddMSLPort(1, sheet, [-xe, -STRIP_W / 2, SUB_T], [-xe + PORT_L, STRIP_W / 2, 0],
                         'x', 'z', excite=-1, FeedShift=10 * res, MeasPlaneShift=PORT_L,
                         priority=10)
    p2 = fdtd.AddMSLPort(2, sheet, [xe, -STRIP_W / 2, SUB_T], [xe - PORT_L, STRIP_W / 2, 0],
                         'x', 'z', MeasPlaneShift=PORT_L, priority=10)
    sheet.AddBox([-LINE_L / 2, -STRIP_W / 2, SUB_T], [LINE_L / 2, STRIP_W / 2, SUB_T], priority=500)
    return fdtd, (p1, p2)


def post(sim_path, case, ports):
    p1, p2 = ports
    for p in ports:
        p.CalcPort(sim_path, FREQ, ref_impedance=50)
    return {'s11': p1.uf_ref / p1.uf_inc, 's21': p2.uf_ref / p1.uf_inc}


def check(res, case):
    s11, s21 = np.abs(res['s11']), np.abs(res['s21'])
    s11db = 20 * np.log10(np.max(s11))
    loss = -20 * np.log10(s21)
    passive = np.max(s11 ** 2 + s21 ** 2)
    out = [('S11', s11db <= -15, 'max %.1f dB (limit -15)' % s11db),
           ('passive', passive <= 1.005, 'max |S11|^2+|S21|^2 = %.4f (limit 1.005)' % passive)]
    if case == 'resistive':
        out.append(('loss', 0.05 <= loss[-1] <= 0.2 and loss[-1] > 2 * loss[0],
                    '%.3f dB at 1 GHz, %.3f dB at 10 GHz (expected 0.05..0.2 dB at 10 GHz, '
                    'more than twice the 1 GHz loss)' % (loss[0], loss[-1])))
    return out
