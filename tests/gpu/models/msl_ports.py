"""Air-filled microstrip with an MSL port at each end (TESTSUITE/combinedtests/msl_port.m), PML_8/MUR/PEC; NrTS 4000.

A port of the Octave test to Python with a fixed step count: a 100 mm long,
2 mm wide strip 1 mm over a PEC ground, PML_8 at both line ends, MUR on the
other open faces. Port 1 is excited (FeedShift 10 cells), both measure
MeasPlaneShift = length/3 in from their end. An air-filled microstrip is a
TEM line, so the checks are those of msl_port.m: beta = k0 within 2 %, a real
and flat line impedance, S11 below -25 dB, |S21| within 0.3 dB, and the phase
of S21 matching the measurement plane distance within 2 %.

Exercises the MSL port's excitation plane, its three voltage and two current
probes, Mur and UPML in one model.
"""

import numpy as np

CASES = ['default']

UNIT = 1e-3
LENGTH, WIDTH, HEIGHT = 100.0, 2.0, 1.0
AIR_H, AIR_W = 10.0, 15.0
F_MAX = 5e9
FREQ = np.linspace(1e9, F_MAX, 201)
C0 = 299792458.0


def build(case='default'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=4000, EndCriteria=0)
    fdtd.SetGaussExcite(F_MAX / 2, F_MAX / 2)
    fdtd.SetBoundaryCond(['PML_8', 'PML_8', 'MUR', 'MUR', 'PEC', 'MUR'])

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(UNIT)
    res = C0 / F_MAX / UNIT / 30    # lambda/30
    grid.AddLine('x', [-LENGTH / 2, 0, LENGTH / 2])
    grid.AddLine('y', [-AIR_W, -WIDTH / 2, 0, WIDTH / 2, AIR_W])
    grid.AddLine('z', list(np.linspace(0, HEIGHT, 5)) + [AIR_H])
    grid.SmoothMeshLines('all', res, ratio=1.4)
    for ax in 'xyz':    # Write2XML keeps 7 digits of the port primitives
        grid.SetLines(ax, np.round(grid.GetLines(ax), 4))

    pec = csx.AddMetal('PEC')
    p1 = fdtd.AddMSLPort(1, pec, [-LENGTH / 2, -WIDTH / 2, HEIGHT], [0, WIDTH / 2, 0], 'x', 'z',
                         excite=-1, FeedShift=10 * res, MeasPlaneShift=LENGTH / 3, priority=10)
    p2 = fdtd.AddMSLPort(2, pec, [LENGTH / 2, -WIDTH / 2, HEIGHT], [0, WIDTH / 2, 0], 'x', 'z',
                         MeasPlaneShift=LENGTH / 3, priority=10)
    return fdtd, (p1, p2)


def post(sim_path, case, ports):
    p1, p2 = ports
    for p in ports:
        p.CalcPort(sim_path, FREQ)
    return {'s11': p1.uf_ref / p1.uf_inc, 's21': p2.uf_ref / p1.uf_inc,
            'beta': p1.beta, 'zl': p1.Z_ref,
            'meas_distance': (LENGTH - p1.measplane_shift - p2.measplane_shift) * UNIT}


def check(res, case):
    k0 = 2 * np.pi * FREQ / C0
    beta, zl, s11, s21 = res['beta'], res['zl'], res['s11'], res['s21']
    out = []
    err = np.max(np.abs((np.real(beta) - k0) / k0))
    out.append(('beta = k0', err <= 0.02, 'max rel. deviation %.3g (limit 0.02)' % err))
    im = np.max(np.abs(np.imag(zl)) / np.real(zl))
    out.append(('ZL real', im <= 0.03, 'max |Im ZL|/Re ZL %.3g (limit 0.03)' % im))
    rip = (np.max(np.real(zl)) - np.min(np.real(zl))) / np.mean(np.real(zl))
    out.append(('ZL flat', rip <= 0.03, 'ZL %.1f..%.1f Ohm, spread %.2g (limit 0.03)'
                % (np.min(np.real(zl)), np.max(np.real(zl)), rip)))
    s11db = 20 * np.log10(np.max(np.abs(s11)))
    out.append(('S11', s11db <= -25, 'max %.1f dB (limit -25)' % s11db))
    s21db = 20 * np.log10(np.abs(s21))
    out.append(('|S21|', np.max(np.abs(s21db)) <= 0.3, '%.2f..%.2f dB (limit +-0.3)'
                % (np.min(s21db), np.max(s21db))))
    ref = -k0 * res['meas_distance']
    ph = np.unwrap(np.angle(s21))
    ph += 2 * np.pi * np.round((ref[0] - ph[0]) / (2 * np.pi))
    err = np.max(np.abs((ph - ref) / ref))
    out.append(('S21 phase', err <= 0.02, 'max rel. deviation %.3g (limit 0.02)' % err))
    return out
