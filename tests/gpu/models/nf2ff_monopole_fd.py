"""Quarter-wave monopole on a PEC ground, NF2FF box with FD recording (dump types 10/11) at 1 or 51 frequencies, PML_8; NrTS 3000.

The monopole of python/Tests/NF2FF_Antennas.py with a fixed step count:
75 mm wire on the zmin PEC plane, fed by a 36.5 Ohm lumped port, 5 mm mesh,
PML_8 on the other faces, CreateNF2FFBox(frequency=...) recording E and H in
the frequency domain on the box faces (the zmin face is mirrored). This is
the GPU-native FD accumulation path (G12) and the user's NF2FF setup.

Cases: 'f1' records 0.91 GHz only, 'f51' 51 frequencies 0.66..1.16 GHz
(0.91 GHz is the middle one). post() runs the far-field transform at 0.91
GHz. Checks as in NF2FF_Antennas.py: resonance within 5 % of 0.91 GHz,
directivity from the half-space integral within 5 % of 3.28, and radiated
over accepted power within 5 % of 1.
"""

import numpy as np

CASES = ['f1', 'f51']
VERBOSE = 1     # the GPU engine logs where each FD dump accumulates (test_fd.py)

UNIT = 1e-3
ARM = 75.0
RES = 5.0
F_START, F_STOP = 0.7e9, 1.3e9
F_REC = 0.91e9
C0 = 299792458.0
THETA = np.arange(0, 91, 2.0)
PHI = np.array([0, 45, 90])
Z0 = 376.730313668


def build(case='f1'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    from openEMS.ports import LumpedPort

    fdtd = openEMS(NrTS=3000, EndCriteria=0)
    fdtd.SetGaussExcite(0.5 * (F_START + F_STOP), 0.5 * (F_STOP - F_START))
    fdtd.SetBoundaryCond(['PML_8', 'PML_8', 'PML_8', 'PML_8', 'PEC', 'PML_8'])

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(UNIT)
    pad = C0 / 1e9 / UNIT / 4 + 10 * RES
    grid.AddLine('x', [-pad, 0, pad])
    grid.AddLine('y', [-pad, 0, pad])
    grid.AddLine('z', [0, RES, ARM + pad])
    grid.SmoothMeshLines('all', RES, ratio=1.4)
    for ax in 'xyz':    # Write2XML keeps 7 digits of the primitives
        grid.SetLines(ax, np.round(grid.GetLines(ax), 4))

    port = LumpedPort(csx, 1, 36.5, [0, 0, 0], [0, 0, RES], 'z', excite=1)
    csx.AddMetal('monopole').AddCurve([[0, 0], [0, 0], [RES, ARM]], priority=10)
    freq = [F_REC] if case == 'f1' else list(np.linspace(0.66e9, 1.16e9, 51))
    nf2ff = fdtd.CreateNF2FFBox(frequency=freq)
    return fdtd, (port, nf2ff)


def post(sim_path, case, ctx):
    port, nf2ff = ctx
    freq = np.linspace(F_START, F_STOP, 121)
    port.CalcPort(sim_path, freq)
    s11 = port.uf_ref / port.uf_inc
    port.CalcPort(sim_path, F_REC)
    res = nf2ff.CalcNF2FF(sim_path, F_REC, THETA, PHI)
    return {'s11': s11, 'p_acc': port.P_acc, 'e_norm': res.E_norm[0],
            'dmax': res.Dmax, 'prad': res.Prad}


def check(res, case):
    freq = np.linspace(F_START, F_STOP, 121)
    f_res = freq[np.argmin(np.abs(res['s11']))]
    # directivity and power over the real upper half space (the nf2ff
    # Dmax/Prad of a mirrored box include the image half space)
    th = np.deg2rad(THETA)
    u = res['e_norm'] ** 2 / (2 * Z0)
    y = np.mean(u, axis=1) * np.sin(th)
    p_ff = 2 * np.pi * np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(th))
    d_ff = 4 * np.pi * np.max(u) / p_ff
    eff = p_ff / res['p_acc'][0]
    return [('resonance', abs(f_res - F_REC) / F_REC < 0.05,
             'S11 minimum at %.3f GHz (expected %.2f GHz +-5 %%)' % (f_res / 1e9, F_REC / 1e9)),
            ('Dmax', abs(d_ff - 3.28) / 3.28 < 0.05, '%.3f (expected 3.28 +-5 %%)' % d_ff),
            ('efficiency', abs(eff - 1) < 0.05, 'P_rad/P_acc = %.3f (expected 1 +-5 %%)' % eff)]
