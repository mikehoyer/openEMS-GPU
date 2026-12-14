"""Lumped RLC elements (LumpedRLC extension): series RLC and parallel RLC with L, in a CurvePort loop, MUR or PML_8; NrTS 8000.

The loop of python/Tests/LumpedRLC.py: a 50 Ohm CurvePort and the element
2 mm apart, joined by PEC wires. L = 10 nH and C = 2.53 pF resonate at 1 GHz;
'series' uses R = 10 Ohm in series (Engine_Ext_LumpedRLC's series branch),
'parallel' R = 1 kOhm, L and C in parallel (the parallel branch with L; R and
C alone would be folded into the operator). The check only makes sure the
element is there: the input impedance has its resonance within 15 % of 1 GHz,
a minimum for the series and a maximum for the parallel circuit (the loop's
own inductance moves it a few percent).

'series' and 'parallel' close the box with MUR, as LumpedRLC.py does. The
'_pml' cases are the same circuits in PML_8 (the box grown by 8 of its
3 mm outer cells per side), so the RLC extension runs on an engine without
Mur, next to the UPML. 'overlap_pml' is a series element three edges wide
(y = -0.5, 0, 0.5 mm) with a second series element (R = 20 Ohm) on the
same three edges: six entries on three field values. The CPU reads every
value before it writes any and the second element's entries write last, so
it decides the field; the first one's state still runs. That checks the
shared-edge rule of a GPU engine end to end. 'rc_pml' is LumpedRLC.py's
test 5, a parallel RC (R = 100 Ohm, C = 1.59 pF, corner at 1 GHz): no RLC
entries, both parts folded into the operator coefficients; its check is
|Zin| within 15 % of the RC's own at 0.5 and 1 GHz (the loop adds ~j15 Ohm).
"""

import numpy as np

from _mesh import graded

CASES = ['series', 'parallel', 'series_pml', 'parallel_pml', 'overlap_pml', 'rc_pml']

F0 = 1e9
L_VAL = 10e-9
C_VAL = 1 / ((2 * np.pi * F0) ** 2 * L_VAL)
FREQ = np.linspace(0.5e9, 2e9, 151)
R_RC = 100.0
C_RC = 1 / (2 * np.pi * F0 * R_RC)


def build(case='series'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    from openEMS.ports import CurvePort

    pml = case.endswith('_pml')
    kind = case.split('_')[0]
    fdtd = openEMS(NrTS=8000, EndCriteria=0)
    fdtd.SetGaussExcite(1.25e9, 0.75e9)
    fdtd.SetBoundaryCond(['PML_8' if pml else 'MUR'] * 6)

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    loop_w, loop_h, small = 2.0, 1.0, 0.05
    grow = 8 * 3 if pml else 0     # room for 8 PML cells of the 3 mm outer mesh
    grid.SetLines('x', graded(-1, loop_w + 1, 0.5, 12 + grow, ratio=1.4, dmax=3, lo_outer=-10 - grow))
    grid.SetLines('y', graded(-1, 1, 0.5, 11 + grow, ratio=1.4, dmax=3))
    # one cell across the port: a longer CurvePort adds a zero-length PEC curve
    grid.SetLines('z', graded(-1, loop_h + 1, 1.0, 11 + grow, ratio=1.4, dmax=3))

    port = CurvePort(csx, 1, R=50, start=[0, 0, 0], stop=[0, 0, loop_h], excite=1)
    conn = csx.AddMetal('connections')
    conn.AddCurve([[0, loop_w], [0, 0], [0, 0]])
    conn.AddCurve([[0, loop_w], [0, 0], [loop_h, loop_h]])

    if kind == 'overlap':
        # three edges wide; the second element's entries come last
        for name, r in (('rlc', 10.0), ('rlc2', 20.0)):
            e = csx.AddLumpedElement(name, ny='z', caps=False, R=r, L=L_VAL, C=C_VAL, LEtype=1)
            e.AddBox([loop_w - small, -0.6, 0], [loop_w + small, 0.6, loop_h], priority=20)
        return fdtd, port
    if kind == 'rc':
        e = csx.AddLumpedElement('rc', ny='z', caps=False, R=R_RC, C=C_RC, LEtype=0)
    elif kind == 'series':
        e = csx.AddLumpedElement('rlc', ny='z', caps=False, R=10.0, L=L_VAL, C=C_VAL, LEtype=1)
    else:
        e = csx.AddLumpedElement('rlc', ny='z', caps=False, R=1000.0, L=L_VAL, C=C_VAL, LEtype=0)
    e.AddBox([loop_w - small, -small, 0], [loop_w + small, small, loop_h], priority=20)
    return fdtd, port


def post(sim_path, case, port):
    port.CalcPort(sim_path, FREQ)
    return {'zin': port.uf_tot / port.if_tot}


def check(res, case):
    if case.startswith('rc'):
        out = []
        for f in (0.5e9, 1e9):
            i = np.argmin(np.abs(FREQ - f))
            z_rc = abs(1 / (1 / R_RC + 2j * np.pi * FREQ[i] * C_RC))
            z = abs(res['zin'][i])
            out.append(('|Zin| at %g GHz' % (f / 1e9), abs(z - z_rc) <= 0.15 * z_rc,
                        '%.1f Ohm, parallel RC %.1f Ohm (+-15 %%)' % (z, z_rc)))
        return out
    series = not case.startswith('parallel')
    z = np.abs(res['zin'])
    i = np.argmin(z) if series else np.argmax(z)
    f = FREQ[i]
    ok = abs(f - F0) / F0 <= 0.15
    return [('resonance', ok, '%s of |Zin| %.1f Ohm at %.3f GHz (expected 1 GHz +-15 %%)'
             % ('minimum' if series else 'maximum', z[i], f / 1e9))]
