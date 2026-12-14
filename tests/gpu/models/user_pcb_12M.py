"""12 M-cell two-layer PCB at 978 MHz: conducting-sheet copper, MSL ports, a lumped port, lumped R/C/RLC, PML_8, NF2FF FD at 5 frequencies.

Self-contained user-scale validation model shaped like a realistic
printed-antenna PCB board:

  - 1.6 mm FR4 (eps_r 4.4, tan d 0.02 at 978 MHz) 160 x 120 mm, in the x-y
    plane; every copper shape is a 35 um conducting sheet (the Lorentz ADE
    extension), the ground on the bottom only under the lower half;
  - a 50 Ohm microstrip along x with an MSL port at each end (port 1
    excited, port 2 matched), both on the sheet;
  - a printed dipole on the upper half, fed by a 50 Ohm lumped port
    (port 3) across its 2 mm gap;
  - a stub ending in a series R-L-C to ground (the lumped RLC extension), a
    1 kOhm shunt resistor and a 2 pF shunt capacitor across the FR4 (both
    folded into the operator), a current probe on the stub and one on a
    dipole arm;
  - Gaussian excitation 978 MHz +- 245 MHz (as the user's), PML_8 on all
    faces, an NF2FF box recording E and H in the frequency domain at 5
    frequencies 0.90..1.06 GHz (dump types 10/11, accumulated on the device);
  - graded mesh: 0.5 mm over the board, 0.4 mm through the FR4, growing to
    3-4 mm in the air: 389 x 309 x 101 lines, 12.1 M cells.

NrTS 3000 for compare.py (the plan's bitwise rung); test_user_scale.py runs
it for 100k steps and with the end criteria. The physics checks only judge
a run long enough for the excitation to have passed (3 excitation lengths):
passivity |S11|^2+|S21|^2+|S31|^2 <= 1 at every frequency, at least 5 % of
the power dissipated or radiated at 978 MHz, a transmitting but loaded line
(-15 dB < S21 < -0.5 dB: the 2 pF shunt is 81 Ohm at 978 MHz and the RLC
series RLC 25-20j Ohm, so the line is far from matched there; the 100k-step
run gives S11 -5.8 dB, S21 -5.2 dB) and an NF2FF directivity between 1 and
10.
"""

import os

import numpy as np

CASES = ['default']
VERBOSE = 1     # the GPU engine logs where each FD dump accumulates
END_CRITERIA = 1e-5     # -50 dB, as the user's runs (test_user_scale.py endcrit)

UNIT = 1e-3
F0 = 978e6
C0 = 299792458.0
H_SUB, ER_SUB, TAND_SUB = 1.6, 4.4, 0.02
COPPER, THICK = 56e6, 35e-6
BOARD_X, BOARD_Y = 80.0, 60.0           # half sizes
W50 = 3.0                               # 50 Ohm on 1.6 mm FR4
Y_LINE, Y_DIP = -35.0, 30.0
DIP_ARM, DIP_W, GAP = 61.0, 4.0, 2.0
NF2FF_FREQ = [0.90e9, 0.94e9, 0.978e9, 1.02e9, 1.06e9]
FREQ = np.linspace(0.90e9, 1.06e9, 81)
THETA = np.arange(0.0, 181.0, 5.0)
PHI = np.arange(0.0, 360.0, 10.0)


def _grow(edge, sign, d, pad, dmax=4.0, ratio=1.25):
    """Lines leaving edge in direction sign, starting at spacing d and
    growing by ratio up to dmax, until pad is covered."""
    ln, x, s = [], edge, d
    while abs(x - edge) < pad:
        s = min(s * ratio, dmax)
        x += sign * s
        ln.append(round(x, 4))
    return ln


def _graded(lo, hi, d, pad):
    """d-spaced lines over [lo, hi], graded out to pad on both sides; rounded
    to 1e-4 (Write2XML keeps 7 significant digits of a primitive)."""
    ln = list(np.round(np.arange(lo, hi + d / 2, d), 4))
    return sorted(set(ln + _grow(lo, -1, d, pad) + _grow(hi, 1, d, pad)))


def mesh_lines():
    pad = 100.0                             # about lambda/3 of air to the PML
    x = _graded(-BOARD_X - 2, BOARD_X + 2, 0.5, pad)
    y = _graded(-BOARD_Y - 2, BOARD_Y + 2, 0.5, pad)
    # 0.4 mm through the FR4, 0.5 mm for 4 mm above and below, then graded
    # to 3 mm (the board normal is the short axis)
    zb = list(np.round(np.linspace(-H_SUB, 0, 5), 4))
    za = list(np.round(np.arange(0.5, 4.01, 0.5), 4))
    zu = list(np.round(-H_SUB - np.arange(0.5, 4.01, 0.5), 4))
    z = zb + za + zu + _grow(za[-1], 1, 0.5, pad + 6, 3.0) + _grow(zu[-1], -1, 0.5, pad + 6, 3.0)
    return x, y, sorted(set(z))


def build(case='default'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=3000, EndCriteria=0)
    fdtd.SetGaussExcite(F0, 0.25 * F0)
    fdtd.SetBoundaryCond(['PML_8'] * 6)

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(UNIT)
    x, y, z = mesh_lines()
    grid.SetLines('x', x)
    grid.SetLines('y', y)
    grid.SetLines('z', z)

    fr4 = csx.AddMaterial('fr4', epsilon=ER_SUB, kappa=2 * np.pi * F0 * 8.854e-12 * ER_SUB * TAND_SUB)
    fr4.AddBox([-BOARD_X, -BOARD_Y, -H_SUB], [BOARD_X, BOARD_Y, 0], priority=1)
    cu = csx.AddConductingSheet('copper', conductivity=COPPER, thickness=THICK)

    # ground under the lower half (the microstrip side)
    cu.AddBox([-BOARD_X, -BOARD_Y, -H_SUB], [BOARD_X, -5.0, -H_SUB], priority=10)

    # microstrip line with an MSL port at each end (the ports draw their own strip)
    xs, lp = BOARD_X - 10.0, 20.0
    p1 = fdtd.AddMSLPort(1, cu, [-xs, Y_LINE - W50 / 2, 0], [-xs + lp, Y_LINE + W50 / 2, -H_SUB], 'x', 'z',
                         excite=1, FeedShift=5.0, MeasPlaneShift=lp, Feed_R=50, priority=20)
    p2 = fdtd.AddMSLPort(2, cu, [xs, Y_LINE - W50 / 2, 0], [xs - lp, Y_LINE + W50 / 2, -H_SUB], 'x', 'z',
                         MeasPlaneShift=lp, Feed_R=50, priority=20)
    cu.AddBox([-xs + lp, Y_LINE - W50 / 2, 0], [xs - lp, Y_LINE + W50 / 2, 0], priority=10)

    # stub from the line to a series R-L-C to ground (lumped RLC extension)
    cu.AddBox([-0.5, Y_LINE + W50 / 2, 0], [0.5, -16.0, 0], priority=10)
    cu.AddBox([-1.5, -18.0, 0], [1.5, -16.0, 0], priority=10)
    rlc = csx.AddLumpedElement('Rstub', ny=2, caps=True, R=25.0, L=2e-9, C=5e-12, LEtype=1)
    rlc.AddBox([-0.5, -17.5, -H_SUB], [0.5, -16.5, 0], priority=30)
    # a shunt resistor and a shunt capacitor across the FR4 (operator-folded)
    rsh = csx.AddLumpedElement('Rshunt', ny=2, caps=True, R=1000.0)
    rsh.AddBox([30.0, Y_LINE - 0.5, -H_SUB], [31.0, Y_LINE + 0.5, 0], priority=30)
    csh = csx.AddLumpedElement('Cshunt', ny=2, caps=True, C=2e-12)
    csh.AddBox([-31.0, Y_LINE - 0.5, -H_SUB], [-30.0, Y_LINE + 0.5, 0], priority=30)

    # printed dipole on the upper half, lumped port across its gap
    for s in (-1, 1):
        x0, x1 = sorted((s * GAP / 2, s * (GAP / 2 + DIP_ARM)))
        cu.AddBox([x0, Y_DIP - DIP_W / 2, 0], [x1, Y_DIP + DIP_W / 2, 0], priority=10)
    p3 = fdtd.AddLumpedPort(3, 50, [-GAP / 2, Y_DIP - DIP_W / 2, 0], [GAP / 2, Y_DIP + DIP_W / 2, 0], 'x',
                            excite=0, priority=30)

    for name, p0, p1_, n in (('I_stub', [-2.0, -25.0, -0.8], [2.0, -25.0, 0.8], 1),
                             ('I_arm', [30.0, Y_DIP - 4.0, -0.8], [30.0, Y_DIP + 4.0, 0.8], 0)):
        pr = csx.AddProbe(name, p_type=1, norm_dir=n)
        pr.AddBox(p0, p1_)

    nf2ff = fdtd.CreateNF2FFBox(frequency=NF2FF_FREQ)
    return fdtd, ((p1, p2, p3), nf2ff)


def _sim_time(sim):
    """Time of the last sample in port 1's voltage probe, and the excitation length."""
    t = np.loadtxt(os.path.join(sim, 'port_ut_1A'), comments='%', usecols=0)
    e = np.loadtxt(os.path.join(sim, 'et'), comments='%', usecols=0)
    return float(t[-1]), float(e[-1])


def post(sim, case, ctx):
    ports, nf2ff = ctx
    for p in ports:
        p.CalcPort(sim, FREQ, ref_impedance=50)
    p1 = ports[0]
    out = {'S11': p1.uf_ref / p1.uf_inc, 'S21': ports[1].uf_ref / p1.uf_inc,
           'S31': ports[2].uf_ref / p1.uf_inc, 'Zin': p1.uf_tot / p1.if_tot}
    from openEMS.ports import UI_data
    for name in ('I_stub', 'I_arm'):
        out[name] = UI_data([name], sim, FREQ).ui_f_val[0] / p1.uf_inc
    r = nf2ff.CalcNF2FF(sim, NF2FF_FREQ, THETA, PHI, read_cached=False)
    out['E_norm'] = np.array(r.E_norm)
    out['Dmax'] = np.ravel(r.Dmax)
    out['Prad'] = np.ravel(r.Prad)
    out['t_end'], out['t_exc'] = _sim_time(sim)
    return out


def check(res, case):
    t_end, t_exc = float(res['t_end']), float(res['t_exc'])
    if t_end < 3 * t_exc:
        return [('long enough', True, 'ran %.3g s < 3 excitation lengths (%.3g s): physics not judged'
                 % (t_end, 3 * t_exc))]
    k = int(np.argmin(np.abs(FREQ - F0)))
    s11, s21, s31 = (np.abs(res[k_]) for k_ in ('S11', 'S21', 'S31'))
    pw = s11 ** 2 + s21 ** 2 + s31 ** 2
    s21db = 20 * np.log10(s21[k])
    d = float(res['Dmax'][2])
    return [('passive', np.max(pw) <= 1.0, 'max |S11|^2+|S21|^2+|S31|^2 = %.4f (limit 1)' % np.max(pw)),
            ('lossy', 1 - pw[k] >= 0.05, '%.3f of the incident power dissipated or radiated at 978 MHz '
             '(the shunt R and the RLC stub: at least 0.05)' % (1 - pw[k])),
            ('line', -15 < s21db < -0.5, 'S21 %.2f dB at 978 MHz (a loaded line: -15..-0.5)' % s21db),
            ('Dmax', 1 <= d <= 10, 'Dmax %.2f at 978 MHz (expected 1..10)' % d)]
