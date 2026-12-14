"""Drude/Lorentz electric-material block in an open box (MUR/PML_8/PEC/PMC), soft Ez source, E probes, an E plane dump; NrTS 2500.

The voltage ADE of Operator_Ext_LorentzMaterial on its own, without the
conducting sheet: a block of dispersive material fills the lower-x part of
a graded, non-power-of-two grid. It starts on the x-min MUR face line and
covers the neighbour line the Mur face reads (on the face line itself the
tangential VI is 0, so those components carry the CPU's inactive
coefficients), and it reaches into the z-min PML_8, so the ADE also runs on
UPML cells, around the fused core update. The main source sits in air
beside the block; one E probe is inside the block, one in air.

Cases:
  drude    order 1, Drude (eps_plasma 8 GHz, eps_relax 0.5 ns)
  lorentz  order 1, Lorentz (eps_plasma 5 GHz, pole 3 GHz, eps_relax 1 ns):
           the volt_Lor_ADE term
  multi    two materials: an order-2 one (order 0 a Lorentz pole, order 1
           a Drude term) and, in a sub-box at higher priority, an
           anisotropic order-1 Drude (no x component). The order lists then
           differ (order 0: both materials, with the pole flag on for all
           of them; order 1: the first only), cells sit in both orders, and
           the anisotropic one has inactive components. A second soft
           source inside the block adds to edges the ADE subtracts from in
           the same apply phase (dispersive first, excitation last, as the
           priorities order them).

The check: the run stays finite and, in the cases without a source inside
the block, the field in the block is weaker than at the point in air
(below the plasma frequency the block mostly reflects).
"""

import numpy as np

CASES = ['drude', 'lorentz', 'multi']
VERBOSE = 1     # the GPU log names the dispersive extension and its size

F0, FC = 3e9, 3e9
NRTS = 2500


def lines(n, length, grade):
    """n lines from 0 to length, spacing growing linearly by 'grade' overall,
    rounded to 1 um (see pec_cavity.lines)."""
    w = 1 + grade * np.linspace(0, 1, n - 1)
    return np.round(np.concatenate([[0], np.cumsum(w)]) * length / w.sum(), 3)


def lorentz_material(csx, name, order):
    from CSXCAD.CSProperties import CSPropLorentzMaterial
    m = CSPropLorentzMaterial(csx.GetParameterSet(), order=order)
    m.SetName(name)
    csx.AddProperty(m)
    return m


def build(case='drude'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=NRTS, EndCriteria=0)
    fdtd.SetGaussExcite(F0, FC)
    fdtd.SetBoundaryCond(['MUR', 'PML_8', 'PEC', 'PMC', 'PML_8', 'PEC'])

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    x, y, z = lines(43, 66, 0.3), lines(29, 42, -0.2), lines(37, 54, 0.25)
    grid.SetLines('x', x)
    grid.SetLines('y', y)
    grid.SetLines('z', z)

    def at(a, f):
        return a[int(round(f * (len(a) - 1)))]

    blk = ([x[0], at(y, 0.2), z[0]], [at(x, 0.4), at(y, 0.8), at(z, 0.6)])
    if case == 'drude':
        m = lorentz_material(csx, 'drude', 1)
        m.SetDispersiveMaterialProperty(0, eps_plasma=8e9, eps_relax=0.5e-9)
        m.AddBox(*blk, priority=10)
    elif case == 'lorentz':
        m = lorentz_material(csx, 'lorentz', 1)
        m.SetDispersiveMaterialProperty(0, eps_plasma=5e9, eps_pole_freq=3e9, eps_relax=1e-9)
        m.AddBox(*blk, priority=10)
    else:
        a = lorentz_material(csx, 'lor_drude', 2)
        a.SetDispersiveMaterialProperty(0, eps_plasma=4e9, eps_pole_freq=2.5e9, eps_relax=2e-9)
        a.SetDispersiveMaterialProperty(1, eps_plasma=6e9, eps_relax=0.7e-9)
        a.AddBox(*blk, priority=10)
        b = lorentz_material(csx, 'aniso_drude', 1)
        b.SetIsotropy(False)
        b.SetDispersiveMaterialProperty(0, eps_plasma=[0.0, 7e9, 5e9], eps_relax=[1e-9, 1e-9, 0.4e-9])
        b.AddBox([at(x, 0.15), at(y, 0.35), at(z, 0.2)], [at(x, 0.55), at(y, 0.6), at(z, 0.45)], priority=20)
        inner = csx.AddExcitation('exc_in', exc_type=0, exc_val=[0.2, 0.1, 0], delay=0.15e-9)
        inner.AddBox([at(x, 0.1), at(y, 0.3), at(z, 0.3)], [at(x, 0.2), at(y, 0.35), at(z, 0.3)], priority=5)

    ez = csx.AddExcitation('exc_z', exc_type=0, exc_val=[0, 0, 1])
    ez.AddBox([at(x, 0.7), at(y, 0.5), at(z, 0.4)], [at(x, 0.7), at(y, 0.5), at(z, 0.5)], priority=5)

    csx.AddProbe('e_in', p_type=2).AddPoint([at(x, 0.25), at(y, 0.5), at(z, 0.45)])
    csx.AddProbe('e_air', p_type=2).AddPoint([at(x, 0.9), at(y, 0.5), at(z, 0.45)])
    csx.AddProbe('ut', p_type=0).AddBox([at(x, 0.3), at(y, 0.5), at(z, 0.1)], [at(x, 0.3), at(y, 0.5), at(z, 0.5)])
    csx.AddDump('Et_plane', dump_type=0, dump_mode=0, file_type=1).AddBox(
        [x[0], y[0], at(z, 0.45)], [x[-1], y[-1], at(z, 0.45)])
    return fdtd, None


def post(sim_path, case, ctx):
    import os
    out = {}
    for p in ('e_in', 'e_air'):
        out[p] = np.loadtxt(os.path.join(sim_path, p), comments='%')[:, 1:]
    return out


def check(res, case):
    e_in, e_air = np.abs(res['e_in']).max(), np.abs(res['e_air']).max()
    finite = bool(np.all(np.isfinite(res['e_in'])) and np.all(np.isfinite(res['e_air'])))
    out = [('finite', finite and e_air > 0, 'peak |E| in air %.3g, in the block %.3g' % (e_air, e_in))]
    if case != 'multi':     # 'multi' has a source inside the block
        out.append(('screened', finite and e_in < 0.5 * e_air,
                    'block/air peak |E| %.3f (expected < 0.5)' % (e_in / e_air if e_air else np.inf)))
    return out
