"""PEC cavity filled with two lossy dielectrics, soft E sources, E/voltage probes, an E plane dump; NrTS 3000.

The end-criteria model (G06). The stored energy only decays through the
material conductivity, so the energy ratio RunFDTD watches falls steadily
and crosses an end criterion at a well-defined timestep. The bulk is a
moderately lossy dielectric; a low-loss block decays more slowly, so the
decay is not a single exponential. The mesh is graded and not a power of
two in any direction.

For compare.py it runs a fixed 3000 timesteps (EndCriteria=0), long enough
for the energy to fall by more than 40 dB. tests/gpu/test_endcriteria.py
writes the same model with an end criterion instead, and builds the 'large'
variant (about 1.2 M cells and 1/50 of the loss, for the wall-clock
end-criteria path); 'large' is not a compare.py case.
"""

import numpy as np

CASES = ['default']

F0, FC = 3e9, 2.5e9         # Gauss center and 20 dB cutoff half-width
NRTS = 3000

# lines per direction, and a factor on both conductivities: 'large' decays
# more slowly, so a GPU run spans several of RunFDTD's 4 s progress reports
SIZES = {'default': (37, 29, 43), 'large': (111, 87, 125)}
LOSS = {'default': 1.0, 'large': 0.02}


def lines(n, length, grade):
    """n lines from 0 to length, spacing growing linearly by 'grade' overall,
    rounded to 1 um (see pec_cavity.lines)."""
    w = 1 + grade * np.linspace(0, 1, n - 1)
    return np.round(np.concatenate([[0], np.cumsum(w)]) * length / w.sum(), 3)


def build(case='default'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=NRTS, EndCriteria=0)
    fdtd.SetGaussExcite(F0, FC)
    fdtd.SetBoundaryCond(['PEC'] * 6)

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    nx, ny, nz = SIZES[case]
    x, y, z = lines(nx, 60, 0.4), lines(ny, 45, -0.25), lines(nz, 70, 0.6)
    grid.SetLines('x', x)
    grid.SetLines('y', y)
    grid.SetLines('z', z)

    def at(a, f):
        return a[int(round(f * (len(a) - 1)))]

    bulk = csx.AddMaterial('bulk', epsilon=2.5, kappa=0.03 * LOSS[case])
    bulk.AddBox([x[0], y[0], z[0]], [x[-1], y[-1], z[-1]], priority=1)
    block = csx.AddMaterial('lowloss', epsilon=4.0, kappa=0.004 * LOSS[case])
    block.AddBox([at(x, 0.55), at(y, 0.2), at(z, 0.3)], [at(x, 0.9), at(y, 0.7), at(z, 0.65)], priority=10)

    ez = csx.AddExcitation('exc_z', exc_type=0, exc_val=[0, 0, 1])
    ez.AddBox([at(x, 0.3), at(y, 0.4), at(z, 0.45)], [at(x, 0.3), at(y, 0.4), at(z, 0.5)], priority=5)
    ex = csx.AddExcitation('exc_x', exc_type=0, exc_val=[1, 0, 0], delay=0.2e-9)
    ex.AddBox([at(x, 0.6), at(y, 0.75), at(z, 0.2)], [at(x, 0.65), at(y, 0.75), at(z, 0.2)], priority=5)

    csx.AddProbe('e_pt', p_type=2).AddPoint([at(x, 0.7), at(y, 0.5), at(z, 0.4)])
    csx.AddProbe('ut', p_type=0).AddBox([at(x, 0.2), at(y, 0.6), at(z, 0.1)], [at(x, 0.2), at(y, 0.6), at(z, 0.9)])
    if case == 'default':
        csx.AddDump('Et_plane', dump_type=0, dump_mode=0, file_type=1).AddBox(
            [x[0], y[0], at(z, 0.5)], [x[-1], y[-1], at(z, 0.5)])
    return fdtd, None


def post(sim_path, case, ctx):
    import os
    d = np.loadtxt(os.path.join(sim_path, 'e_pt'), comments='%')
    return {'e_pt': d[:, 1:]}


def check(res, case):
    e = np.abs(res['e_pt']).max(axis=1)
    n = len(e)
    early, late = e[: n // 3].max(), e[-n // 5:].max()
    ok = late < 0.1 * early
    return [('decay', ok, 'late/early peak |E| %.3g (lossy cavity: expected < 0.1)' % (late / early))]
