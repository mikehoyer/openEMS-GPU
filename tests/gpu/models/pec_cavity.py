"""PEC cavity, dielectric block, E and H sources with delays, voltage, current, E and H probes, full TD Et/Ht dumps; NrTS 2000.

The first end-to-end GPU model (validation rung V2). A closed PEC box on a
mildly graded, non-power-of-two mesh with a lossy dielectric block. Two
excitations: an E source on a single edge and a delayed H source on a short
line. Probes: E and H field points, a voltage line and a current loop.
Dumps: full-volume E and H without interpolation (HDF5), plus a cell
interpolated E plane.

Cases change the excitation:
  soft    soft E and H sources, Gaussian pulse (default)
  hard    hard E and H sources, Gaussian pulse
  custom  soft sources, custom signal (a modulated, windowed sine)
  dirac   soft sources, Dirac pulse
  step    soft sources, step
"""

import numpy as np

CASES = ['soft', 'hard', 'custom', 'dirac', 'step']

F0, FC = 4e9, 3e9           # Gauss center and 20 dB cutoff half-width
F_MAX = F0 + FC
NRTS = 2000


def lines(n, length, grade):
    """n lines from 0 to length, spacing growing linearly by 'grade' overall.
    Rounded to 1 um: Write2XML keeps 7 digits of a primitive's coordinates,
    so a zero-thickness box placed on an unrounded line would miss it."""
    w = 1 + grade * np.linspace(0, 1, n - 1)
    return np.round(np.concatenate([[0], np.cumsum(w)]) * length / w.sum(), 3)


def build(case='soft'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=NRTS, EndCriteria=0)
    if case in ('soft', 'hard'):
        fdtd.SetGaussExcite(F0, FC)
    elif case == 'custom':
        # 3 GHz carrier in a sin^2 window of 1 ns
        fdtd.SetCustomExcite('sin(2*pi*3e9*t)*(t<1e-9)*sin(pi*t/1e-9)^2', 3e9, F_MAX)
    elif case == 'dirac':
        fdtd.SetDiracExcite(F_MAX)
    elif case == 'step':
        fdtd.SetStepExcite(F_MAX)
    else:
        raise ValueError(case)
    fdtd.SetBoundaryCond(['PEC'] * 6)

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    x, y, z = lines(23, 40, 0.5), lines(19, 30, -0.3), lines(29, 50, 0.8)
    grid.SetLines('x', x)
    grid.SetLines('y', y)
    grid.SetLines('z', z)

    mat = csx.AddMaterial('block', epsilon=4.5, kappa=0.02)
    mat.AddBox([x[3], y[4], z[5]], [x[9], y[12], z[14]], priority=10)

    hard = case == 'hard'
    e = csx.AddExcitation('exc_E', exc_type=1 if hard else 0, exc_val=[0, 0, 1])
    e.AddBox([x[15], y[9], z[18]], [x[15], y[9], z[19]], priority=5)
    h = csx.AddExcitation('exc_H', exc_type=3 if hard else 2, exc_val=[1, 0, 0],
                          delay=0.25e-9)
    h.AddBox([x[6], y[14], z[20]], [x[8], y[14], z[20]], priority=5)

    csx.AddProbe('e_pt', p_type=2).AddPoint([x[11], y[5], z[9]])
    csx.AddProbe('h_pt', p_type=3).AddPoint([x[11], y[5], z[9]])
    csx.AddProbe('ut', p_type=0).AddBox([x[12], y[7], z[4]], [x[12], y[7], z[16]])
    csx.AddProbe('it', p_type=1, norm_dir=2).AddBox([x[10], y[5], z[12]], [x[16], y[11], z[12]])

    full = ([x[0], y[0], z[0]], [x[-1], y[-1], z[-1]])
    csx.AddDump('Et', dump_type=0, dump_mode=0, file_type=1).AddBox(*full)
    csx.AddDump('Ht', dump_type=1, dump_mode=0, file_type=1).AddBox(*full)
    csx.AddDump('Et_plane', dump_type=0, dump_mode=2, file_type=1).AddBox(
        [x[0], y[0], z[11]], [x[-1], y[-1], z[11]])
    return fdtd, None
