"""TESTSUITE/enginetests/engine_compare.m in Python: 27x11x33 cavity, MUR/PML_8/PMC/PEC, dielectric, NrTS 1000, full Et/Ht dumps.

Same mesh, boundaries, excitation curve, probes, material box and dumps as
the Octave test (the indices below are its 1-based floor(end*k/3) choices
minus one). Case 'pml' replaces the MUR face with PML_8.
"""

import numpy as np

CASES = ['mur', 'pml']


def build(case='mur'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    a, b, d = 5e-2, 2e-2, 6e-2
    f_start, f_stop = 1e9, 10e9

    fdtd = openEMS(NrTS=1000, EndCriteria=0)
    fdtd.SetGaussExcite((f_stop - f_start) / 2, (f_stop - f_start) / 2)
    fdtd.SetBoundaryCond(['MUR' if case == 'mur' else 'PML_8', 'PML_8', 'PMC', 'PEC', 'PEC', 'PEC'])

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1)
    x, y, z = np.linspace(0, a, 27), np.linspace(0, b, 11), np.linspace(0, d, 33)
    grid.SetLines('x', x)
    grid.SetLines('y', y)
    grid.SetLines('z', z)

    # floor(end*2/3) -> 18, 7, 22 (1-based)
    i, j, k = 17, 6, 21
    exc = csx.AddExcitation('excite1', exc_type=0, exc_val=[1, 1, 1])
    exc.AddCurve([[x[i], x[i + 1]], [y[j], y[j + 1]], [z[k], z[k + 1]]], priority=0)

    # floor(end*1/3) -> 9, 3, 11 (1-based)
    p = [x[8], y[2], z[10]]
    csx.AddProbe('E_probe', p_type=2).AddPoint(p)
    csx.AddProbe('H_probe', p_type=3).AddPoint(p)

    mat = csx.AddMaterial('RO4350B', epsilon=3.66)
    mat.AddBox([x[2], y[2], z[2]], [x[4], y[3], z[5]], priority=100)

    full = ([x[0], y[0], z[0]], [x[-1], y[-1], z[-1]])
    csx.AddDump('Et', dump_type=0, dump_mode=0, file_type=1).AddBox(*full)
    csx.AddDump('Ht', dump_type=1, dump_mode=0, file_type=1).AddBox(*full)
    return fdtd, None
