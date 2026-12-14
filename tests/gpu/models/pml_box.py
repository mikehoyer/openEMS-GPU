"""Empty air box, PML_8 on all six faces, soft point source, 60^3 lines, NrTS 2000.

Validation rung V3 (UPML). A Gaussian E source on one edge near the centre,
E and H field probes inside the box and inside two PML slabs (a face and a
corner), and E/H TD dumps of one plane cutting through the PML.
"""

CASES = ['default']

N = 60          # lines per axis
DELTA = 1.0     # mm, lambda/20 at 15 GHz


def build(case='default'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=2000, EndCriteria=0)
    fdtd.SetGaussExcite(7.5e9, 7.5e9)
    fdtd.SetBoundaryCond(['PML_8'] * 6)

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    ln = [DELTA * i for i in range(N)]
    for ax in 'xyz':
        grid.SetLines(ax, ln)

    # off-centre so that no symmetry hides an indexing error
    c = [27, 31, 29]
    exc = csx.AddExcitation('src', exc_type=0, exc_val=[0, 0, 1])
    exc.AddBox(c, [c[0], c[1], c[2] + DELTA])

    pts = {'mid': [20, 40, 35], 'pml_face': [3, 30, 30], 'pml_corner': [57, 2, 56]}
    for name, p in pts.items():
        csx.AddProbe('e_' + name, p_type=2).AddPoint(p)
        csx.AddProbe('h_' + name, p_type=3).AddPoint(p)

    plane = ([0, 0, c[2]], [ln[-1], ln[-1], c[2]])
    csx.AddDump('Et_z', dump_type=0, dump_mode=0, file_type=1).AddBox(*plane)
    csx.AddDump('Ht_z', dump_type=1, dump_mode=0, file_type=1).AddBox(*plane)
    return fdtd, None
