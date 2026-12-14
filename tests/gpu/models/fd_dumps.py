"""Frequency-domain field dumps of every kind (types 10-15, none/node/cell, sub-sampled, VTK) on a graded mesh; NrTS 1500.

For the GPU engine's FD dumps (G12). A lossy dielectric block and a magnetic
block in a box with MUR, PEC and PML_8 walls, a soft E source, a graded mesh
(so the interpolation weights differ from line to line), three frequencies.

Cases:
  device  E and H dumps the GPU engine accumulates on the device: no, node
          and cell interpolation over the whole grid (every boundary
          branch of the interpolation), a sub-box, a plane, a dump with a
          start time, and a VTK file.
  host    dumps it accumulates on the host through the mirror: J, rot(H), D
          and B, a sub-sampled E box and an H box with an optimal
          resolution.
Each run's log names the path of each dump at --verbose=1 (test_fd.py
checks them). Physics check: every dump file holds finite FD data that is
not all zero.
"""

import glob
import os

import numpy as np

from _mesh import graded

CASES = ['device', 'host']
VERBOSE = 1
FREQ = [3e9, 6.5e9, 9e9]

# name: (dump_type, dump_mode, file_type, sub box (None: the whole grid), extra keywords)
DUMPS = {
    'device': {
        'Ef_none': (10, 0, 1, None, {}),
        'Ef_node': (10, 1, 1, None, {}),
        'Ef_cell': (10, 2, 1, None, {}),
        'Hf_none': (11, 0, 1, None, {}),
        'Hf_node': (11, 1, 1, None, {}),
        'Hf_cell': (11, 2, 1, None, {}),
        'Ef_sub': (10, 1, 1, ([-4, -3, 1], [5, 6, 7]), {}),
        'Hf_plane': (11, 2, 1, ([-20, -20, 3.5], [20, 20, 3.5]), {}),
        'Ef_late': (10, 1, 1, ([-6, -6, 0], [6, 6, 8]), {}),
        'Ef_vtk': (10, 1, 0, ([-2, -2, 2], [2, 2, 4]), {}),
    },
    'host': {
        'Jf_node': (12, 1, 1, None, {}),
        'rotHf_node': (13, 1, 1, None, {}),
        'Df_cell': (14, 2, 1, None, {}),
        'Bf_node': (15, 1, 1, None, {}),
        'Ef_subsampled': (10, 1, 1, None, {'sub_sampling': [2, 2, 3]}),
        'Hf_optres': (11, 2, 1, ([-8, -8, 0], [8, 8, 9]), {'opt_resolution': [2.5, 2.5, 2.5]}),
    },
}
LATE = {'Ef_late': 0.6e-9}     # StartTime, written by patch_xml


def build(case='device'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=1500, EndCriteria=0)
    fdtd.SetGaussExcite(6e9, 4e9)
    fdtd.SetBoundaryCond(['MUR', 'MUR', 'PEC', 'PML_8', 'MUR', 'MUR'])

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    lines = {'x': graded(-5, 5, 1.0, 13, ratio=1.3, dmax=2.5),
             'y': graded(-4, 4, 0.8, 11, ratio=1.25, dmax=2.0),
             'z': [0, 0.5, 1.1, 1.8, 2.5, 3.2, 3.9, 4.6, 5.3, 6.0, 6.9, 8.0, 9.4, 11.0]}
    for ax, ln in lines.items():
        grid.SetLines(ax, ln)

    csx.AddMaterial('lossy', epsilon=3.5, kappa=0.08).AddBox([-3, -2, 1], [2, 3, 4])
    csx.AddMaterial('magnetic', epsilon=2.0, mue=2.5).AddBox([2.5, -3, 2], [6, 1, 5.5])
    exc = csx.AddExcitation('src', exc_type=0, exc_val=[0, 0.3, 1])
    exc.AddBox([-1, 0.8, 2.1], [-1, 0.8, 3.5])

    lo = [lines[a][0] for a in 'xyz']
    hi = [lines[a][-1] for a in 'xyz']
    for name, (dtype, mode, ftype, box, kw) in DUMPS[case].items():
        d = csx.AddDump(name, dump_type=dtype, dump_mode=mode, file_type=ftype, frequency=FREQ, **kw)
        start, stop = box if box else (lo, hi)
        d.AddBox(start, stop)
    return fdtd, None


def patch_xml(root, case):
    for el in root.iter('DumpBox'):
        if el.get('Name') in LATE:
            el.set('StartTime', repr(LATE[el.get('Name')]))


def post(sim_path, case, ctx):
    import h5py
    out = {}
    for name in DUMPS[case]:
        f = os.path.join(sim_path, name + '.h5')
        if not os.path.exists(f):
            out[name] = np.array([len(glob.glob(os.path.join(sim_path, name + '_f=*.vtr')))], dtype=float)
            continue
        with h5py.File(f, 'r') as h:
            g = h['FieldData/FD']
            vals = []
            for k in sorted(g):
                a = g[k][()]
                if a.dtype.names:   # compound {r, i}, if h5py does not map it to complex
                    a = a['r'] + 1j * a['i']
                vals.append(np.max(np.abs(a)))
            out[name] = np.array(vals)
    return out


def check(res, case):
    out = []
    for name in DUMPS[case]:
        v = res[name]
        if DUMPS[case][name][2] == 0:     # VTK: 21 phases + abs + arg per frequency
            out.append((name, v[0] == 23 * len(FREQ), '%d VTK files' % v[0]))
        else:
            out.append((name, len(v) == len(FREQ) and np.all(np.isfinite(v)) and np.all(v > 0),
                        'max |FD| per frequency %s' % ', '.join('%.3g' % x for x in v)))
    return out
