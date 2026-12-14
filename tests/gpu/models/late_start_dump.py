"""Dumps and a probe that start late (StartTime > 0), MUR box with a dielectric block; NrTS 2000.

For the GPU host mirror (G08): a field the processing reads for the first time
only after the footprint was recorded must still come out right. A soft E
source and a lossy block in a MUR-terminated air box (1 mm cells, so a
timestep is about 1.93 ps and the run 3.9 ns). Dumps:
  Et_late   full E volume of a sub-box, no interpolation, from 1.5 ns
  Ht_window H plane, cell interpolated, from 1.0 ns to 2.5 ns
  Et_early  E plane from t = 0, for contrast
and an E probe from 2.0 ns. The Python API has no StartTime/StopTime setter,
so patch_xml() writes them into the XML.

Cases: 'default' (MUR walls) and 'pec' (the same box closed by PEC walls,
which the GPU engine can run before its Mur ABC exists; the footprint
logic does not depend on the boundary).
"""

import numpy as np

CASES = ['default', 'pec']

WINDOWS = {'Et_late': (1.5e-9, 0), 'Ht_window': (1.0e-9, 2.5e-9), 'e_late': (2.0e-9, 0)}


def build(case='default'):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=2000, EndCriteria=0)
    fdtd.SetGaussExcite(5e9, 5e9)
    fdtd.SetBoundaryCond(['PEC' if case == 'pec' else 'MUR'] * 6)

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    grid.SetLines('x', np.arange(0, 40.5, 1.0))
    grid.SetLines('y', np.arange(0, 36.5, 1.0))
    grid.SetLines('z', np.arange(0, 32.5, 1.0))

    csx.AddMaterial('block', epsilon=6.0, kappa=0.05).AddBox([22, 5, 4], [33, 18, 14])
    exc = csx.AddExcitation('src', exc_type=0, exc_val=[0, 1, 1])
    exc.AddBox([12, 20, 15], [12, 22, 17])

    csx.AddDump('Et_late', dump_type=0, dump_mode=0, file_type=1).AddBox([18, 2, 2], [36, 30, 20])
    csx.AddDump('Ht_window', dump_type=1, dump_mode=2, file_type=1).AddBox([0, 0, 10], [40, 36, 10])
    csx.AddDump('Et_early', dump_type=0, dump_mode=0, file_type=1).AddBox([0, 18, 0], [40, 18, 32])
    csx.AddProbe('e_late', p_type=2).AddPoint([30, 10, 9])
    csx.AddProbe('e_all', p_type=2).AddPoint([30, 10, 9])
    return fdtd, None


def patch_xml(root, case):
    for tag in ('DumpBox', 'ProbeBox'):
        for el in root.iter(tag):
            if el.get('Name') in WINDOWS:
                start, stop = WINDOWS[el.get('Name')]
                el.set('StartTime', repr(start))
                el.set('StopTime', repr(stop))


def post(sim_path, case, ctx):
    import h5py
    out = {}
    for name in ('Et_late', 'Ht_window', 'Et_early'):
        with h5py.File('%s/%s.h5' % (sim_path, name), 'r') as f:
            out[name + '_times'] = np.array(sorted(float(d.attrs['time'][0])
                                                   for d in f['FieldData/TD'].values()))
    out['e_late_t0'] = np.loadtxt(sim_path + '/e_late', comments='%')[0, 0]
    return out


def check(res, case):
    out = []
    for name, (start, stop) in WINDOWS.items():
        t = res[name + '_times'] if name != 'e_late' else np.array([res['e_late_t0']])
        ok = t.min() >= start * (1 - 1e-3) and t.min() < start + 50e-12 \
            and (stop == 0 or t.max() <= stop * (1 + 1e-3))
        out.append((name, ok, 'samples from %.3f ns%s (window %.2f..%s ns)' % (
            t.min() * 1e9, '' if name == 'e_late' else ' to %.3f ns' % (t.max() * 1e9),
            start * 1e9, '%.2f' % (stop * 1e9) if stop else 'end')))
    return out
