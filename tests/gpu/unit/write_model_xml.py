#!/usr/bin/env python3
"""Write openEMS XML files of model-zoo cases, for C++ tests that load them.

  write_model_xml.py --out DIR SPEC...

SPEC is MODEL[:CASE] from tests/gpu/models (as compare.py --model takes it,
written exactly as compare.py writes it), or bench_box:MCELLS for the
throughput box (--nrts, --nf2ff). Each lands in DIR/MODEL[_CASE].xml. Run it with the prefix's
venv python from outside python/.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GPU_TESTS = os.path.dirname(HERE)
sys.path.insert(0, GPU_TESTS)
sys.path.insert(0, os.path.join(GPU_TESTS, 'models'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--nrts', type=int, default=2000, help='timesteps of bench_box (default %(default)s)')
    ap.add_argument('--nf2ff', type=int, default=0, metavar='F',
                    help='bench_box: add an NF2FF box recording F frequencies (file bench_box_M_nf2ffF.xml)')
    ap.add_argument('specs', nargs='+')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import compare
    for spec in args.specs:
        name, _, case = spec.partition(':')
        if name == 'bench_box':
            import bench_box
            path = os.path.join(args.out, 'bench_box_%s%s.xml' % (case or '12',
                                                                  '_nf2ff%d' % args.nf2ff if args.nf2ff else ''))
            fdtd, lines = bench_box.build(float(case or 12), args.nrts, args.nf2ff)
            fdtd.Write2XML(path)
            print('%s: %dx%dx%d lines' % (path, *lines))
            continue
        cases = compare.model_cases(name)
        case = case or cases[0]
        if case not in cases:
            sys.exit('%s has no case %r (cases: %s)' % (name, case, ', '.join(cases)))
        path = os.path.join(args.out, name + ('' if case == 'default' else '_' + case) + '.xml')
        compare.write_model_xml(name, case, path)
        print(path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
