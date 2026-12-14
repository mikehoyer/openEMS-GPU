"""Mesh helpers shared by the comparison models."""

import numpy as np


def graded(lo, hi, d, outer, ratio=1.3, dmax=2.0, lo_outer=None):
    """Lines of spacing d over [lo, hi], then growing by ratio up to dmax until
    they pass -outer (or lo_outer) and +outer. Rounded to 1e-4 drawing units:
    Write2XML keeps 7 significant digits of a primitive's coordinates, so a
    zero-thickness primitive meant to sit on an unrounded line can miss it."""
    lo_outer = -outer if lo_outer is None else lo_outer
    ln = list(np.round(np.arange(lo, hi + d / 2, d), 4))
    x, s = ln[0], d
    while x > lo_outer:
        s = min(s * ratio, dmax)
        x -= s
        ln.insert(0, round(x, 4))
    x, s = ln[-1], d
    while x < outer:
        s = min(s * ratio, dmax)
        x += s
        ln.append(round(x, 4))
    return ln
