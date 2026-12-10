"""Reference spin models of Kim and Polkovnikov (arXiv:2308.09745), to validate the AGP tools.

c-XXZ (their Eq. 7): an open XXZ chain of sites 2..L coupled to one boundary spin (site 1),

    H = (1/2) sum_{i=2}^{L-1} [X_i X_{i+1} + Y_i Y_{i+1} + Delta Z_i Z_{i+1}]
        + (g/2) [X_1 X_2 + Y_1 Y_2 + Delta Z_1 Z_2] + h Z_1,

with Pauli matrices X, Y, Z. Integrable at g = 1 (XXZ with a boundary field) and g = 0 for all h.
dH/dh = Z_1 (the integrability-preserving direction at g = 1), dH/dg = the boundary bond
(breaking). H conserves m = sum_i Z_i; a sector is given by the number of up spins.

Spin i is bit i - 1 of the basis integer; bit 1 is up (Z = +1). Dimensionless energies, as in the
paper. The spectral sums (``theory.qsim.agp.central_state_spectrum``, ``pooled_sticks``,
``pooled_qgt``) follow the paper.
"""
from itertools import combinations
from math import comb

import numpy as np

from slab import AttrDict
from theory.qsim.agp import central_state_spectrum


def sector_basis(length, ups):
    """-> sorted basis integers of ``length`` spins with ``ups`` spins up."""
    return np.array(sorted(sum(1 << i for i in c) for c in combinations(range(length), ups)), dtype=np.int64)


def _bond(basis, index, i, j, delta):
    """-> the matrix of (1/2)[X_i X_j + Y_i Y_j + delta Z_i Z_j] (spins counted from 0) in ``basis``."""
    out = np.zeros((len(basis), len(basis)))
    for k, state in enumerate(basis):
        zi = 1 if state >> i & 1 else -1
        zj = 1 if state >> j & 1 else -1
        out[k, k] += 0.5 * delta * zi * zj
        if zi != zj:   # (1/2)(XX + YY) = S+S- + S-S+ flips an anti-aligned pair with amplitude 1
            out[index[state ^ (1 << i | 1 << j)], k] += 1.0
    return out


def cxxz_operators(length, ups, delta=1.2):
    """-> AttrDict(bulk, boundary, field, basis) of the c-XXZ model in one magnetization sector.

    H = bulk + g * boundary + h * field; boundary = dH/dg and field = dH/dh = Z_1.
    """
    basis = sector_basis(length, ups)
    index = {int(state): k for k, state in enumerate(basis)}
    bulk = sum(_bond(basis, index, i, i + 1, delta) for i in range(1, length - 1))
    boundary = _bond(basis, index, 0, 1, delta)
    field = np.diag(np.where(basis & 1, 1.0, -1.0))
    return AttrDict(dict(bulk=bulk, boundary=boundary, field=field, basis=basis))


def cxxz_sectors(length):
    """-> the up-spin counts of the paper's sectors: m = 0, +-2 for even L, m = +-1 for odd L."""
    half = length // 2
    return [half - 1, half, half + 1] if length % 2 == 0 else [half, half + 1]


def largest_sector_dimension(length):
    """-> D_s = C(L, floor(L / 2)), the paper's cutoff unit: mu = alpha L / D_s."""
    return comb(length, length // 2)


def cxxz_spectrum(length, h, g, delta=1.2, fraction=0.5, operators=None):
    """-> list of :func:`theory.qsim.agp.central_state_spectrum` results over the paper's sectors, for the operators
    (field, boundary) = (dH/dh, dH/dg). ``operators`` caches :func:`cxxz_operators` per sector.
    """
    out = []
    for ups in cxxz_sectors(length):
        ops = operators[ups] if operators is not None else cxxz_operators(length, ups, delta)
        H = ops.bulk + g * ops.boundary + h * ops.field
        out.append(central_state_spectrum(H, [ops.field, ops.boundary], fraction))
    return out
