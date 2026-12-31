"""Three signed grids with eight effective locations in Paper II.

Run python3 -B reproduce.py --only grid_classification.
Requires NumPy and the adjacent experiments and lattice_experiments modules.
All designs use rows 1 and sqrt(2), columns 1, -1, sqrt(2), w. The final
column is 1+sqrt(2), 2-sqrt(2), or -sqrt(2), respectively. For this lattice
the last two designs give identical scores on every permutation.
"""
import math
import sys
import time

import numpy as np

from experiments import ALPHA, B, SEED, TRIALS
from lattice_experiments import increments, pvalues


H, K = 10 * math.pi, 2 * math.pi
A, D = math.sqrt(2) * H, math.sqrt(2) * K
# Positive reduced half-angles sum to pi*(6*sqrt(2)-8) < pi/2.
RHO = math.tan(A / 2) * math.tan(D / 2)
SCENARIOS = ((30, 'independent', None), (31, 'shared', RHO))
SIZES = (32, 128, 512)
LABELS = ('equal_residues', 'opposite_residues', 'complete_E8')


def population(rho):
    """Unit-step discrepancies at (sqrt(2), +/-sqrt(2))."""
    if rho is None:
        return 0., 0.
    c, d = math.cos(A), math.cos(D)
    gap = (1 - c) * (1 - d)
    cross = rho * math.sin(A) * math.sin(D)
    return tuple(math.exp(c + d - 2) * math.expm1(gap - s * cross)
                 for s in (1., -1.))


def scores(dx, dy, orders):
    """Compute scores from net integer counts; physical units are H and K.

    The first row and columns +/-1 have a constant character. At w the
    second character equals the one at sqrt(2) or its conjugate. Use these
    identities before exponentiation to preserve ties. Do not replace a
    population zero by zero in the sample. Identical contingency tables
    retain identical scores, including when a margin is constant.
    """
    m = dx.size
    x, i, nx = np.unique(dx, return_inverse=True, return_counts=True)
    y, j, ny = np.unique(dy, return_inverse=True, return_counts=True)
    cells = x.size * y.size
    keys = cells * np.arange(len(orders))[:, None] + y.size * i + j[orders]
    counts = np.bincount(keys.ravel(), minlength=cells * len(orders))
    # Integer numerator of the empirical joint-minus-product measure.
    residual = m * counts.reshape(-1, cells) - np.outer(nx, ny).ravel()
    u, v = np.exp(1j * A * x), np.exp(1j * D * y)
    z = np.stack([np.outer(u, v), np.outer(u, v.conj())]).reshape(2, cells)
    means = np.einsum('ij,kj->ik', residual, z) / m**2
    plus, minus = (np.abs(means)**2).T
    return np.column_stack((2 * plus, plus + minus, plus + minus))


def simulate(row, m, rho, trials=TRIALS):
    def stream(k):
        return np.random.Generator(np.random.PCG64([SEED, row, m, k]))

    data, ranks = stream(0), stream(1)
    orders = np.broadcast_to(np.arange(m), (B + 1, m)).copy()
    decisions = np.empty((trials, len(LABELS)), dtype=np.int8)
    for trial in range(trials):
        dx, dy = increments(data, m, rho)
        orders[1:] = ranks.permuted(np.broadcast_to(orders[0], (B, m)), axis=1)
        decisions[trial] = pvalues(scores(dx, dy, orders), ranks.random()) <= ALPHA
    return decisions


def main():
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}')
    print(f'PCG64([{SEED}, row, m, k]), k=0 data, 1 permutations and tie breaker')
    print(f'{TRIALS} trials, B={B}, alpha={ALPHA}, unit increments')
    print(f'H={H:.12f} K={K:.12f} rho={RHO:.12f}')
    print('Columns:', *LABELS)
    print('The last two scores coincide on this lattice for all permutations.')
    start = time.perf_counter()
    for row, name, rho in SCENARIOS:
        fp, fm = population(rho)
        print(f'Row {row} {name}, F+={fp:.12f}, F-={fm:.12f}')
        for m in SIZES:
            d = simulate(row, m, rho)
            print(f'  m={m} counts', *d.sum(axis=0))
            rates = d.mean(axis=0)
            errors = np.sqrt(rates * (1 - rates) / TRIALS)
            print('    % (SE pp)', *(f'{100*p:.2f} ({100*q:.2f})'
                                     for p, q in zip(rates, errors)))
            for k in (0, 2):
                diff = d[:, 1] - d[:, k]
                print(f'    {LABELS[1]} minus {LABELS[k]} {100*diff.mean():+.2f} pp '
                      f'(SE {100*diff.std(ddof=1)/math.sqrt(TRIALS):.2f}) '
                      f'discordant {(diff>0).sum()} vs {(diff<0).sum()}', flush=True)
            print(f'Row {row}, m={m}, elapsed {time.perf_counter()-start:.1f}s',
                  file=sys.stderr)


if __name__ == '__main__':
    main()
