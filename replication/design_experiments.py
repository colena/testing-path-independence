"""Sharp frequency counts in Paper II. Run python3 -B design_experiments.py.

Known marginals and Cartesian grids. Each comparison
shares observations, permutations and one tie breaker. Requires NumPy 1.20+.
"""
import math
import sys
import time

import numpy as np

from experiments import ALPHA, B, SEED, TRIALS
from lattice_experiments import increments, pvalues

A = math.pi / 2                  # known unit jump magnitude
DT = 0.25
R = 1 / A**2                     # Brownian correlation cancelling F+
H = 4 * math.pi                  # lattice jump magnitude
T = H * math.sqrt(2)
C = math.cos(T)
RHO = (1 - C) / (1 + C)          # correlation of lattice marks
SIZES = (32, 128, 512)
KNOWN = ('plus', 'minus', 'block', 'six', 'eight')
GRID = ('three_blocks', 'grid_seven', 'grid_eight', 'six', 'known_block')
SCENARIOS = (
    (13, 'known', 'independent', None),
    (14, 'known', 'shared, r=0', 0.0),
    (15, 'known', 'shared, r=r*', R),
    (16, 'grid', 'independent', None),
    (17, 'grid', 'shared, rho=0', 0.0),
    (18, 'grid', 'shared, rho=rho*', RHO),
)


def population(kind, parameter):
    """Both discrepancies at A (known) or sqrt(2) (grid)."""
    if parameter is None:
        return (0., 0.)
    if kind == 'known':
        base = math.exp(-DT * (A**2 + 2))
        return tuple(base * math.expm1(DT * (1 - s * parameter * A**2))
                     for s in (1., -1.))
    base = math.exp(2 * C - 2)
    return tuple(base * math.expm1((1 - C)**2 - s * parameter * math.sin(T)**2)
                 for s in (1., -1.))


def brownian_jumps(rng, m, r):
    """Separate (r=None) or common clocks. Both marginals have fair signs."""
    a, b = rng.standard_normal((2, m)) * math.sqrt(DT)
    if r is None:
        xp, xm, yp, ym = rng.poisson(DT/2, (4, m))
        return a + (xp - xm), b + (yp - ym)
    pp, pm, mp, mm = rng.poisson(DT/4, (4, m))
    return (a + (pp + pm - mp - mm),
            r * a + math.sqrt(1 - r*r) * b + (pp - pm + mp - mm))


def known_scores(x, y, orders):
    """Evaluate six absolute pairs, each with both signs."""
    m = x.size
    scales = np.array([A, 1., math.sqrt(2), math.sqrt(3)])
    u, v = (np.exp(1j * np.outer(scales, z)) for z in (x, y))
    u -= u.mean(axis=1, keepdims=True)
    v -= v.mean(axis=1, keepdims=True)
    blocks = {}
    for j, rows in enumerate(((0,), (1, 2), (2, 1), (3,))):
        w = v[j][orders]
        for i in rows:
            plus = np.abs(np.einsum('j,kj->k', u[i], w) / m)**2
            # Conjugating the whole negative-sign contrast preserves modulus.
            minus = np.abs(np.einsum('j,kj->k', u[i].conj(), w) / m)**2
            if i == j == 0:
                pos, neg = plus, minus
            blocks[i, j] = plus + minus
    diagonal = blocks[1, 1] + blocks[2, 2]
    return np.column_stack((pos, neg, blocks[0, 0],
                            diagonal + blocks[3, 3],
                            diagonal + blocks[1, 2] + blocks[2, 1]))


def grid_scores(dx, dy, orders):
    """Integer counts. All locations touching frequency 1 vanish exactly.

    The grid {1,-1,sqrt(2)} squared has seven effective locations.
    Its raw 2 by 3 subgrid with rows 1,sqrt(2) has the same score here.
    """
    m = dx.size
    x, i, nx = np.unique(dx, return_inverse=True, return_counts=True)
    y, j, ny = np.unique(dy, return_inverse=True, return_counts=True)
    phases = [T, math.sqrt(3) * H, math.pi / 2]
    u = np.exp(1j * np.outer(phases, x))
    v = np.exp(1j * np.outer(phases, y))
    u -= (u @ nx / m)[:, None]
    v -= (v @ ny / m)[:, None]
    weights = np.stack((u[:, :, None] * v[:, None, :],
                        u[:, :, None] * v.conj()[:, None, :]))
    cells = x.size * y.size
    keys = cells * np.arange(len(orders))[:, None] + y.size * i + j[orders]
    counts = np.bincount(keys.ravel(), minlength=cells * len(orders))
    means = np.einsum('kj,stj->kst', counts.reshape(-1, cells),
                      weights.reshape(2, 3, cells)) / m
    terms = np.abs(means)**2
    eight, extra, known = terms.sum(axis=1).T
    return np.column_stack((np.zeros_like(eight), terms[:, 0, 0], eight,
                            eight + extra, known))


def simulate(row, kind, m, parameter, trials=TRIALS):
    def stream(k):
        return np.random.Generator(np.random.PCG64([SEED, row, m, k]))

    data, ranks = stream(0), stream(1)
    orders = np.broadcast_to(np.arange(m), (B + 1, m)).copy()
    decisions = np.empty((trials, 5), dtype=np.int8)
    for i in range(trials):
        orders[1:] = ranks.permuted(np.broadcast_to(orders[0], (B, m)), axis=1)
        if kind == 'known':
            values = known_scores(*brownian_jumps(data, m, parameter), orders)
        else:
            values = grid_scores(*increments(data, m, parameter), orders)
        decisions[i] = pvalues(values, ranks.random()) <= ALPHA
    return decisions


def main():
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}')
    print(f'PCG64([{SEED}, row, m, k]), k=0 data, 1 permutations and tie breaker')
    print(f'{TRIALS} trials, B={B}, alpha={ALPHA}')
    print(f'A={A:.12f} dt={DT} r*={R:.12f} h={H:.12f} rho*={RHO:.12f}')
    start = time.perf_counter()
    for row, kind, name, parameter in SCENARIOS:
        labels = KNOWN if kind == 'known' else GRID
        fp, fm = population(kind, parameter)
        print(f'Row {row} {kind}, {name}, F+={fp:.12f}, F-={fm:.12f}')
        print('  order:', *labels)
        for m in SIZES:
            d = simulate(row, kind, m, parameter)
            print(f'  m={m} counts', *d.sum(axis=0))
            rates = d.mean(axis=0)
            errors = np.sqrt(rates * (1 - rates) / TRIALS)
            print('    % (SE pp)', *(f'{100*p:.2f} ({100*q:.2f})'
                                     for p, q in zip(rates, errors)))
            for k in (0, 1, 3, 4):
                diff = d[:, 2] - d[:, k]
                print(f'    {labels[2]} minus {labels[k]} {100*diff.mean():+.2f} pp '
                      f'(SE {100*diff.std(ddof=1)/math.sqrt(TRIALS):.2f}) '
                      f'discordant {(diff>0).sum()} vs {(diff<0).sum()}', flush=True)
            print(f'Row {row}, m={m}, elapsed {time.perf_counter()-start:.1f}s',
                  file=sys.stderr)


if __name__ == '__main__':
    main()
