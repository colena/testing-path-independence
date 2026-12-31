"""Eight-jump example for five unpaired queries."""
import math
import sys

import numpy as np

from experiments import ALPHA, B, SEED, TRIALS
from lattice_experiments import pvalues

X = 2 * np.pi
Y = np.array([1, 2, 3, -4])
J = np.array([1, -2, 3, -4])
V = (np.pi / 5) * J
PHASE = V[:, None] * Y
U = 1 + np.arctan2(np.sin(PHASE).sum(axis=1),
                   (1 - np.cos(PHASE)).sum(axis=1)) / np.pi
FIVE = [(1., 1.)] + list(zip(U, V))
EXTRA = (U[0], -V[0])
SIX = [(a, s * a) for a in (1., np.sqrt(2), np.sqrt(3)) for s in (1, -1)]
NAMES = ('five', 'five_plus_opposite', 'universal_six')


def discrepancies(pairs, delta=1.):
    """Population F via the rate-one characteristic exponents."""
    u, v = np.array(pairs).T
    a = X * u
    b = v[:, None] * Y
    joint = np.cos(a[:, None] + b).mean(axis=1) - 1
    margins = np.cos(a) + np.cos(b).mean(axis=1) - 2
    return np.exp(delta * margins) * np.expm1(delta * (joint - margins))


def increments(rng, m, shared):
    """Integer net movements in units 2π and 1, respectively."""
    marks = rng.poisson(1 / 8, (2, 4, m))
    d = marks[0] - marks[1]
    x = d.sum(axis=0) if shared else rng.poisson(.5, m) - rng.poisson(.5, m)
    return x, Y @ d


def scores(x, y, orders):
    """Compute by contingency counts. Drop only constant characters."""
    a, b = np.array(FIVE[1:] + [EXTRA] + SIX[2:]).T
    xd, i, nx = np.unique(x, return_inverse=True, return_counts=True)
    yd, j, ny = np.unique(y, return_inverse=True, return_counts=True)
    phase = np.outer(b, yd)
    phase[:5] = (np.outer(np.r_[J, -J[0]], yd) % 10) * (np.pi / 5)
    u = np.exp(1j * np.outer(X * (a - 1), xd))
    v = np.exp(1j * phase)
    u -= (u @ nx / x.size)[:, None]
    v -= (v @ ny / y.size)[:, None]
    cells = xd.size * yd.size
    weights = (u[:, :, None] * v[:, None, :]).reshape(-1, cells)
    keys = cells * np.arange(len(orders))[:, None] + yd.size * i + j[orders]
    counts = np.bincount(keys.ravel(), minlength=cells * len(orders))
    z = np.einsum('kj,bj->bk', weights, counts.reshape(-1, cells)) / x.size
    terms = np.abs(z)**2
    five = terms[:, :4].sum(axis=1)
    return np.column_stack((five, five + terms[:, 4], terms[:, 5:].sum(axis=1)))


def simulate(row, m, shared, trials=TRIALS):
    def stream(k):
        return np.random.Generator(np.random.PCG64([SEED, row, m, k]))
    rng, ranks = stream(0), stream(1)
    orders = np.broadcast_to(np.arange(m), (B + 1, m)).copy()
    d = np.empty((trials, 3), dtype=np.int8)
    for i in range(trials):
        x, y = increments(rng, m, shared)
        orders[1:] = ranks.permuted(np.broadcast_to(orders[0], (B, m)), axis=1)
        d[i] = pvalues(scores(x, y, orders), ranks.random()) <= ALPHA
    return d


def main():
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}')
    print(f'PCG64([{SEED}, row, m, k]), k=0 data, 1 permutations and tie breaker')
    print(f'{TRIALS} trials, B={B}, alpha={ALPHA}')
    print('Jump sizes ±(2π,y), y in', *Y, 'each with probability 1/8.')
    print('Four first frequencies after (1,1):', *(f'{a:.12f}' for a in U))
    print('F, common clock, unit step:')
    for group, pairs in [('five', FIVE), ('extra', [EXTRA]), ('E6', SIX)]:
        print(group, *(f'{z:.12f}' for z in discrepancies(pairs)))
    for row, shared in [(28, False), (29, True)]:
        print(f'Row {row}, shared={shared}, order:', *NAMES)
        for m in (32, 128, 512):
            d = simulate(row, m, shared)
            p = d.mean(axis=0)
            print(f'  m={m} counts', *d.sum(axis=0))
            print('    % (SE pp)', *(f'{100*r:.2f} ({100*math.sqrt(r*(1-r)/TRIALS):.2f})'
                                     for r in p))
            for k in (1, 2):
                diff = d[:, k] - d[:, 0]
                print(f'    {NAMES[k]} minus five {100*diff.mean():+.2f} pp '
                      f'(SE {100*diff.std(ddof=1)/math.sqrt(TRIALS):.2f}) '
                      f'discordant {(diff>0).sum()} vs {(diff<0).sum()}', flush=True)


if __name__ == '__main__':
    main()
