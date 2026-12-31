"""Reproduce the lattice experiment with five or six locations.

Generate integer unit-step counts before multiplying by the jump sizes.
At each of the first four fixed frequencies a character is exactly constant.
Use this identity symbolically since numerical exp(2*pi*i*k) would produce
spurious differences between mathematically tied ranks.
"""
import math
import sys
import time

import numpy as np

from experiments import ALPHA, B, SEED, TRIALS

X = 2 * math.pi
Y = X / math.sqrt(2)
A = math.sqrt(3)
T, V = A * X, A * Y
C, D = math.cos(T), math.cos(V)
GAP = (1 - C) * (1 - D)
RHO = GAP / (math.sin(T) * math.sin(V))
MODELS = (("separate", None), ("independent signs", 0.), ("cancellation", RHO))
LABELS = ("four", "five", "six", "random")


def population(rho):
    """Two F values at (+sqrt(3), +/-sqrt(3)), unit observation step."""
    if rho is None:
        return (0., 0.)
    sine_term = rho * math.sin(T) * math.sin(V)
    return tuple(math.exp(C + D - 2) * math.expm1(GAP - s * sine_term)
                 for s in (1., -1.))


def increments(rng, m, rho):
    """Return integer net movements. Physical increments are X*dx, Y*dy."""
    if rho is None:  # Independent rate-one clocks, same marginal marks.
        xp, xm, yp, ym = rng.poisson(.5, (4, m))
        return xp - xm, yp - ym
    rates = (1 + rho * np.array([1., -1., -1., 1.])) / 4
    pp, pm, mp, mm = rng.poisson(rates[:, None], (4, m))
    return pp + pm - mp - mm, pp - pm + mp - mm


def scores(dx, dy, scale, orders):
    """Average centred products by contingency table, one row per pairing.

    Only the first four contributions are identically zero. We compute
    the fifth empirical contrast even under population cancellation.
    """
    m = dx.size
    x, i, nx = np.unique(dx, return_inverse=True, return_counts=True)
    y, j, ny = np.unique(dy, return_inverse=True, return_counts=True)
    fx = np.exp(1j * np.outer([T, scale * X], x))
    fy = np.exp(1j * np.outer([V, scale * Y], y))
    fx -= (fx @ nx / m)[:, None]
    fy -= (fy @ ny / m)[:, None]
    z = fx[:, :, None] * fy[:, None, :]
    w = fx[:, :, None] * fy.conj()[:, None, :]
    weights = np.stack([z[0], w[0], z[1], w[1]]).reshape(4, -1)
    cells = x.size * y.size
    offset = cells * np.arange(len(orders))[:, None]
    keys = offset + y.size * i + j[orders]
    counts = np.bincount(keys.ravel(), minlength=cells * len(orders))
    means = np.einsum("ij,kj->ik", counts.reshape(-1, cells), weights) / m
    plus, minus, rand_plus, rand_minus = (np.abs(means)**2).T
    return np.column_stack([np.zeros_like(plus), plus, plus + minus,
                            rand_plus + rand_minus])


def pvalues(values, uniform):
    greater = (values > values[0]).sum(axis=0)
    ties = (values == values[0]).sum(axis=0)
    return (greater + uniform * ties) / len(values)


def simulate(row, m, rho, trials=TRIALS):
    def stream(k):
        return np.random.Generator(np.random.PCG64([SEED, row, m, k]))

    data, ranks, scales = (stream(k) for k in range(3))
    orders = np.broadcast_to(np.arange(m), (B + 1, m)).copy()
    decisions = np.empty((trials, len(LABELS)), dtype=np.int8)
    for trial in range(trials):
        a = scales.uniform(1., 2.)  # one draw per record, held fixed
        dx, dy = increments(data, m, rho)
        # Each row is a fresh independent permutation. Row 0 stays fixed.
        orders[1:] = ranks.permuted(np.broadcast_to(orders[0], (B, m)), axis=1)
        decisions[trial] = pvalues(scores(dx, dy, a, orders), ranks.random()) <= ALPHA
    return decisions


def main():
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}')
    print(f'PCG64([{SEED}, row, m, k]), k=0 data, 1 ranks and ties, 2 scale.')
    print(f'{TRIALS} trials, B={B}, alpha={ALPHA}, scales uniform on [1,2].')
    print(f'x={X:.12f} y={Y:.12f} rho_star={RHO:.12f}')
    print('All counts use the same four designs in order:', *LABELS)
    start = time.perf_counter()
    for row, (name, rho) in enumerate(MODELS, start=10):
        fp, fm = population(rho)
        print(f'Row {row} {name}, F+={fp:.12f}, F-={fm:.12f}, S6={fp*fp+fm*fm:.12f}')
        for m in (32, 128, 512):
            out = simulate(row, m, rho)
            print(f'  m={m:3} counts', *out.sum(axis=0))
            rates = out.mean(axis=0)
            errors = np.sqrt(rates * (1 - rates) / TRIALS)
            print('    % (SE pp)', *(f'{100*p:.2f} ({100*q:.2f})'
                                     for p, q in zip(rates, errors)))
            for k in (1, 3):
                d = out[:, 2] - out[:, k]
                print(f'    six minus {LABELS[k]} {100*d.mean():+.2f} pp '
                      f'(SE {100*d.std(ddof=1)/math.sqrt(TRIALS):.2f}) '
                      f'discordant {(d>0).sum()} vs {(d<0).sum()}', flush=True)
            print(f'Row {row}, m={m}, elapsed {time.perf_counter()-start:.1f}s',
                  file=sys.stderr)


if __name__ == '__main__':
    main()
