"""Pure-jump cancellation and drifting Fourier scales in Paper II.

Run python3 -B reproduce.py --only pure_jump_scale
Each record comprises m unit increments. Scores within a trial use the same
observations, permutations and tie breaker. The two random scales are drawn
independently, once each per trial, before computing any scores.
"""
import math
import sys
import time

import numpy as np

from experiments import ALPHA, B, SEED, TRIALS
from lattice_experiments import pvalues

SIZES = (32, 128, 512)
A = math.pi / 6
JUMP = ('plus', 'minus', 'block')
BROWNIAN = ('one', 'unif[1,2]', 'm', 'unif[m,m+1]')
SCENARIOS = ((32, 'jump', False), (33, 'jump', True),
             (34, 'brownian', 0.), (35, 'brownian', .6))


def jump_population(shared):
    """Discrepancies at (pi/6, +/-pi/6), common signs for size 3."""
    c = (5 - math.sqrt(3)) / 6
    return (0., math.exp(-2*c) * math.expm1(2/3) if shared else 0.)


def brownian_population(r, scale):
    """Analytic discrepancies, subject to floating-point underflow at large a."""
    t = scale**2
    return tuple(math.exp(-(1 + s*r)*t) - math.exp(-t) for s in (1., -1.))


def jumps(rng, m, shared):
    """Six equiprobable marks per margin. Only the jumps of size 3 can coincide."""
    pos, neg = rng.poisson(1/6, size=(2, 5 if shared else 6, m))
    counts = pos - neg
    x = counts[0] + 2*counts[1] + 3*counts[4]
    y = counts[2] + 2*counts[3] + 3*counts[4 if shared else 5]
    return x, y


# For each residue j, 2 exp(i pi j/6) = a + b sqrt(3) + i(c + d sqrt(3)).
_REAL = np.array([[2, 0], [0, 1], [1, 0], [0, 0], [-1, 0], [0, -1],
                  [-2, 0], [0, -1], [-1, 0], [0, 0], [1, 0], [0, 1]],
                 dtype=np.int64)
_ROOTS = np.column_stack((_REAL, np.roll(_REAL, 3, axis=0)))


def jump_coefficients(x, y, orders):
    """Integer pairs p,q representing 16 m^4 times each score as p + q sqrt(3).

    Reduce increments modulo 12. Each permutation needs just the histograms
    of residues of x+y and y-x (the conjugate of the negative-sign contrast).
    Each component of 4 m^2 times an empirical discrepancy has integer
    coefficients bounded by 16 m^2 by the triangle inequality applied to
    the code below. Hence int64 suffices here, even for the two-score sum.
    """
    m = x.size
    if m > 512:
        raise ValueError('exact arithmetic designed for m <= 512')
    x, y = x % 12, y % 12
    a, b, c, d = _ROOTS[x].sum(axis=0)
    e, f, g, h = _ROOTS[y].sum(axis=0)
    # The integer sum of two residues, before wrap, is in [0,22].
    offset = 23*np.arange(len(orders))[:, None] + y[orders]
    values = []
    for s in (1, -1):
        idx = offset + (s*x % 12)
        counts = np.bincount(idx.ravel(), minlength=23*len(orders))
        joint = counts.reshape(-1, 23) @ _ROOTS[np.arange(23) % 12]
        # Product of sum(2 exp(i s a x)) and sum(2 exp(i a y)).
        prod = [a*e + 3*b*f - s*(c*g + 3*d*h), a*f + b*e - s*(c*h + d*g),
                a*g + 3*b*h + s*(c*e + 3*d*f), a*h + b*g + s*(c*f + d*e)]
        u, v, w, z = (2*m*joint - prod).T
        values.append(np.column_stack((u*u + w*w + 3*(v*v + z*z), 2*(u*v + w*z))))
    return np.stack([values[0], values[1], values[0] + values[1]], axis=1)


def compare_jump(coefficients):
    """Sign of each score minus its observed value, including exact ties."""
    delta = coefficients - coefficients[0]
    p, q = delta[..., 0], delta[..., 1]
    signs = np.sign(p + q)
    opposite = np.sign(p) * np.sign(q) < 0
    # Use unbounded Python integers for the squares (they can exceed int64).
    a, b = p[opposite].astype(object), q[opposite].astype(object)
    signs[opposite] = np.sign(p[opposite]) * np.where(a*a > 3*b*b, 1, -1)
    return signs


def brownian_scores(x, y, scales, orders):
    """One column per scale, summing the two squared empirical discrepancies."""
    out = []
    for a in scales:
        u, v = np.exp(1j*a*x), np.exp(1j*a*y)
        u -= u.mean()
        w = (v - v.mean())[orders]
        pos = np.einsum('j,kj->k', u, w) / x.size
        neg = np.einsum('j,kj->k', u.conj(), w) / x.size
        out.append(np.abs(pos)**2 + np.abs(neg)**2)
    return np.column_stack(out)


def simulate(row, kind, parameter, m, trials=TRIALS):
    def stream(k):
        return np.random.Generator(np.random.PCG64([SEED, row, m, k]))

    data, ranks, fixed_law, moving_law = (stream(k) for k in range(4))
    orders = np.broadcast_to(np.arange(m), (B + 1, m)).copy()
    decisions = np.empty((trials, len(JUMP if kind == 'jump' else BROWNIAN)),
                         dtype=np.int8)
    for trial in range(trials):
        orders[1:] = ranks.permuted(np.broadcast_to(orders[0], (B, m)), axis=1)
        if kind == 'jump':
            values = compare_jump(jump_coefficients(*jumps(data, m, parameter), orders))
        else:
            scales = (1., fixed_law.uniform(1, 2), m, moving_law.uniform(m, m+1))
            x, e = data.standard_normal((2, m))
            y = parameter*x + math.sqrt(1-parameter**2)*e
            values = brownian_scores(x, y, scales, orders)
        decisions[trial] = pvalues(values, ranks.random()) <= ALPHA
    return decisions


def main():
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}')
    print(f'PCG64([{SEED}, row, m, k]), k=0 data, 1 orders and ties, '
          '2 scale on [1,2], 3 scale on [m,m+1]')
    print(f'{TRIALS} trials, B={B}, alpha={ALPHA}, step=1')
    start = time.perf_counter()
    for row, kind, parameter in SCENARIOS:
        if kind == 'jump':
            desc = f'shared size 3={parameter}, a=pi/6'
            fp, fm = jump_population(parameter)
            labels, pairs = JUMP, ((2, 0), (2, 1))
        else:
            desc = f'r={parameter}, a=1'
            fp, fm = brownian_population(parameter, 1.)
            labels, pairs = BROWNIAN, ((0, 2), (1, 3))
        print(f'Row {row} {kind}, {desc}, F+={fp:.12f}, F-={fm:.12f}')
        print('  order:', *labels)
        for m in SIZES:
            d = simulate(row, kind, parameter, m)
            print(f'  m={m} counts', *d.sum(axis=0))
            rates = d.mean(axis=0)
            se = np.sqrt(rates * (1 - rates) / TRIALS)
            print('    % (SE pp)', *(f'{100*p:.2f} ({100*q:.2f})'
                                     for p, q in zip(rates, se)))
            for j, k in pairs:
                diff = d[:, j] - d[:, k]
                print(f'    {labels[j]} minus {labels[k]} {100*diff.mean():+.2f} pp '
                      f'(SE {100*diff.std(ddof=1)/math.sqrt(TRIALS):.2f}) '
                      f'discordant {(diff>0).sum()} vs {(diff<0).sum()}', flush=True)
            print(f'Row {row}, m={m}, elapsed {time.perf_counter()-start:.1f}s',
                  file=sys.stderr)


if __name__ == '__main__':
    main()
