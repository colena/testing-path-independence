"""Experiments without complete sign blocks in Paper II.

Run python3 -B reproduce.py --only block_free. Integer net counts
x and y have physical units 4*pi and pi/sqrt(2). The two primary marks have
absolute count sizes 1 and 2. A further independent rate-one clock adds
fair signed unit counts to y under both laws.
"""
import math
import sys

import numpy as np

from experiments import ALPHA, B, SEED, TRIALS
from lattice_experiments import increments, pvalues


H = math.sqrt(2)
T = math.pi / H
RHO = -math.tan(2*math.pi*H)*math.tan(T)
SCENARIOS = ((50, 'independent', None), (51, 'shared', RHO))
SIZES = (32, 128, 512)
LABELS = ('seven', 'eight', 'nine')


def signals(rho):
    """F at (h,-h-1), (h+1,h+1) and (h,1) for the simulated couplings."""
    if rho is None:
        return np.zeros(3)
    a, b = 4*math.pi*H, 2*T
    c, d = math.cos(a), math.cos(b)
    gap = (1-c)*(1-d)
    cross = rho*math.sin(a)*math.sin(b)
    return np.array([math.exp(c+d+math.cos(v*T)-3)*math.expm1(gap-s*cross)
                     for v, s in ((H+1, -1), (H+1, 1), (1, 1))])


def record(rng, m, rho):
    dx, dy = increments(rng, m, rho)
    plus, minus = rng.poisson(.5, (2, m))
    return dx, 2*dy + plus - minus


def _powers(x, y):
    # z = exp(i*pi/h). Both positive first frequencies h,h+1 give z^(8*x).
    # Column h gives (-1)^y, h+1 gives (-1)^y z^y and 1 gives z^y.
    a = 8*x[:, None] + np.zeros_like(y)
    signs = np.broadcast_to(1 - 2*(y % 2), a.shape)
    powers = np.stack((a, a-y, a+y, a-y, a+y)).reshape(5, -1)
    factors = np.stack((signs, signs, signs, signs*0+1, signs*0+1)).reshape(5, -1)
    return powers, factors


def _combine(v):
    # 7 drops (h+1,h+1) from the 8-location design. In the 9-location
    # product only the nonconstant rows h,-h-1 contribute, adding two terms.
    seven = 2*v[0] + v[1]
    eight = seven + v[2]
    return np.stack((seven, eight, eight + v[3] + v[4]))


def _coefficients(residual, powers, factors):
    """Integer Laurent coefficients for m^4 times the three squared scores."""
    origin = powers.min()
    width = powers.max() - origin + 1
    coeffs = []
    for t, f in zip(powers, factors):
        poly = np.zeros(width, dtype=np.int64)
        np.add.at(poly, t-origin, residual*f)
        coeffs.append(np.correlate(poly, poly, mode='full')[width-1:])
    return _combine(coeffs)


def scores(dx, dy, orders):
    """Scores for all permutations. Resolve close comparisons for ranks.

    Use integer residuals so identical contingency tables have identical
    values. For near ties use the integer autocorrelations of the Laurent
    polynomials, detecting exact equality before ranking. Each numerator
    has l1 norm <= 2*m^2, so a combined coefficient is bounded by 24*m^4
    and fits in int64 for all simulated sample sizes.
    """
    m = dx.size
    x, i, nx = np.unique(dx, return_inverse=True, return_counts=True)
    y, j, ny = np.unique(dy, return_inverse=True, return_counts=True)
    cells = x.size*y.size
    keys = cells*np.arange(len(orders))[:, None] + y.size*i + j[orders]
    counts = np.bincount(keys.ravel(), minlength=cells*len(orders))
    residual = m*counts.reshape(-1, cells) - np.outer(nx, ny).ravel()
    powers, factors = _powers(x, y)
    chars = factors*np.exp(1j*T*powers)
    means = np.einsum('ij,kj->ki', residual, chars)/m**2
    values = _combine(np.abs(means)**2).T
    close = np.abs(values-values[0]) < 1.e-12
    suspects = np.flatnonzero(close.any(axis=1))
    observed = None
    for k in suspects[1:]:
        if np.array_equal(residual[k], residual[0]):
            continue
        if observed is None:
            observed = _coefficients(residual[0], powers, factors)
        delta = _coefficients(residual[k], powers, factors) - observed
        for col in np.flatnonzero(close[k]):
            if delta[col].any():
                raise ArithmeticError('near tie with unequal coefficients')
            values[k, col] = values[0, col]
    return values


def simulate(row, m, rho, trials=TRIALS):
    def stream(k):
        return np.random.Generator(np.random.PCG64([SEED, row, m, k]))

    data, ranks = stream(0), stream(1)
    orders = np.broadcast_to(np.arange(m), (B+1, m)).copy()
    decisions = np.empty((trials, len(LABELS)), dtype=np.int8)
    for trial in range(trials):
        dx, dy = record(data, m, rho)
        orders[1:] = ranks.permuted(np.broadcast_to(orders[0], (B, m)), axis=1)
        decisions[trial] = pvalues(scores(dx, dy, orders), ranks.random()) <= ALPHA
    return decisions


def main():
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}')
    print(f'PCG64([{SEED}, row, m, k]), k=0 data, 1 permutations and tie breaker')
    print(f'{TRIALS} trials, B={B}, alpha={ALPHA}, unit increments')
    print(f'h={H:.12f}, rho={RHO:.12f}')
    print('Columns:', *LABELS)
    for row, name, rho in SCENARIOS:
        print(f'Row {row} {name}, F(h,-h-1) F(h+1,h+1) F(h,1):',
              *(f'{v:.12f}' for v in signals(rho)))
        for m in SIZES:
            d = simulate(row, m, rho)
            print(f'  m={m} counts', *d.sum(axis=0))
            rates = d.mean(axis=0)
            errors = np.sqrt(rates*(1-rates)/TRIALS)
            print('    % (SE pp)', *(f'{100*p:.2f} ({100*q:.2f})'
                                     for p, q in zip(rates, errors)))
            for j, k in ((1, 0), (2, 0), (2, 1)):
                diff = d[:, j] - d[:, k]
                print(f'    {LABELS[j]} minus {LABELS[k]} {100*diff.mean():+.2f} pp '
                      f'(SE {100*diff.std(ddof=1)/math.sqrt(TRIALS):.2f}) '
                      f'discordant {(diff>0).sum()} vs {(diff<0).sum()}', flush=True)


if __name__ == '__main__':
    main()
