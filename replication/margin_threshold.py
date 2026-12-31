"""One joint location for known compound Poisson margins.

Run python3 -B reproduce.py --only margin_threshold
The finite check at (2pi/3,pi/2) is separate from the Monte Carlo comparison,
which uses (a,a) and (a,+/-a) at a=2pi/(H+1).
"""
from fractions import Fraction
import math
import sys

import numpy as np

from experiments import ALPHA, B, SEED, TRIALS
from lattice_experiments import pvalues
from pure_jump_scale import compare_jump, jump_coefficients

STEP = 1/3
SIZES = (128, 512)
ROWS = ((60, 2, False), (61, 2, True), (62, 3, False), (63, 3, True))
# Coefficients of 2*cos(pi*j/6) in the basis (1,sqrt(3)).
COS = ((2, 0), (0, 1), (1, 0), (0, 0), (-1, 0), (0, -1),
       (-2, 0), (0, -1), (-1, 0), (0, 0), (1, 0), (0, 1))


def twice_real_kernel(x, y):
    """Exact coefficients at the rate certificate's query, for signed jumps."""
    a, b = (4*x) % 12, (3*y) % 12
    return tuple(c-p-q+r for c, p, q, r in
                 zip(COS[(a+b) % 12], COS[a], COS[b], COS[0]))


def rate_certificate():
    """Certify the optimal common rate at (2pi/3,pi/2) using all 36 cells.

    All real parts are nonnegative. A zero integral therefore puts the
    common mass on the zero cells. Cover those cells by their rows in the
    first margin. Matching each such row to the equal signed jump in the
    second margin gives the same mass and annihilates the complex kernel.
    """
    signed = (-3, -2, -1, 1, 2, 3)
    zero = []
    for x in signed:
        for y in signed:
            p, q = twice_real_kernel(x, y)
            if (p, q) == (0, 0):
                zero.append((x, y))
            # p + q*sqrt(3) > 0, tested over the integers.
            elif not ((p > 0 and (q >= 0 or p*p > 3*q*q))
                      or (q > 0 and (p >= 0 or 3*q*q > p*p))):
                raise ArithmeticError('negative real part prevents the bound')
    rows = sorted({x for x, _ in zero})
    if any(x % 3 or (x, x) not in zero for x in rows):
        raise ArithmeticError('diagonal matching lacks a vanishing first factor')
    return zero, rows, Fraction(len(rows), 6)


def population(h, shared):
    """F(a,a), F(a,-a) at step 1/3 and a=2pi/(h+1)."""
    if not shared:
        return 0., 0.
    # m0 is one marginal exponent per unit time. The remaining constants
    # are the two mixed exponents per unit time for common magnitude one.
    m0, plus, minus = {2: (-1.5, .5, 1.), 3: (-4/3, 0., 2/3)}[h]
    return tuple(math.exp(2*STEP*m0)*math.expm1(STEP*d) for d in (plus, minus))


def increments(rng, m, h, shared):
    """Rate 1/3 at magnitude one and 2/3 spread uniformly over 2,...,h.

    All signs are fair. Only the magnitude-one processes may coincide.
    Independent signed Poisson counts include arbitrary jump multiplicities.
    """
    pos, neg = rng.poisson(STEP/6, size=(2, 1 if shared else 2, m))
    unit = pos - neg
    pos, neg = rng.poisson(STEP/(3*(h-1)), size=(2, 2, h-1, m))
    rest = np.arange(2, h+1) @ (pos-neg)
    return rest[0] + unit[0], rest[1] + unit[-1]


def ranks_at_scale(x, y, h, orders):
    """Signs of score differences, retaining algebraic ties exactly."""
    k = {2: 4, 3: 3}[h]  # a=k*pi/6
    coeff = jump_coefficients(k*x, k*y, orders)
    return compare_jump(coeff[:, [0, 2]])


def simulate(row, h, shared, m, trials=TRIALS):
    def stream(k):
        return np.random.Generator(np.random.PCG64([SEED, row, m, k]))

    data, ranks = stream(0), stream(1)
    orders = np.broadcast_to(np.arange(m), (B+1, m)).copy()
    decisions = np.empty((trials, 2), dtype=np.int8)
    for trial in range(trials):
        x, y = increments(data, m, h, shared)
        orders[1:] = ranks.permuted(np.broadcast_to(orders[0], (B, m)), axis=1)
        signs = ranks_at_scale(x, y, h, orders)
        decisions[trial] = pvalues(signs, ranks.random()) <= ALPHA
    return decisions


def main():
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}')
    zero, rows, bound = rate_certificate()
    print('Exact rate certificate, uniform signed margins on +/-1, +/-2, +/-3')
    print(f'At (2pi/3, pi/2) real parts: {36-len(zero)} positive, '
          f'{len(zero)} zero, 0 negative. Zero rows: {rows}.')
    print(f'Row budget = diagonal matching = {bound} per unit time.')
    print(f'PCG64([{SEED}, row, m, k]), k=0 data, 1 orders and ties')
    print(f'{TRIALS} trials, B={B}, alpha={ALPHA}, step=1/3, order: plus block')
    for row, h, shared in ROWS:
        fp, fm = population(h, shared)
        print(f'Row {row}, H={h}, shared={shared}, a=2pi/{h+1}, '
              f'kappa sum={Fraction(2,h+1)}, F+={fp:.12f}, F-={fm:.12f}')
        for m in SIZES:
            d = simulate(row, h, shared, m)
            print(f'  m={m} counts', *d.sum(axis=0))
            rates = d.mean(axis=0)
            se = np.sqrt(rates*(1-rates)/TRIALS)
            print('    % (SE pp)', *(f'{100*p:.2f} ({100*q:.2f})'
                                     for p, q in zip(rates, se)))
            diff = d[:, 1] - d[:, 0]
            print(f'    block minus plus {100*diff.mean():+.2f} pp '
                  f'(SE {100*diff.std(ddof=1)/math.sqrt(TRIALS):.2f}) '
                  f'discordant {(diff>0).sum()} vs {(diff<0).sum()}', flush=True)


if __name__ == '__main__':
    main()
