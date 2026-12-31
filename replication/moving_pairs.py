"""Paired moving and fixed Fourier tests. Run with
    python3 -B reproduce.py --only moving_pairs

X = Z + L and Y = Z + L' at unit steps, with a fresh Z' for Y in controls.
Z,Z' are standard symmetric Cauchy, L,L' symmetric stable with exponent
-|t|**beta. All four drivers are independent. For beta=1/2 we use C/(2G^2),
with C standard Cauchy and G standard normal, since E exp(-s/G^2)=exp(-sqrt(2s)).
For beta=1/4 we multiply this sample by an independent 1/(2*G2^2)^2.
The independent controls have the same margins as the corresponding alternatives.
"""
import math
import sys
from decimal import Decimal, localcontext

import numpy as np

from experiments import ALPHA, B, SEED, TRIALS
from lattice_experiments import pvalues

SIZES = (32, 128, 512)
SCENARIOS = ((80, 1., False), (81, 1., True),
             (82, .5, False), (83, .5, True),
             (84, .25, False), (85, .25, True))
LABELS = ('moving_plus', 'moving_two', 'fixed_six', 'fixed_two', 'moving_minus')
TAU = Decimal('6.2831853071795864769252867665590057683943387987502116419498891846156328')


def scales(m):
    return (m**(-1/8), 1., math.sqrt(2), math.sqrt(3))


def population(a, beta, shared):
    """F(a,a), F(a,-a), and E|AD|^2/(E|A|^2 E|D|^2) for centred + characters.

    A zero population discrepancy alone does not determine rejection rates.
    For beta=1 the last ratio diverges as a decreases under dependence.
    For beta=1/2 it instead tends to two.
    """
    if not shared:
        return 0., 0., 1.
    minus = math.exp(-2*a**beta) * (-math.expm1(-2*a))
    log_b2 = -2*(a + a**beta)
    ratio = 1 + 2*math.exp(log_b2)*minus / math.expm1(log_b2)**2
    return 0., minus, ratio


def half_stable_limit(shared, n=64):
    """Limiting + rank rejection probability, beta=1/2, B=99 and alpha=.05.

    Divide the centred products by V = 1-b(a)^2, b(t)=exp(-t-sqrt(t))
    for t>0. The plus-sign pseudo-variance is (b(2a)-b(a)^2)^2/V^2 for
    both pairings, since every positive-positive discrepancy vanishes.
    Its limit is r below. The limiting variance is 1 for random pairings
    and 2 for the observed dependent pairing. The permutation cumulant
    bound still vanishes: V is of order m^(-1/16), so order k>=3 costs
    O(m^(1-k/2+k/16)). The limiting Gaussian coordinates have variances
    (v +/- r)/2. Conditional on the standard Gaussian angle, their squared
    norm is exponential with mean v+r*cos(2*angle).
    """
    r = (1-1/math.sqrt(2))**2
    offset = r*np.cos(2*np.pi*(np.arange(n)+.5)/n)
    observed = (2 if shared else 1) + offset
    permuted = 1 + offset
    x, w = np.polynomial.legendre.leggauss(n)
    edges = (0, 1, 2, 3, 4, 5, 7, 12, 25, 50, 100)
    total = 0.
    for lo, hi in zip(edges, edges[1:]):
        t = (hi+lo+(hi-lo)*x)[:, None]/2
        density = (np.exp(-t/observed)/observed).mean(axis=1)
        q = np.exp(-t/permuted).mean(axis=1)
        reject = sum(math.comb(99, k)*q**k*(1-q)**(99-k) for k in range(5))
        total += (hi-lo)/2 * (w @ (density*reject))
    return total  # omitted tail <= exp(-100/(2+r))


def characters(z, c, g, h=None):
    """Four positive-frequency characters per increment.

    Preserve the contribution of z when heavy-tailed axial noise is large.
    For extreme phases, recompute from the original binary64 variates and
    frequencies with extra precision before reducing the angle modulo 2*pi.
    """
    freq = scales(z.size)
    noise = c if g is None else c/(2*g*g)
    if h is not None:
        noise = noise/(2*h*h)**2
    x = z + noise
    phase = np.multiply.outer(freq, x)
    for j in np.flatnonzero(np.abs(x) > 1.e5):
        with localcontext() as ctx:
            ctx.prec = 70
            noise = Decimal(float(c[j]))
            if g is not None:
                noise /= 2*Decimal(float(g[j]))**2
            if h is not None:
                noise /= (2*Decimal(float(h[j]))**2)**2
            value = Decimal(float(z[j])) + noise
            if abs(value) > Decimal('1e48'):
                raise ArithmeticError('phase too large for the fixed reduction precision')
            for k, t in enumerate(freq):
                phase[k, j] = float((Decimal(t)*value) % TAU)
    if not np.isfinite(phase).all():
        raise ArithmeticError('nonfinite simulated phase')
    return np.exp(1j*phase)


def record(rng, m, beta, shared):
    c, d, z, other = rng.standard_cauchy((4, m))
    g2 = h2 = None
    if beta == 1.:
        g = h = None
    elif beta == .5:
        g, h = rng.standard_normal((2, m))
    elif beta == .25:
        # Conditional on W=1/(2*g2**2), the half-stable law scaled by W**2
        # has exponent -W*sqrt(|t|). Integrating W gives -|t|**(1/4).
        g, h, g2, h2 = rng.standard_normal((4, m))
    else:
        raise ValueError('beta must be 1, 1/2 or 1/4')
    return characters(z, c, g, g2), characters(z if shared else other, d, h, h2)


def scores(x, y, orders):
    """Array of scores indexed by trial, pairing, design.

    x,y hold characters, shape (trials,4,m). Row zero of each set of
    pairings is the observed order. Every term, including the positive
    sign at a population zero, is computed from the same record.
    """
    m = x.shape[-1]
    # Subtract a reference value first so constant columns centre exactly.
    u, v = x-x[..., :1], y-y[..., :1]
    u -= u.mean(axis=-1, keepdims=True)
    v -= v.mean(axis=-1, keepdims=True)
    offsets = orders + m*np.arange(len(x))[:, None, None]
    blocks = []
    for j in range(4):
        left = u[:, j]
        right = v[:, j].ravel()[offsets]
        pos = np.abs(np.einsum('ij,ikj->ik', left, right)/m)**2
        # Conjugating left instead of right gives the same squared modulus.
        neg = np.abs(np.einsum('ij,ikj->ik', left.conj(), right)/m)**2
        if j == 0:
            plus, minus = pos, neg
        blocks.append(pos + neg)
    moving, fixed, second, third = blocks
    return np.stack((plus, moving, fixed+second+third, fixed, minus), axis=-1)


def simulate(row, beta, shared, m, trials=TRIALS, batch=8):
    """Pair the observations, orders and randomisation across all five scores."""
    def stream(k):
        return np.random.Generator(np.random.PCG64([SEED, row, m, k]))

    data, ranks = stream(0), stream(1)
    identity = np.broadcast_to(np.arange(m), (B, m))
    decisions = np.empty((trials, len(LABELS)), dtype=np.int8)
    for start in range(0, trials, batch):
        n = min(trials-start, batch)
        orders = np.empty((n, B+1, m), dtype=np.int64)
        orders[:, 0] = np.arange(m)
        ties = np.empty((n, 1))
        x = np.empty((n, 4, m), dtype=complex)
        y = np.empty_like(x)
        for i in range(n):
            x[i], y[i] = record(data, m, beta, shared)
            ranks.permuted(identity, axis=1, out=orders[i, 1:])
            ties[i, 0] = ranks.random()
        values = scores(x, y, orders)
        decisions[start:start+n] = pvalues(values.swapaxes(0, 1), ties) <= ALPHA
    return decisions


def main():
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}')
    print(f'PCG64([{SEED}, row, m, k]), k=0 data, 1 permutations and tie breaker')
    print(f'{TRIALS} trials, B={B}, alpha={ALPHA}, unit increments')
    print('Common or independent standard Cauchy drivers plus independent')
    print('symmetric stable noises with characteristic function exp(-|t|^beta).')
    print('Moving scale a=m^(-1/8). Fixed scales 1 alone or 1, sqrt(2), sqrt(3).')
    print('Columns:', *LABELS)
    print('The + variance ratio compares E|AD|^2 with independent margins.')
    print('Zero population F+ does not fix the power of the one-location rank test.')
    print('Under sharing, the + ratio diverges for beta=1 and tends to 2 for beta=1/2.')
    print('Limiting moving_plus rejection % at beta=1/2, independent and shared:',
          *(f'{100*half_stable_limit(shared):.6f}' for shared in (False, True)))
    print('Moving plus, shared. Limiting rank rejection % is 5 for beta < 1/2,')
    print('21.76595 for beta = 1/2 and 100 for beta > 1/2. Independent controls have 5%.')
    print('Population variance ratios, beta=1/4, 1/2, 1')
    for m in (512, 2**24, 2**48, 2**80):
        print('m',m,'ratios',*(population(m**(-1/8),beta,True)[2] for beta in (.25,.5,1.)))
    for row, beta, shared in SCENARIOS:
        print(f'Row {row}, beta={beta:g}, shared={shared}')
        print('  Fixed F-:', *(f'{population(t, beta, shared)[1]:.12f}'
                                for t in scales(32)[1:]))
        for m in SIZES:
            a = scales(m)[0]
            fp, fm, ratio = population(a, beta, shared)
            print(f'  m={m} a={a:.12f} F+={fp:.12f} F-={fm:.12f} '
                  f'+ variance ratio={ratio:.8f}')
            d = simulate(row, beta, shared, m)
            print('    counts', *d.sum(axis=0))
            p = d.mean(axis=0)
            se = np.sqrt(p*(1-p)/TRIALS)
            print('    % (SE pp)', *(f'{100*r:.2f} ({100*s:.2f})'
                                     for r, s in zip(p, se)))
            for k in (0, 2, 3, 4):
                diff = d[:, 1] - d[:, k]
                print(f'    moving_two minus {LABELS[k]} {100*diff.mean():+.2f} pp '
                      f'(SE {100*diff.std(ddof=1)/math.sqrt(TRIALS):.2f}) '
                      f'discordant {(diff>0).sum()} vs {(diff<0).sum()}', flush=True)


if __name__ == '__main__':
    main()
