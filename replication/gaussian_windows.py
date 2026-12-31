"""Paired Gaussian window experiment for Paper II. NumPy and standard library.

Run python3 -B reproduce.py --only gaussian_windows.
Both meshes read the same transformed path. We sample its exact finite
dimensional Gaussian law at the union of all required grid points.
"""
import math
from statistics import NormalDist
import sys

import numpy as np


SEED, TRIALS, B, ALPHA = 20261215, 5000, 99, .05
CRITICAL = 1 + NormalDist().inv_cdf(1 - ALPHA/2)**2
SIZES = (4096, 16384)
SCENARIOS = [(90 + 2*i + j, H, r) for i, H in enumerate((.5, .75, .95))
             for j, r in enumerate((0., .25))]


def meshes(n):
    """Return (pair count, stride) for the power and logarithmic meshes."""
    m = int(n**.4)
    while (m + 1)**5 <= n*n:
        m += 1
    while m**5 > n*n:
        m -= 1
    return ((m, 1 + math.isqrt(math.isqrt(m-1))),
            (math.floor(n/math.log(n)**2), math.ceil(math.log(n))))


def grid(n):
    """Unique times and two arrays indexing the triples for each difference."""
    triples = [n//2 + step*np.arange(m)[:, None] + np.arange(3)
               for m, step in meshes(n)]
    points = np.unique(np.vstack(triples))
    if points[-1] > n:
        raise ValueError('window extends beyond the unit interval')
    return points/n, [np.searchsorted(points, t) for t in triples]


def factor(t, H):
    """Return marginal variances and a square root of the level covariance.

    Factor the first level and successive increments, then cumulate.
    At high H, this preserves the very small second-difference variances
    more accurately than factoring the nearly singular level covariance.
    """
    variance = t**(2*H)
    distance = np.abs(t[:, None] - t[None, :])**(2*H)
    cov = np.empty_like(distance)
    cov[0, 0] = variance[0]
    cov[0, 1:] = cov[1:, 0] = np.diff(variance - distance[:, 0])/2
    cov[1:, 1:] = -np.diff(np.diff(distance, axis=0), axis=1)/2
    return variance, np.cumsum(np.linalg.cholesky(cov), axis=0)


def observations(a, z, variance, r):
    """Corrected square and cube from two independent arrays of path levels."""
    b = r*a + math.sqrt(1-r*r)*z
    return a*a - variance, b**3 - 3*b*variance


def orders(rng, size, small, large):
    """Couple uniform permutations by deletion, retaining the identity first."""
    if small > large:
        raise ValueError('expected the logarithmic mesh to have more pairs')
    full = np.broadcast_to(np.arange(large), (size, B+1, large)).copy()
    rng.permuted(full[:, 1:], axis=2, out=full[:, 1:])
    short = full[full < small].reshape(size, B+1, small)
    return short, full


def differences(x, index):
    return x[:, index[:, 2]] - 2*x[:, index[:, 1]] + x[:, index[:, 0]]


def scores(x, y, permutations):
    """m times T for every trial and permutation, including the observed one."""
    u = x - x.mean(axis=1, keepdims=True)
    v = y - y.mean(axis=1, keepdims=True)
    products = u[:, None, :]*v[np.arange(len(v))[:, None, None], permutations]
    numerator = products.sum(axis=2)**2 + np.einsum('ijk,ijk->ij', products, products)
    denominator = (u*u).sum(axis=1)*(v*v).sum(axis=1)
    denominator[(np.ptp(x, axis=1) == 0) | (np.ptp(y, axis=1) == 0)] = 0
    return np.divide(x.shape[1]*numerator, denominator[:, None],
                     out=np.zeros_like(numerator), where=denominator[:, None] != 0)


def decisions(values, w):
    observed = values[:, :1]
    rank = (values > observed).sum(axis=1) + w*(values == observed).sum(axis=1)
    return np.column_stack((rank <= ALPHA*values.shape[1], observed[:, 0] > CRITICAL))


def simulate(row, n, H, r, trials=TRIALS):
    def stream(k):
        return np.random.Generator(np.random.PCG64([SEED, row, n, k]))

    data, ranks = stream(0), stream(1)
    times, indices = grid(n)
    variance, L = factor(times, H)
    out = np.empty((trials, 2, 2), dtype=np.int8)  # trial, mesh, calibration
    for start in range(0, trials, 100):
        size = min(100, trials-start)
        a, z = data.standard_normal((2, size, len(times))) @ L.T
        x, y = observations(a, z, variance, r)
        permutations = orders(ranks, size, len(indices[0]), len(indices[1]))
        w = ranks.random(size)
        for k, (index, perm) in enumerate(zip(indices, permutations)):
            values = scores(differences(x, index), differences(y, index), perm)
            out[start:start+size, k] = decisions(values, w)
    return out


def main():
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}')
    print(f'PCG64([{SEED}, row, n, k]), k=0 data, 1 permutations and tie breaker')
    print(f'{TRIALS} trials per setting, B={B}, alpha={ALPHA}, cutoff mT > {CRITICAL:.10f}')
    print('Corrected square and cube. Shared paths, permutations coupled by deletion, shared W.')
    print('Power mesh vs logarithmic mesh (natural log). Differences are log minus power.')
    print('Row     n    H    r   rule   counts     rates % (SE pp)       change pp (paired SE)  log-only power-only')
    for n in SIZES:
        print(f'n={n}, (m, stride) power, log: {meshes(n)}')
        for row, H, r in SCENARIOS:
            d = simulate(row, n, H, r)
            for k, label in enumerate(('rank', 'cutoff')):
                counts = d[:, :, k].sum(axis=0)
                p = counts/TRIALS
                se = np.sqrt(p*(1-p)/TRIALS)
                diff = d[:, 1, k] - d[:, 0, k]
                print(f'{row} {n:5d} {H:.2f} {r:.2f} {label:>6} {counts[0]:4d} {counts[1]:4d}'
                      f'  {100*p[0]:5.2f} ({100*se[0]:.2f}) {100*p[1]:5.2f} ({100*se[1]:.2f})'
                      f'  {100*diff.mean():+6.2f} ({100*diff.std(ddof=1)/math.sqrt(TRIALS):.2f})'
                      f'        {(diff>0).sum():4d}     {(diff<0).sum():4d}', flush=True)


if __name__ == '__main__':
    main()
