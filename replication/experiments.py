"""Reproduce the path independence rejection counts.

Place this file next to transport_path_test.py and run
    python3 -B reproduce.py --only experiments
NumPy and the standard library are sufficient. Each scenario uses independent
PCG64 streams for observations and permutation/tie randomisation. The reported
counts include rejection when a randomised p-value equals the nominal level.
The long-record tests use identical data, permutations and tie breakers.
The Cauchy rows use only the Fourier tests, since the fourth moment is infinite.
The rescaled common-clock scenario also uses the same records as the original
common clock, with its second coordinate doubled. All paths start at zero.
"""
import sys
from time import perf_counter
import numpy as np
from transport_path_test import transport_test

SEED = 20261215
TRIALS = 5000
B = 99
ALPHA = 0.05
N_GAUSSIAN = 4096
N_LEVY = 128


def gaussian_pair(rng, r):
    """Corrected square and cube of Brownian motions with correlation r."""
    n = N_GAUSSIAN
    a, b = rng.standard_normal((2, n))
    g = np.r_[0., np.cumsum(a)] / np.sqrt(n)
    h = np.r_[0., np.cumsum(r * a + np.sqrt(1. - r * r) * b)] / np.sqrt(n)
    t = np.arange(n + 1) / n
    return g * g - t, h**3 - 3. * t * h


def signed_poisson_pair(rng, shared, horizon):
    """Rate-one symmetric compound Poisson marginals, unit jumps in modulus."""
    n = N_LEVY
    delta = horizon / n
    if shared:
        # Split the common rate-one process by its four equiprobable marks
        # (+,+), (+,-), (-,+), (-,-). This includes multiple jumps per cell.
        pp, pm, mp, mm = rng.poisson(delta / 4., size=(4, n))
        any_shared = bool((pp + pm + mp + mm).any())
        dx = pp + pm - mp - mm
        dy = pp - pm + mp - mm
    else:
        # Independent rate-one processes with equiprobable positive/negative marks.
        xp, xm, yp, ym = rng.poisson(delta / 2., size=(4, n))
        any_shared = False
        dx, dy = xp - xm, yp - ym
    return np.r_[0, np.cumsum(dx)], np.r_[0, np.cumsum(dy)], any_shared


def run(row, model, parameter):
    rng = np.random.Generator(np.random.PCG64([SEED, row, 0]))
    ranks = np.random.Generator(np.random.PCG64([SEED, row, 1]))
    n = N_GAUSSIAN if model == 'gaussian' else N_LEVY
    horizon = 1
    label = ('r=' + str(parameter) if model == 'gaussian'
             else 'shared' if parameter else 'independent')
    rejected = 0
    strata = [[0, 0], [0, 0]]  # (rejections, trials) by absence/presence of a shared jump
    for _ in range(TRIALS):
        if model == 'gaussian':
            x, y = gaussian_pair(rng, parameter)
        else:
            x, y, any_shared = signed_poisson_pair(rng, parameter, horizon)
        result = transport_test(x, y, model, B=B, seed=ranks, randomized=True,
                                levels_resolved=(model == "gaussian"))
        reject = int(result.pvalue <= ALPHA)
        rejected += reject
        if model == 'levy' and parameter:
            strata[any_shared][0] += reject
            strata[any_shared][1] += 1
    rate = rejected / TRIALS
    print(f'{row} {model:10s} {label:11s} {n:5d} {horizon:4d} {result.pairs:5d}'
          f'  {rejected:3d}/{TRIALS}   {rate:.5f}   {np.sqrt(rate*(1-rate)/TRIALS):.5f}',
          flush=True)
    if model == 'levy' and parameter:
        for name, (count, total) in zip(('No common jump', 'At least one common jump'), strata):
            print(f'    {name}: {count}/{total}', flush=True)


LONG_TESTS = ('levy_long', 'levy_long_eight', 'levy_moment')


def brownian_pair(rng, r):
    """N_LEVY consecutive unit-length Brownian increments."""
    a, b = rng.standard_normal((2, N_LEVY))
    return a, r*a + np.sqrt(1-r*r)*b


def cauchy_pair(rng, shared):
    """Unit increments A+C and B+C (shared) or B+D (independent)."""
    a, b, c, d = rng.standard_cauchy((4, N_LEVY))
    return a+c, b+(c if shared else d)


def long_record_scenario(row, label, scale=1):
    data = np.random.Generator(np.random.PCG64([SEED, row, 0]))
    models = LONG_TESTS[:2] if row in (8, 9) else LONG_TESTS
    # Each method draws the same B permutation orders and tie breaker on
    # every trial, including trials with a constant column. Identically
    # seeded generators therefore keep these draws paired throughout.
    ranks = [np.random.Generator(np.random.PCG64([SEED, row, 1]))
             for _ in models]
    decisions = np.empty((TRIALS, len(models)), dtype=np.int8)
    for trial in range(TRIALS):
        if row in (8, 9):
            x, y = cauchy_pair(data, row == 9)
        elif row == 7:
            x, y = brownian_pair(data, 0.30)
        else:
            x, y, _ = signed_poisson_pair(data, row == 6, N_LEVY)
            x, y = np.diff(x), scale * np.diff(y)
        for k, model in enumerate(models):
            result = transport_test(x, y, model, B=B, seed=ranks[k], randomized=True,
                                    input_kind="increments")
            decisions[trial, k] = result.pvalue <= ALPHA
    assert all(gen.bit_generator.state == ranks[0].bit_generator.state
               for gen in ranks)
    print(f'Row {row}  {label}')
    for name, d in zip(models, decisions.T):
        rate = d.mean()
        se = np.sqrt(rate * (1 - rate) / TRIALS)
        print(f'  {name:16s}  {d.sum():4d}/{TRIALS}   {rate:.5f}   {se:.5f}'
              f'   {100*rate:5.2f}% ({100*se:.2f} pp)')
    for k, name in enumerate(('eight', 'moment')[:len(models)-1], 1):
        diff = decisions[:, 0] - decisions[:, k]
        se = diff.std(ddof=1) / np.sqrt(TRIALS)
        print(f'  Six minus {name:6s}    {100*diff.mean():+6.2f} pp'
              f'   paired MC SE {100*se:.2f} pp'
              f'   six only {(diff > 0).sum()}, comparator only {(diff < 0).sum()}',
              flush=True)


def main():
    scenarios = [('gaussian', r) for r in (0., 0.5, 0.9)]
    scenarios += [('levy', shared) for shared in (False, True)]
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}')
    print(f'Seed {SEED}, PCG64([seed,row,stream]), stream 0 for data, 1 for ranks.')
    print(f'B={B}, alpha={ALPHA}, randomized=True, trials per row={TRIALS}')
    print('Fixed interval. Brownian square and cube, rate-one signed counters.')
    print('ID Model      Parameter       n    T Pairs  Rejected  Rate      MC_SE')
    start = perf_counter()
    for row, (model, parameter) in enumerate(scenarios):
        run(row, model, parameter)
        print(f'Row {row} done, elapsed {perf_counter()-start:.1f}s', file=sys.stderr)
    print(f'Long record. {N_LEVY} increments of unit duration, paired tests.')
    print('  Method            Rejected    Rate      MC_SE     Percent (SE)')
    for row, name, scale in [(5, 'Separate clocks', 1), (6, 'Common clock', 1),
                             (6, 'Common clock, second coordinate doubled', 2),
                             (7, 'Brownian increments, r=0.30', 1),
                             (8, 'Cauchy, independent', 1),
                             (9, 'Cauchy, shared component', 1)]:
        long_record_scenario(row, name, scale)
        print(f'{name} done, elapsed {perf_counter()-start:.1f}s', file=sys.stderr)


if __name__ == '__main__':
    main()
