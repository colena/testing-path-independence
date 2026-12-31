"""Near-drift independent Lévy paths. Run python3 -B near_drift.py.

The old calculation intentionally makes the unsafe assertion
levels_resolved=True to reproduce the earlier constant-column screen.
Do not use this assertion with rounded paths in applications.
"""
from fractions import Fraction

import numpy as np
from transport_path_test import (
    transport_test, UnresolvedVariationError, certified_levy_test,
)


def sample(n, p, rng):
    # Round each exact rational independently to the nearest binary64.
    def readings(v):
        levels = np.array([(i*2**p + n*int(c))/(n*2**p)
                           for i, c in enumerate(np.r_[0, v.cumsum()])])
        increments = np.array([(2**p + n*int(c))/(n*2**p) for c in v])
        return levels, increments
    a, b = rng.poisson(5/n, (2, n))
    x, dx = readings(a)
    y, dy = readings(b)
    return x, y, dx, dy


def experiment(n, p, trials=1000):
    rng = np.random.default_rng(36233)
    tally = np.zeros((3, 2, 2), dtype=int)
    for k in range(trials):
        x, y, dx, dy = sample(n, p, rng)
        try:
            transport_test(x, y, "levy", B=99, seed=k)
        except UnresolvedVariationError:
            pass
        else:
            raise AssertionError("default interface must decline floating levels")
        try:
            old = transport_test(x, y, "levy", B=99, seed=k, levels_resolved=True)
            i = int(old.pvalue <= .05)
        except UnresolvedVariationError:
            i = 2
        direct = transport_test(dx, dy, "levy", B=99, seed=k,
                                input_kind="increments")
        cert = certified_levy_test(x, y, B=99, seed=k)
        tally[i, int(direct.pvalue <= .05), int(cert.pvalue <= Fraction(1, 20))] += 1
    print("n", n, "jump 2^-", p, "trials", trials, "default refusals", trials)
    print("old: nonreject, reject, decline", tally.sum(axis=(1, 2)))
    print("direct: nonreject, reject", tally.sum(axis=(0, 2)))
    print("certified: nonreject, reject", tally.sum(axis=(0, 1)))
    print("joint: [old,direct,certified]", tally.tolist(), flush=True)
    return tally


def common_control(n, p, trials=1000):
    """Reuse the first clock of each null pair in both coordinates."""
    rng = np.random.default_rng(36233)
    certified = arrivals = 0
    for k in range(trials):
        x, _, dx, _ = sample(n, p, rng)
        cert = certified_levy_test(x, x, B=99, seed=k)
        arrivals += int((dx > 1/n).any())
        certified += int(cert.pvalue <= Fraction(1, 20))
    print("common control", p, "trials", trials, "with arrivals", arrivals,
          "certified rejections", certified, flush=True)


if __name__ == "__main__":
    print("NumPy", np.__version__, "PCG64(36233) each p; rank seeds 0:999; B=99; alpha=.05")
    for p in (49, 45, 40):
        experiment(2002, p)
    for p in (49, 45, 40):
        common_control(2002, p)
