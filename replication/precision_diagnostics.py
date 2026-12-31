"""Reproduce the level-rounding diagnostics for Paper II, using NumPy only.

The sensitivity study explicitly invokes the historical constant-column
diagnostic. Only the deliberately unsafe comparisons feed differences of
the rounded levels back as direct observations. This emulates the old level calculation
on these grids. The independently constructed constant readings give the
correct tie experiment. Different seeds randomize a fixed record.
"""
import numpy as np

from transport_path_test import UnresolvedVariationError, transport_test


B, SEEDS, ALPHA = 99, 100, .05


def run(x, y, mode, kind, seed):
    return transport_test(x, y, mode, input_kind=kind, B=B, seed=seed,
                          levels_resolved=(kind == "levels" and x.dtype.kind=="f"))


def drift(n, integrated):
    t = np.arange(n + 1) / n
    if integrated:
        mode, kind = "integrated_levy", "filtered"
        x = t * t / 2
        rounded = np.diff(x, n=2)[::2]
        exact = np.full(n // 2, 1 / n**2)
    else:
        mode, kind = "levy", "increments"
        x = t
        rounded = np.diff(t)
        exact = np.full(n, 1 / n)

    raw_reject = refused = corrected_reject = 0
    for seed in range(SEEDS):
        unsafe = run(rounded, rounded, mode, kind, seed)
        raw_reject += unsafe.pvalue <= ALPHA
        try:
            level = run(x, x, mode, "levels", seed)
        except UnresolvedVariationError:
            refused += 1
            assert n == 1000
        else:
            assert n == 128 and level == unsafe
        correct = run(exact, exact, mode, kind, seed)
        assert correct.statistic == 0 and correct.equal == B + 1
        corrected_reject += correct.pvalue <= ALPHA
        if seed == 10:
            print(mode, "n", n, "distinct", len(np.unique(rounded)),
                  "unchecked score", f"{unsafe.statistic:.10f}",
                  "unchecked p", f"{unsafe.pvalue:.10f}",
                  "direct constant p", f"{correct.pvalue:.10f}")
    print("  unchecked rejections", raw_reject, "refused level tests", refused,
          "direct constant rejections", corrected_reject, "of", SEEDS)


def sensitivity():
    # A deterministic perturbation near t=.8 gives opposite increments.
    # This is a numerical resolution check, not a statistical power curve.
    for power in (52, 50, 49, 46):
        t = np.arange(1001) / 1000
        t[798] += 2.**(-power)
        try:
            checked = run(t, t, "levy", "levels", 10)
        except UnresolvedVariationError:
            print(f"perturbation 2^-{power}: unresolved")
        else:
            print(f"perturbation 2^-{power}: returned, score {checked.statistic:.10f}")


def counters():
    # Signed integer increments and levels are exactly representable here.
    rng = np.random.default_rng(104730)
    for common in (False, True):
        matches = 0
        for seed in range(SEEDS):
            m = 128
            count = rng.poisson(1 / m, size=(2, m))
            if common:
                count[1] = count[0]
            a, b = 2 * rng.binomial(count, .5) - count
            x, y = np.r_[0, a.cumsum()], np.r_[0, b.cumsum()]
            matches += (run(x, y, "levy", "levels", seed)
                        == run(a, b, "levy", "increments", seed))
        assert matches == SEEDS
        print("counter common clock", common,
              "level/direct identical results", matches, "of", SEEDS)


if __name__ == "__main__":
    print("NumPy", np.__version__, "B", B, "alpha", ALPHA, "seeds 0 to", SEEDS-1)
    print("Level checks below exercise the constant-column diagnostic with explicit opt-in")
    for grid in (128, 1000):
        for is_integrated in (False, True):
            drift(grid, is_integrated)
    sensitivity()
    counters()
