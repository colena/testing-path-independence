"""Rank enclosures, original precision and independent drift plus jumps."""
from fractions import Fraction
from itertools import permutations
from math import comb, factorial
import unittest

import numpy as np

import transport_path_test as api
from near_drift import sample


def centered(a):
    n = len(a)-1
    return [n*(y-x) - (a[-1]-a[0]) for x, y in zip(a, a[1:])]


def numerator(u, v):
    w = [x*y for x, y in zip(u, v)]
    return sum(w)**2 + sum(i*i for i in w)


class CertifiedTests(unittest.TestCase):
    def test_near_drift(self):
        x, y, dx, dy = sample(2002, 49, np.random.default_rng(36233))
        opts = dict(seed=0, B=99)
        with self.assertRaisesRegex(api.UnresolvedVariationError, 'increments'):
            api.transport_test(x, y, 'levy', **opts)
        # Deliberate misuse reproduces the old false rejection.
        legacy = api.transport_test(x, y, 'levy', levels_resolved=True, **opts)
        self.assertLess(legacy.pvalue, .05)
        direct = api.transport_test(dx, dy, 'levy', input_kind='increments', **opts)
        self.assertGreater(direct.pvalue, .05)
        self.assertEqual(api.certified_levy_test(x, y, **opts).pvalue, 1)

    def test_no_implicit_resolution(self):
        t = np.arange(129)/128.
        for mode in ("levy", "levy_long", "levy_moment", "integrated_levy",
                     "gaussian", "gaussian_wide", "gaussian_adjacent"):
            with self.subTest(mode=mode):
                with self.assertRaises(api.UnresolvedVariationError):
                    api.transport_test(t, t, mode, B=9)
        x = np.arange(129)
        self.assertEqual(api.transport_test(x, x, "levy", B=9).equal, 10)
        # An exact lattice must pass even beside a large additive offset.
        shifted = 2**50 - np.array([5,4,2,0])
        self.assertEqual(api.transport_test(shifted, shifted, "levy", B=19, seed=3),
                         api.transport_test(np.diff(shifted), np.diff(shifted),
                                            "levy", B=19, seed=3, input_kind="increments"))
        with self.assertRaises(api.UnresolvedVariationError):
            api.transport_test(x, 2**60+x, "levy", B=9)
        with self.assertRaises(TypeError):
            api.transport_test(x, x, "levy", levels_resolved="False")
        with self.assertRaises(ValueError):
            api.transport_test(x, x, "levy", levels_resolved=True,
                               input_kind='increments')

    def test_valid_certificate_can_reject(self):
        x = np.r_[0., np.zeros(40), np.ones(60)]
        res = api.certified_levy_test(x, x, B=99, seed=3)
        self.assertEqual(res.pairs, 100)
        self.assertLessEqual(res.pvalue, Fraction(1, 20))
        self.assertEqual(res.pvalue, Fraction(1+res.possible_competitors, 100))

    def test_drift_cannot_be_certified(self):
        for dtype in (np.float16, np.float32, np.float64):
            t = (np.arange(1001)/1000).astype(dtype)
            self.assertEqual(api.certified_levy_test(t, t, B=9).pvalue, 1)

    def test_bound_holds_for_exact_rational_preimages(self):
        # Grid levels need not themselves be exactly representable.
        rng = np.random.default_rng(444)
        for dtype in (np.float16, np.float32, np.float64):
            for _ in range(20):
                a, b = [[Fraction(int(j), 97) for j in arr]
                        for arr in rng.integers(-150, 150, size=(2, 19))]
                u, v = centered(a), centered(b)
                orig = numerator(u, v)
                g = np.random.default_rng(3321)
                competitors = sum(numerator(u, [v[i] for i in g.permutation(18)]) >= orig
                                  for _ in range(19))
                res = api.certified_levy_test(np.array(a, dtype=dtype),
                                              np.array(b, dtype=dtype), B=19, seed=3321)
                self.assertGreaterEqual(res.possible_competitors, competitors)

    def test_extreme_values_and_exact_integer_operations(self):
        for dtype in (np.float16, np.float32, np.float64):
            info = np.finfo(dtype)
            x = np.array([0, info.smallest_subnormal, -info.tiny,
                          info.max, -info.max], dtype=dtype)
            a, b = api._enclose_centered(x)
            for order in permutations(range(4)):
                order = np.array(order)
                c, d = a[order], b[order]
                low, high = api._numerator_bounds((a,b), (c,d))
                for u in (a,b):
                    for v in (c,d):
                        val = numerator(u.tolist(), v.tolist())
                        self.assertLessEqual(low, val)
                        self.assertGreaterEqual(high, val)

    def test_distortion_bound(self):
        # Rational enclosures of the two negative exponentials. The tail
        # of exp(+x) is bounded by a geometric series for 0 <= x <= 5.
        def exp_minus(t):
            total = sum(t**k/factorial(k) for k in range(51))
            extra = (t**51/factorial(51))/(1-t/52)
            return 1/(total+extra), 1/total
        n = 100001
        clock = sum(Fraction(5**k, factorial(k)) for k in range(11))
        arm = exp_minus(Fraction(5))[0]*clock-exp_minus(Fraction(400000, n))[1]
        self.assertGreater(arm, 0)
        self.assertGreater(arm**2, Fraction(".937001"))
        self.assertEqual(2**53 % n, 49156)
        d = 50000*Fraction(49156, 16*n)**2
        self.assertGreater(d, Fraction("47.19"))
        score = ((d-Fraction(20,16)-Fraction(100,n))/(d+100+Fraction(20,16)))**2
        self.assertGreater(score, Fraction(".095"))
        miss = comb(99,5)*((Fraction(1,n)+Fraction(1,n-1))/Fraction(".095"))**5
        self.assertLess(miss, Fraction("3e-11"))
        self.assertGreater(arm**2*(1-miss), Fraction(".937"))

    def test_invalid_inputs(self):
        f = np.arange(4.)
        for x in (np.array([1, 2, 3]), [0., 1.], [1., 2., np.inf, 4.],
                  np.array([1j, 2j, 3j, 4j]), f[1:], f[:, None],
                  np.ma.array(f, mask=[1,0,0,0])):
            with self.assertRaises((ValueError, TypeError)):
                api.certified_levy_test(x, f, B=2)
        for B in (0, -1, 1.5, True):
            with self.assertRaises((ValueError, TypeError)):
                api.certified_levy_test(f, f, B=B)


if __name__ == "__main__":
    unittest.main()
