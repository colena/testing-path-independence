"""Independent checks for the five unpaired locations in Paper II."""
import unittest

import numpy as np

import interpolation_experiment as ex


class InterpolationTests(unittest.TestCase):
    def test_sine_interpolation(self):
        ell = np.arange(1, 5)
        b = np.abs(ex.V)
        B = np.sin(np.outer(b, ell))
        self.assertEqual(np.linalg.matrix_rank(B), 4)
        c = (1 - np.cos(np.outer(b, ell))).sum(axis=1)
        w = np.linalg.solve(B, np.sign(ex.V) * c * np.tan(np.pi * ex.U))
        np.testing.assert_allclose(w, [1, 1, 1, -1], atol=1e-13, rtol=0)
        self.assertEqual(len(set((u, abs(v)) for u, v in ex.FIVE)), 5)

    def test_all_eight_marks(self):
        y = np.r_[ex.Y, -ex.Y]
        x = ex.X * np.repeat([1, -1], 4)
        self.assertEqual(len(set(zip(x, y))), 8)
        pairs = ex.FIVE + [ex.EXTRA] + ex.SIX
        for dt in (.01, 1., 2.5):
            def phi(z):
                return np.exp(dt * np.expm1(1j*z).mean())
            f = [phi(u*x + v*y) - phi(u*x)*phi(v*y) for u, v in pairs]
            np.testing.assert_allclose(f, ex.discrepancies(pairs, dt), atol=2e-15)
            np.testing.assert_allclose(f[:5], 0., atol=2e-15)
            self.assertGreater(f[5].real, .001)

    def test_scores_and_ties(self):
        rng = np.random.default_rng(230)
        for shared in (True, False):
            x, y = ex.increments(rng, 100, shared)
            orders = np.stack([np.arange(100)] + [rng.permutation(100) for _ in range(20)])
            def score(pairs):
                return sum(np.abs(np.exp(1j*(u*ex.X*x + v*y[orders])).mean(axis=1)
                                  - np.exp(1j*u*ex.X*x).mean()*np.exp(1j*v*y).mean())**2
                           for u, v in pairs)
            raw = np.column_stack([score(p) for p in
                                   (ex.FIVE, ex.FIVE + [ex.EXTRA], ex.SIX)])
            np.testing.assert_allclose(ex.scores(x, y, orders), raw, atol=3e-15)
            self.assertTrue(np.all(ex.scores(x*0, y, orders) == 0))


if __name__ == '__main__':
    unittest.main()
