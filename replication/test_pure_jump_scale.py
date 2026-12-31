"""Check the new experiments by independent population and empirical calculations."""
import math
import unittest

import numpy as np

import pure_jump_scale as sim


def raw_scores(x, y, a):
    """Direct joint empirical transform minus the product of marginal transforms."""
    return [abs(np.exp(1j*a*(x+s*y)).mean()
                - np.exp(1j*a*x).mean()*np.exp(1j*s*a*y).mean())**2
            for s in (1, -1)]


class PureJumpScaleTests(unittest.TestCase):
    def test_population_jump_by_individual_atoms(self):
        for shared in (False, True):
            atoms = []
            for k in (1, -1, 2, -2, 3, -3):
                atoms.extend([(k, k)] if shared and abs(k) == 3 else [(k, 0), (0, k)])

            def phi(u, v):
                exponent = sum(np.exp(1j*(u*x + v*y)) - 1 for x, y in atoms)/6
                return np.exp(exponent)

            a = sim.A
            expected = [phi(a, s*a) - phi(a, 0)*phi(0, s*a) for s in (1, -1)]
            np.testing.assert_allclose(sim.jump_population(shared), expected, atol=1e-15)

    def test_jump_integer_scores(self):
        rng = np.random.default_rng(712)
        for m in sim.SIZES:
            for shared in (False, True):
                x, y = sim.jumps(rng, m, shared)
                orders = np.array([np.arange(m)] + [rng.permutation(m) for _ in range(15)])
                reference = np.array([raw_scores(x, y[o], math.pi/6) for o in orders])
                reference = np.column_stack((reference, reference.sum(axis=1)))
                z = sim.jump_coefficients(x, y, orders)
                actual = (z[..., 0] + math.sqrt(3)*z[..., 1])/(16*m**4)
                np.testing.assert_allclose(actual, reference, rtol=0, atol=2e-15)
                np.testing.assert_array_equal(sim.compare_jump(z), np.sign(reference-reference[0]))
                # Shifts by 12 preserve both scores even if they vary by increment.
                shifted = y + 12*rng.integers(-100, 101, m)
                np.testing.assert_array_equal(sim.jump_coefficients(x, shifted, orders), z)

    def test_exact_comparison_and_ties(self):
        # a^2 - 3 b^2 = 1 even after a^2 and b^2 exceed the int64 range.
        a, b = 1, 0
        for _ in range(20):
            a, b = 2*a + 3*b, a + 2*b
        self.assertEqual(a*a-3*b*b, 1)
        z = np.array([[[0, 0]], [[a, -b]], [[-a, b]], [[0, 0]]], dtype=np.int64)
        np.testing.assert_array_equal(sim.compare_jump(z).ravel(), [0, 1, -1, 0])
        # Constant character in one margin forces three simultaneous ties.
        m = 32
        x, y = 12*np.arange(m), np.arange(m)
        orders = np.array([y, y[::-1], np.roll(y, 4)])
        signs = sim.compare_jump(sim.jump_coefficients(x, y, orders))
        np.testing.assert_array_equal(signs, np.zeros((3, 3)))
        np.testing.assert_allclose(sim.pvalues(signs, .34), [.34]*3)

    def test_brownian_population_and_scores(self):
        rng = np.random.default_rng(3507)
        m = 32
        scales = [1., 1.45, m, m + .8]
        for r in (0., .6):
            covariance = np.array([[1., r], [r, 1.]])
            for a in scales:
                expected = []
                for s in (1, -1):
                    w = np.array([a, s*a])
                    expected.append(math.exp(-.5*w @ covariance @ w) - math.exp(-a*a))
                np.testing.assert_allclose(sim.brownian_population(r, a), expected)
            x, y = rng.multivariate_normal([0., 0.], covariance, size=m).T
            orders = np.array([np.arange(m)] + [rng.permutation(m) for _ in range(7)])
            expected = [[sum(raw_scores(x, y[o], a)) for a in scales] for o in orders]
            np.testing.assert_allclose(sim.brownian_scores(x, y, scales, orders),
                                       expected, atol=4e-15, rtol=0)

    def test_reproducible_paired_decisions(self):
        for row, kind, parameter in sim.SCENARIOS:
            d = sim.simulate(row, kind, parameter, 32, trials=17)
            self.assertEqual(d.shape, (17, 3 if kind == 'jump' else 4))
            np.testing.assert_array_equal(d, sim.simulate(row, kind, parameter, 32, trials=17))


if __name__ == '__main__':
    unittest.main()
