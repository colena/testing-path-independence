"""Direct checks of all eight locations per design, before lattice reduction."""
import unittest

import numpy as np

import grid_classification as grid


def raw_grids():
    t = np.sqrt(2.)
    for w in (1 + t, 2 - t, -t):
        yield [(a, b) for a in (1., t) for b in (1., -1., t, w)]


class GridClassificationTests(unittest.TestCase):
    def test_discrepancies_from_compound_poisson_exponents(self):
        t = np.sqrt(2.)
        e, f = np.array([[1., 1., -1., -1.], [1., -1., 1., -1.]])
        self.assertTrue(0 < grid.RHO < 1)
        prob = (1 + grid.RHO * e * f) / 4
        self.assertAlmostEqual(prob.sum(), 1.)
        self.assertTrue(np.all(prob > 0))
        for _, _, rho in grid.SCENARIOS:
            def phi(a, b):
                if rho is None:
                    return np.exp(np.cos(a*grid.H) + np.cos(b*grid.K) - 2)
                atoms = np.exp(1j*(a*grid.H*e + b*grid.K*f))
                return np.exp(prob @ atoms - 1.)

            def contrast(a, b):
                return phi(a, b) - phi(a, 0.) * phi(0., b)

            fp, fm = grid.population(rho)
            np.testing.assert_allclose([contrast(t, t), contrast(t, -t)],
                                       [fp, fm], atol=2e-14, rtol=0)
            self.assertLess(abs(fp), 2e-14)
            if rho is not None:
                self.assertAlmostEqual(fm, .062159254369, places=11)
            for j, pairs in enumerate(raw_grids()):
                self.assertEqual(len(set(pairs)), 8)
                self.assertTrue(all((-a, -b) not in pairs for a, b in pairs))
                values = [contrast(*z) for z in pairs]
                expected = [0.] * 6 + [fp, fp if j == 0 else fm]
                np.testing.assert_allclose(values, expected, atol=2e-14, rtol=0)

    def test_all_empirical_scores_against_raw_values(self):
        rng = np.random.default_rng(774)
        m = 47
        orders = np.array([np.arange(m)] + [rng.permutation(m) for _ in range(19)])
        for _, _, rho in grid.SCENARIOS:
            dx, dy = grid.increments(rng, m, rho)
            values = grid.scores(dx, dy, orders)
            np.testing.assert_array_equal(values[:, 1], values[:, 2])
            self.assertGreater(values[0, 0], 0.)
            for row, order in zip(values, orders):
                x, y = grid.H * dx, grid.K * dy[order]

                def term(a, b):
                    joint = np.exp(1j*(a*x + b*y)).mean()
                    marg = np.exp(1j*a*x).mean() * np.exp(1j*b*y).mean()
                    return abs(joint - marg)**2

                raw = [sum(term(a, b) for a, b in pairs) for pairs in raw_grids()]
                np.testing.assert_allclose(row, raw, atol=3e-14, rtol=0)

    def test_ties_and_constant_character(self):
        x = np.array([0, 0, 1, -1])
        y = np.array([1, 2, 1, 0])
        orders = np.array([[0, 1, 2, 3], [1, 0, 2, 3], [3, 2, 1, 0]])
        values = grid.scores(x, y, orders)
        np.testing.assert_array_equal(values[0], values[1])
        flat = grid.scores(x, np.full_like(y, 3), orders)
        np.testing.assert_array_equal(flat, np.zeros_like(flat))
        np.testing.assert_allclose(grid.pvalues(flat, .42), [.42] * 3)


if __name__ == '__main__':
    unittest.main()
