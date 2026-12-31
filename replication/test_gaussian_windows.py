"""Independent checks of Gaussian path sampling, mesh pairing and both tests."""
import math
import unittest

import numpy as np

import gaussian_windows as sim


class GaussianWindowTests(unittest.TestCase):
    def test_meshes_and_observations(self):
        rng = np.random.default_rng(782)
        for n, settings in [(4096, ((27, 3), (59, 9))),
                            (16384, ((48, 3), (173, 10)))]:
            self.assertEqual(sim.meshes(n), settings)
            times, indices = sim.grid(n)
            points = (times*n).astype(int)
            a, z = rng.standard_normal((2, 3, n+1))
            b = (a + math.sqrt(15)*z)/4
            t = np.arange(n+1)/n
            for H in (.5, .75, .95):
                x, y = sim.observations(a[:, points], z[:, points], times**(2*H), .25)
                for (m, step), index in zip(settings, indices):
                    starts = n//2 + step*np.arange(m)
                    for levels, subset in [(a**2 - t**(2*H), x),
                                           (b**3 - 3*t**(2*H)*b, y)]:
                        expected = np.diff(levels, n=2, axis=1)[:, starts]
                        np.testing.assert_allclose(sim.differences(subset, index), expected,
                                                   atol=4e-14, rtol=0.)

    def test_joint_law_at_levels_and_short_lags(self):
        for n in sim.SIZES:
            times, indices = sim.grid(n)
            for H in (.5, .75, .95):
                v, L = sim.factor(times, H)
                np.testing.assert_allclose(v, times**(2*H))
                target = (v[:, None] + v[None, :] -
                          np.abs(times[:, None]-times[None, :])**(2*H))/2
                np.testing.assert_allclose(L @ L.T, target, atol=2e-14, rtol=0.)
                for index in indices:
                    D = n**H * sim.differences(L.T, index)
                    gram = D.T @ D
                    np.testing.assert_allclose(gram.diagonal(), 4-2**(2*H),
                                               atol=1e-11, rtol=0.)
                    step = int(n*(times[index[1, 0]]-times[index[0, 0]]))
                    lag_one = -np.diff(np.arange(step-2, step+3)**(2*H), n=4)[0]/2
                    np.testing.assert_allclose(gram.diagonal(1), lag_one, atol=1e-11, rtol=0.)

    def test_paired_orders_and_scores(self):
        rng = np.random.default_rng(381)
        short, full = sim.orders(rng, 3, 27, 59)
        for i in range(3):
            for a, b in zip(short[i], full[i]):
                np.testing.assert_array_equal(a, [j for j in b if j < 27])
        for orders in (short, full):
            m = orders.shape[-1]
            target = np.broadcast_to(np.arange(m), orders.shape)
            np.testing.assert_array_equal(orders[:, 0], target[:, 0])
            np.testing.assert_array_equal(np.sort(orders), target)
            self.assertFalse(np.array_equal(orders[0], orders[1]))
            x, y = rng.normal(size=(2, 3, m))
            actual = sim.scores(x, y, orders)
            expected = np.empty_like(actual)
            for i in range(len(x)):
                u, v = x[i]-x[i].mean(), y[i]-y[i].mean()
                for j, perm in enumerate(orders[i]):
                    d11 = np.mean(u*v[perm])
                    d22 = np.mean((u*u-u.var())*(v[perm]**2-v.var()))
                    expected[i, j] = 1 + (m*d11**2 + d22)/(u.var()*v.var())
            np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=2e-14)

    def test_randomised_ties_and_cutoff(self):
        rng = np.random.default_rng(77)
        orders, _ = sim.orders(rng, 2, 27, 59)
        tied = sim.scores(np.full((2, 27), .1), rng.normal(size=(2, 27)), orders)
        np.testing.assert_array_equal(tied, 0.)
        np.testing.assert_array_equal(sim.decisions(tied, np.array([.05, .06])),
                                      [[True, False], [False, False]])
        self.assertAlmostEqual(sim.CRITICAL, 4.841458820694, places=11)
        values = np.zeros((2, 100))
        values[:, :2] = [[sim.CRITICAL], [sim.CRITICAL + .01]]
        values[:, 2:6] = 6.
        np.testing.assert_array_equal(sim.decisions(values, np.array([.5, .51])),
                                      [[True, False], [False, True]])

    def test_repeatability_across_batches(self):
        args = (93, 4096, .75, .25)
        d = sim.simulate(*args, trials=107)
        self.assertEqual(d.shape, (107, 2, 2))
        np.testing.assert_array_equal(d, sim.simulate(*args, trials=107))


if __name__ == '__main__':
    unittest.main()
