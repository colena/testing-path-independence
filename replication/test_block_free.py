"""Raw scores and characteristic exponents for the block-free experiment."""
import unittest

import numpy as np

import block_free as sim


def designs():
    def cells(p, q):
        return [(p, p), (p, -q), (q, -p), (q, q)]

    h = np.sqrt(2)
    eight = cells(1, 2) + cells(h, h+1)
    u = (1, h, -h-1)
    return eight[:-1], eight, [(a, b) for a in u for b in u]


class BlockFreeTests(unittest.TestCase):
    def test_population(self):
        e, f = np.array([[1., 1., -1., -1.], [1., -1., 1., -1.]])
        h, t = np.sqrt(2), np.pi/np.sqrt(2)
        self.assertTrue(-1 < sim.RHO < 0)
        for _, _, rho in sim.SCENARIOS:
            def phi(a, b):
                x, y = 4*np.pi*a, 2*t*b
                extra = np.cos(t*b) - 1
                if rho is None:
                    return np.exp(np.cos(x)+np.cos(y)-2+extra)
                weights = (1 + rho*e*f)/4
                return np.exp(weights @ np.exp(1j*(x*e + y*f)) - 1 + extra)

            def contrast(a, b):
                return phi(a, b) - phi(a, 0.)*phi(0., b)

            fm, fp, f1 = sim.signals(rho)
            self.assertAlmostEqual(fm, 0., places=13)
            self.assertAlmostEqual(fp, 0. if rho is None else .313923433731, places=11)
            self.assertAlmostEqual(f1, 0. if rho is None else .093480174875, places=11)
            for size, pairs in enumerate(designs(), 7):
                self.assertEqual(len({(abs(a), abs(b)) for a, b in pairs}), size)
                for a, b in pairs:
                    expected = {(h+1, h+1): fp, (-h-1, -h-1): fp, (h, 1): f1}
                    self.assertAlmostEqual(abs(contrast(a, b)-expected.get((a, b), 0.)), 0., places=13)

    def test_scores_against_all_raw_locations(self):
        rng = np.random.default_rng(700)
        m = 39
        orders = np.array([np.arange(m)]+[rng.permutation(m) for _ in range(19)])
        for _, _, rho in sim.SCENARIOS:
            dx, dy = sim.record(rng, m, rho)
            out = sim.scores(dx, dy, orders)
            self.assertGreater(out[0, 0], 0.)
            for row, order in zip(out, orders):
                x, y = 4*np.pi*dx, np.pi*dy[order]/np.sqrt(2)

                def square(a, b):
                    joint = np.exp(1j*(a*x+b*y)).mean()
                    prod = np.exp(1j*a*x).mean()*np.exp(1j*b*y).mean()
                    return abs(joint-prod)**2

                raw = [sum(square(a, b) for a, b in pairs) for pairs in designs()]
                np.testing.assert_allclose(row, raw, atol=4e-14, rtol=0.)

    def test_exact_ties(self):
        dx = np.array([1, -1, 2, -2, 0])
        dy = np.array([3, -3, 2, -2, 1])
        # Reversing both coordinates across a centrally symmetric sample
        # sends each character to its conjugate, preserving all scores.
        dy[-1] = 0
        orders = np.array([[0, 2, 1, 3, 4], [3, 1, 2, 0, 4]])
        out = sim.scores(dx, dy, orders)
        np.testing.assert_array_equal(out[0], out[1])
        self.assertTrue(np.all(out[0] > 0.))
        flat = sim.scores(dx*0, dy, orders)
        np.testing.assert_array_equal(flat, np.zeros_like(flat))
        np.testing.assert_array_equal(sim.pvalues(flat, .36), [.36]*3)

    def test_repeatability(self):
        for row, _, rho in sim.SCENARIOS:
            runs = [sim.simulate(row, 32, rho, trials=13) for _ in range(2)]
            self.assertEqual(runs[0].shape, (13, 3))
            np.testing.assert_array_equal(*runs)


if __name__ == '__main__':
    unittest.main()
