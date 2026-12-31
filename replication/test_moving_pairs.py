"""Independent characteristic-function and permutation checks for moving_pairs."""
import math
import unittest

import numpy as np

import moving_pairs as sim


def raw_scores(x, y, orders):
    """Direct uncentred characteristic functions, including both signs."""
    a = len(x)**(-.125)
    def square(t, sign):
        u = np.exp(1j*t*x)
        v = np.exp(1j*sign*t*y)
        return np.abs((u*v[orders]).mean(axis=1)-u.mean()*v.mean())**2

    plus, minus = square(a, 1), square(a, -1)
    fixed = [square(t, 1)+square(t, -1) for t in (1, np.sqrt(2), np.sqrt(3))]
    return np.column_stack((plus, plus+minus, sum(fixed), fixed[0], minus))


class MovingPairTests(unittest.TestCase):
    def test_population_from_joint_exponent(self):
        for _, beta, shared in sim.SCENARIOS:
            def phi(u, v):
                common = abs(u+v) if shared else abs(u)+abs(v)
                return math.exp(-common - abs(u)**beta - abs(v)**beta)

            for m in sim.SIZES:
                for a in sim.scales(m):
                    b = phi(a, 0)
                    # |exp(i a X)-b|^2 has these three Fourier coefficients.
                    terms = ((0., 1+b*b), (a, -b), (-a, -b))
                    second = sum(c*d*phi(u, v) for u, c in terms for v, d in terms)
                    expected = [phi(a, a)-b*b, phi(a, -a)-b*b, second/(1-b*b)**2]
                    np.testing.assert_allclose(sim.population(a, beta, shared), expected,
                                               atol=2.e-14, rtol=0.)
        self.assertAlmostEqual(sim.population(1.e-20, .5, True)[2], 2., places=8)
        self.assertGreater(sim.population(1.e-10, 1., True)[2], 1.e8)

    def test_half_stable_mixture(self):
        # Integrate the conditional Cauchy characteristic function over |G|.
        points, weights = np.polynomial.legendre.leggauss(120)
        g = 5*(points+1)
        for t in sim.scales(128):
            value = 5*np.sqrt(2/np.pi)*(weights @ np.exp(-.5*g*g-t/(2*g*g)))
            self.assertAlmostEqual(value, np.exp(-np.sqrt(t)), places=9)

    def test_quarter_stable_mixture(self):
        # Integrate twice, first over the two independent inverse-chi-square factors.
        nodes, weights = np.polynomial.legendre.leggauss(240)
        g = 5*(nodes+1)
        probs = 5*np.sqrt(2/np.pi)*weights*np.exp(-.5*g*g)
        w = .5/g**2
        for t in sim.scales(128):
            phi = probs @ np.exp(-t*w[:,None]*w[None,:]**2) @ probs
            self.assertAlmostEqual(phi, math.exp(-t**.25), places=7)
        z = np.array([.375])
        value=sim.characters(z,np.array([2.]),np.array([1.]),np.array([2.**-20]))[1,0]
        self.assertAlmostEqual(abs(value-np.exp(.375j)*np.exp(1j*2**78)),0.,places=13)

    def test_half_stable_limits(self):
        for n in (32, 64):
            self.assertAlmostEqual(sim.half_stable_limit(False, n), .05, places=12)
            self.assertAlmostEqual(sim.half_stable_limit(True, n), .217659496199, places=11)

    def test_large_axial_draw_keeps_common_phase(self):
        # A direct addition in binary64 would round away the entire Z.
        z, c, g = np.array([.375]), np.array([2.]), np.array([2.**-30])
        value = sim.characters(z, c, g)[1, 0]
        expected = np.exp(.375j)*np.exp(1j*2**60)
        self.assertAlmostEqual(abs(value-expected), 0., places=13)

    def test_scores_and_tie_breakers(self):
        rng = np.random.default_rng(419)
        n, m = 3, 37
        x, y = rng.normal(size=(2, n, m))
        orders = rng.permuted(np.broadcast_to(np.arange(m), (n, 11, m)), axis=2)
        orders[:, :2] = np.arange(m)
        def characters(v):
            return np.exp(1j*np.array(sim.scales(m))[:, None]*v[:, None, :])
        out = sim.scores(characters(x), characters(y), orders)
        for i in range(n):
            np.testing.assert_allclose(out[i], raw_scores(x[i], y[i], orders[i]),
                                       atol=3.e-15, rtol=0.)
        np.testing.assert_array_equal(out[:, 0], out[:, 1])
        tied = sim.scores(characters(x*0), characters(y), orders)
        np.testing.assert_array_equal(tied, 0.)
        uniform = np.array([[.01], [.73], [.37]])
        np.testing.assert_allclose(sim.pvalues(tied.swapaxes(0, 1), uniform),
                                   np.broadcast_to(uniform, (n, 5)))

    def test_unbatched_reproduction(self):
        m, trials = 32, 17
        for row, beta, shared in sim.SCENARIOS:
            data, ranks = (np.random.Generator(np.random.PCG64([sim.SEED, row, m, k]))
                           for k in (0, 1))
            decisions = []
            for _ in range(trials):
                c, d, z, other = data.standard_cauchy((4, m))
                if beta in (.5,.25):
                    c, d = np.array([c, d])/(2*data.standard_normal((2, m))**2)
                if beta == .25:
                    c, d = np.array([c, d])/(2*data.standard_normal((2, m))**2)**2
                x, y = c+z, d+(z if shared else other)
                orders = np.array([np.arange(m)]+[ranks.permutation(m) for _ in range(99)])
                values = raw_scores(x, y, orders)
                higher = (values > values[0]).sum(axis=0)
                ties = (values == values[0]).sum(axis=0)
                decisions.append((higher+ranks.random()*ties)/100 <= .05)
            for batch in (1, 6):
                d = sim.simulate(row, beta, shared, m, trials=trials, batch=batch)
                np.testing.assert_array_equal(d, decisions)


if __name__ == '__main__':
    unittest.main()
