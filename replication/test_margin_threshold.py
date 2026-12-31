"""Cross-check the finite-support certificate and paired permutation tests."""
from fractions import Fraction
import unittest

import numpy as np

import margin_threshold as sim


class MarginThresholdTests(unittest.TestCase):
    def test_exact_rate_bound(self):
        zero, rows, bound = sim.rate_certificate()
        signed = (-3, -2, -1, 1, 2, 3)
        self.assertEqual(rows, [-3, 3])
        self.assertEqual(set(zero), {(x, y) for x in rows for y in signed})
        self.assertEqual(bound, Fraction(1, 3))
        for x in signed:
            for y in signed:
                z = np.expm1(2j*np.pi*x/3)*np.expm1(1j*np.pi*y/2)
                p, q = sim.twice_real_kernel(x, y)
                self.assertAlmostEqual((p+q*np.sqrt(3))/2, z.real)
                if x in rows:
                    self.assertAlmostEqual(abs(z), 0.)
                else:
                    self.assertGreater(z.real, 0.)

    def test_population_from_signed_atoms(self):
        for _, h, shared in sim.ROWS:
            atoms = []
            for s in (-1, 1):
                if shared:
                    atoms.append((s, s, 1/6))
                else:
                    atoms.extend([(s, 0, 1/6), (0, s, 1/6)])
                for j in range(2, h+1):
                    r = 1/(3*(h-1))
                    atoms.extend([(s*j, 0, r), (0, s*j, r)])

            def phi(u, v):
                return np.exp(sim.STEP*sum(r*np.expm1(1j*(u*x+v*y))
                                          for x, y, r in atoms))

            a = 2*np.pi/(h+1)
            expected = [phi(a, b)-phi(a, 0)*phi(0, b) for b in (a, -a)]
            np.testing.assert_allclose(sim.population(h, shared), expected, atol=1e-15)

    def test_permutations_against_raw_empirical_values(self):
        rng = np.random.default_rng(559)
        for _, h, shared in sim.ROWS:
            a = 2*np.pi/(h+1)
            for m in sim.SIZES:
                x, y = sim.increments(rng, m, h, shared)
                orders = np.array([np.arange(m)] + [rng.permutation(m) for _ in range(9)])
                f = np.exp(1j*a*x)
                g = np.exp(1j*a*y[orders])

                def score(z):
                    return abs((f*z).mean(axis=1)-f.mean()*z.mean(axis=1))**2

                raw = np.column_stack([score(g), score(g)+score(g.conj())])
                d = raw-raw[0]
                reference = np.where(abs(d) < 1e-15, 0, np.sign(d))
                got = sim.ranks_at_scale(x, y, h, orders)
                np.testing.assert_array_equal(got, reference)
                np.testing.assert_array_equal(
                    sim.ranks_at_scale(x+(h+1)*np.arange(m), y, h, orders), got)

    def test_constant_character_ties_and_reproducibility(self):
        x = np.arange(128)
        orders = np.array([x, x[::-1], np.roll(x, 2)])
        for row, h, shared in sim.ROWS:
            z = sim.ranks_at_scale(x, x*(h+1), h, orders)
            np.testing.assert_array_equal(z, np.zeros((3, 2)))
            np.testing.assert_allclose(sim.pvalues(z, .37), [.37, .37])
            d = sim.simulate(row, h, shared, 128, trials=15)
            self.assertEqual(d.shape, (15, 2))
            np.testing.assert_array_equal(d, sim.simulate(row, h, shared, 128, trials=15))


if __name__ == '__main__':
    unittest.main()
