"""Direct formula and permutation checks. Run python3 -B -m unittest -v."""
import unittest

import numpy as np

import lattice_experiments as lattice
import design_experiments as design
from functools import partial
from transport_path_test import transport_test as _transport_test

# Arithmetic tests take the supplied levels themselves as resolved.
transport_test = partial(_transport_test, levels_resolved=True)


def levels(increments):
    return np.r_[0.0, np.cumsum(increments)]


def direct_score(x, y, model):
    """Compute directly from increments without the production helpers."""
    if model == 'levy_moment':
        x2 = (x - x.mean())**2
        y2 = (y - y.mean())**2
        return np.mean(x2 * y2) - x2.mean() * y2.mean()
    if model == 'levy_long':
        pairs = [(a, sign*a) for a in np.sqrt([1., 2., 3.])
                 for sign in (1., -1.)]
    elif model == 'levy_long_unpaired':
        h = np.sqrt(2)
        pairs = [(1, 1), (1, -2), (2, -1), (2, 2), (h, h),
                 (h, -1-h), (h+1, -h), (h+1, h+1)]
    elif model == 'levy_long_unpaired_grid':
        u = [1., np.sqrt(2.), -1.-np.sqrt(2.)]
        pairs = [(a, b) for a in u for b in u]
    elif model == 'levy_long_residue':
        pairs = [(a, b) for a in (1., np.sqrt(2.))
                 for b in (1., -1., np.sqrt(2.), 2 - np.sqrt(2.))]
    else:
        pairs = [(a, b) for a in (1., np.sqrt(2.))
                 for b in (-np.sqrt(2.), -1., 1., np.sqrt(2.))]
    return sum(abs(np.exp(1j*(a*x + b*y)).mean()
                   - np.exp(1j*a*x).mean()*np.exp(1j*b*y).mean())**2
               for a, b in pairs)


LONG_MODELS = ('levy_long', 'levy_long_eight', 'levy_long_residue',
               'levy_long_unpaired', 'levy_long_unpaired_grid', 'levy_moment')


class LongRecordTests(unittest.TestCase):
    def test_score_and_upper_tail_ranks(self):
        # These continuous data exercise the ungrouped implementation.
        rng = np.random.default_rng(1921)
        x, y = [levels(a) for a in rng.normal(size=(2, 24))]
        dx, dy = np.diff(x), np.diff(y)
        ref = np.random.default_rng(1729)
        orders = [ref.permutation(dx.size) for _ in range(49)]
        tie = ref.random()
        for model in LONG_MODELS:
            with self.subTest(model=model):
                score = direct_score(dx, dy, model)
                larger = sum(direct_score(dx, dy[o], model) > score for o in orders)
                result = transport_test(x, y, model, B=49, seed=1729)
                self.assertEqual(result.pairs, dx.size)
                self.assertAlmostEqual(result.statistic, score, places=13)
                self.assertEqual((result.greater, result.equal), (larger, 1))
                self.assertAlmostEqual(result.pvalue, (larger + tie) / 50)

    def test_repeated_increments(self):
        # The observations occupy fewer distinct joint cells than rows.
        rng = np.random.default_rng(258)
        dx, dy = rng.integers(-2, 3, size=(2, 128))
        for model in LONG_MODELS:
            with self.subTest(model=model):
                result = transport_test(levels(dx), levels(dy), model, B=9, seed=1)
                self.assertAlmostEqual(result.statistic, direct_score(dx, dy, model),
                                       places=13)

    def test_negative_moment_and_rescaling(self):
        dx = np.array([1, -1, 0, 0])
        dy = np.array([0, 0, 1, -1])
        base = transport_test(levels(dx), levels(dy), 'levy_moment', B=99, seed=3)
        scaled = transport_test(levels(dx+1), levels(2*dy-3), 'levy_moment',
                                B=99, seed=3)
        self.assertEqual(base.statistic, -0.25)
        self.assertGreater(base.greater, 0)
        self.assertEqual(scaled.statistic, 4 * base.statistic)
        self.assertEqual(scaled.pvalue, base.pvalue)

    def test_identical_randomisation_on_ties(self):
        x = np.arange(13.)
        y = levels(np.arange(12.))
        rng = np.random.default_rng(1234)
        for _ in range(19):
            rng.permutation(12)
        tie = rng.random()
        for model in LONG_MODELS:
            with self.subTest(model=model):
                result = transport_test(x, y, model, B=19, seed=1234)
                self.assertEqual((result.statistic, result.greater, result.equal),
                                 (0., 0, 20))
                self.assertAlmostEqual(result.pvalue, tie)
                safe = transport_test(x, y, model, B=19, seed=1234, randomized=False)
                self.assertEqual(safe.pvalue, 1.)

    def test_jump_missed_by_two_sign_paired_groups(self):
        # At (1, ±1) the first exponential is constant. At (sqrt(2),
        # ±sqrt(2)) the second is constant. The third group sees the jump.
        counts = np.array([0., 1., 1., 0., 1., 0.])
        dx = 2*np.pi*counts
        dy = 2*np.pi*counts/np.sqrt(2.)
        for a in np.sqrt([1., 2.]):
            for b in [a, -a]:
                ecf = np.exp(1j*(a*dx + b*dy)).mean()
                product = np.exp(1j*a*dx).mean() * np.exp(1j*b*dy).mean()
                self.assertLess(abs(ecf - product), 1.e-14)
        result = transport_test(levels(dx), levels(dy), 'levy_long', B=19, seed=3)
        self.assertGreater(result.statistic, 0.01)

    def test_invalid_inputs(self):
        for model in LONG_MODELS:
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    transport_test([0, 1], [0, 1, 2], model)
                with self.assertRaises(ValueError):
                    transport_test([0, np.inf], [0, 1], model)
                with self.assertRaises(ValueError):
                    transport_test([0, 1], [0, 1], model, B=0)
        with self.assertRaises(ValueError):
            transport_test([0, 1.e180, 0], [0, 1, 2], 'levy_moment')

    def test_minimum_pairs(self):
        for model in (*LONG_MODELS, 'levy', 'levy_long_random', 'integrated_levy'):
            n = 2 if model == 'integrated_levy' else 1
            with self.subTest(model=model):
                levels_one = np.arange(n + 1.)
                with self.assertRaisesRegex(ValueError, "at least two"):
                    transport_test(levels_one, levels_one, model)
                levels_two = np.arange(2*n + 1.)
                self.assertEqual(transport_test(levels_two, levels_two, model,
                                                B=9, seed=3).pairs, 2)
        with self.assertRaisesRegex(ValueError, "even"):
            transport_test(np.arange(6.), np.arange(6.), 'integrated_levy')

    def test_single_frequency_ranks(self):
        x, y = map(levels, np.random.default_rng(606).normal(size=(2, 27)))
        a, b = 2*np.pi/3, -np.pi/2
        u, v = np.exp(1j*a*np.diff(x)), np.exp(1j*b*np.diff(y))
        def check(order):
            return abs((u*v[order]).mean() - u.mean()*v.mean())**2
        observed = check(np.arange(27))
        rng = np.random.default_rng(398)
        larger = sum(check(rng.permutation(27)) > observed for _ in range(39))
        res = transport_test(x, y, "levy_long_single", frequency=(a, b), B=39, seed=398)
        self.assertAlmostEqual(res.statistic, observed, places=13)
        self.assertEqual((res.greater, res.equal), (larger, 1))
        self.assertAlmostEqual(res.pvalue, (larger + rng.random()) / 40)

    def test_frequency_inputs(self):
        x = np.arange(5.)
        for freq in (None, (), 1., (0., 1.), (2., np.nan), (1., np.inf),
                     (False, 1.), (1., 2j), (1, 2, 3), (10**500, 1)):
            with self.assertRaises((TypeError, ValueError)):
                transport_test(x, x, "levy_long_single", frequency=freq, B=1)
        with self.assertRaises(ValueError):
            transport_test(x, x, 'levy_long', frequency=(1., 2.), B=1)
        tied = transport_test(x, x, 'levy_long_single', frequency=(1., 2.), B=9)
        self.assertEqual((tied.statistic, tied.equal), (0., 10))

    def test_random_scale_is_fixed_during_permutations(self):
        x, y = map(levels, np.random.default_rng(701).normal(size=(2, 25)))
        rng = np.random.default_rng(55)
        a = rng.uniform(1., 2.)
        dx, dy = np.diff(x), np.diff(y)
        def score(order):
            return sum(abs(np.exp(1j*a*(dx + s*dy[order])).mean()
                           - np.exp(1j*a*dx).mean()*np.exp(1j*s*a*dy).mean())**2
                       for s in (1., -1.))
        ref = score(np.arange(dx.size))
        larger = sum(score(rng.permutation(dx.size)) > ref for _ in range(99))
        result = transport_test(x, y, 'levy_long_random', seed=55, B=99)
        self.assertAlmostEqual(result.statistic, ref, places=13)
        self.assertEqual((result.greater, result.equal), (larger, 1))
        self.assertAlmostEqual(result.pvalue, (larger + rng.random()) / 100)


class LatticeTests(unittest.TestCase):
    def test_compound_poisson_characteristic_functions(self):
        # Evaluate all six complex CFs from the four atoms, without using
        # the real-log calculation in the paper or the simulator.
        e, f = np.array([[1, 1, -1, -1], [1, -1, 1, -1]])
        self.assertTrue(-1 < lattice.RHO < 0)
        for rho in (0., lattice.RHO):
            prob = (1 + rho*e*f) / 4
            self.assertTrue(np.all(prob > 0))
            self.assertAlmostEqual(prob.sum(), 1.)
            def phi(u, v):
                phase = u*lattice.X*e + v*lattice.Y*f
                return np.exp(prob @ np.exp(1j*phase) - 1)
            values = np.array([phi(a, b) - phi(a, 0)*phi(0, b)
                               for a in np.sqrt([1., 2., 3.]) for b in (a, -a)])
            np.testing.assert_allclose(values[:4], 0., atol=2e-14)
            np.testing.assert_allclose(values[4:], lattice.population(rho),
                                       atol=2e-14, rtol=0.)
            if rho == lattice.RHO:
                self.assertLess(abs(values[4]), 2e-14)
                self.assertAlmostEqual(values[5].real, 0.780520263065, places=11)
            else:
                self.assertAlmostEqual(np.vdot(values, values).real,
                                       0.096591546992, places=11)

    def test_lattice_scores_and_ties(self):
        rng = np.random.default_rng(628)
        scale = 1.27
        for _, rho in lattice.MODELS:
            dx, dy = lattice.increments(rng, 32, rho)
            x, y = lattice.X * dx, lattice.Y * dy
            orders = np.array([np.arange(32)] + [rng.permutation(32) for _ in range(19)])
            values = lattice.scores(dx, dy, scale, orders)
            for row, order in zip(values, orders):
                def term(a, b):
                    u, v = np.exp(1j*a*x), np.exp(1j*b*y[order])
                    return abs((u*v).mean() - u.mean()*v.mean())**2
                a = np.sqrt(3.)
                five = term(a, a)
                six = five + term(a, -a)
                block = term(scale, scale) + term(scale, -scale)
                np.testing.assert_allclose(row, [0., five, six, block],
                                           atol=2e-14, rtol=0.)
            self.assertAlmostEqual(lattice.pvalues(values, .37)[0], .37)
            if rho == lattice.RHO:
                self.assertGreater(values[0, 1], 1e-9)



class DesignTests(unittest.TestCase):
    def test_known_block_api(self):
        rng = np.random.default_rng(97)
        x, y = map(levels, design.brownian_jumps(rng, 39, design.R))
        dx, dy = np.diff(x), np.diff(y)
        ref = np.random.default_rng(25)
        orders = np.array([np.arange(39)] + [ref.permutation(39) for _ in range(49)])
        result = transport_test(x, y, 'levy_long_known', scale=design.A, seed=25, B=49)
        vals = design.known_scores(dx, dy, orders)
        self.assertAlmostEqual(vals[0, 2], result.statistic, places=13)
        self.assertAlmostEqual(result.pvalue, design.pvalues(vals, ref.random())[2])
        self.assertEqual(result.pairs, 39)
        # The user chooses the scale, which is kept fixed for all ranks.
        for scale in (0, -1, np.nan, np.inf, None, 1j, True, [1.]):
            with self.assertRaises((ValueError, TypeError)):
                transport_test(x, y, 'levy_long_known', scale=scale, B=1)
        with self.assertRaises(ValueError):
            transport_test(x, y, 'levy_long', scale=design.A, B=1)
        flat = transport_test(np.ones_like(x), y, 'levy_long_known',
                              scale=0.125, seed=25, B=49)
        self.assertEqual((flat.statistic, flat.equal), (0., 50))

    def test_population_from_characteristic_exponents(self):
        e, f = np.array([[1, 1, -1, -1], [1, -1, 1, -1]])
        for _, kind, name, p in design.SCENARIOS:
            with self.subTest(scenario=(kind, name)):
                known = kind == 'known'
                h, dt = (1., .25) if known else (4*np.pi, 1.)
                a = np.pi/2 if known else np.sqrt(2.)
                r = p if known and p is not None else 0.
                rho = p if not known and p is not None else 0.
                prob = (1. + rho * e * f) / 4
                self.assertTrue((prob > 0).all())
                def phi(u, v):
                    brown = -.5*(u*u + v*v + 2*r*u*v) if known else 0.
                    if p is None:
                        jump = np.cos(h*u) + np.cos(h*v) - 2
                    else:
                        jump = prob @ np.exp(1j*h*(u*e + v*f)) - 1.
                    return np.exp(dt*(brown + jump))
                def contrast(u, v):
                    return phi(u, v) - phi(u, 0)*phi(0, v)
                z = [contrast(a, b) for b in (a, -a)]
                np.testing.assert_allclose(z, design.population(kind, p),
                                           atol=2e-14, rtol=0.)
                if p:
                    self.assertLess(abs(z[0]), 2e-14)
                    self.assertGreater(z[1].real, .2)
                if not known:
                    for u in (-1., 1., a):
                        for v in (-1., 1., a):
                            if u != a or v != a or p == design.RHO:
                                self.assertLess(abs(contrast(u, v)), 2e-14)

    def test_arbitrary_single_query_with_given_marginals(self):
        for u, v in [(1., 1.), (2., -3.), (1.e-5, 2.5), (2*np.pi, .5), (-3., -4.)]:
            r = (1 - np.cos(u))*(1 - np.cos(v))/(u*v)
            self.assertLessEqual(abs(r), 1.)
            for t in (.25, 1., 4.):
                joint = np.exp(t*(-.5*(u*u + v*v + 2*u*v*r) + np.cos(u)*np.cos(v)-1))
                marg = lambda w: np.exp(t*(-.5*w*w + np.cos(w)-1))
                self.assertAlmostEqual(joint, marg(u)*marg(v), places=13)

    def test_all_design_columns_against_empirical_formula(self):
        rng = np.random.default_rng(703)
        m = 47
        orders = np.array([np.arange(m)] + [rng.permutation(m) for _ in range(11)])
        for _, kind, name, p in design.SCENARIOS:
            with self.subTest(scenario=(kind, name)):
                if kind == 'known':
                    x, y = design.brownian_jumps(rng, m, p)
                    values = design.known_scores(x, y, orders)
                else:
                    dx, dy = design.increments(rng, m, p)
                    values = design.grid_scores(dx, dy, orders)
                    x, y = 4*np.pi*dx, 4*np.pi*dy
                for row, order in zip(values, orders):
                    z = y[order]
                    def score(a, b):
                        joint = np.exp(1j*(a*x + b*z)).mean()
                        marg = np.exp(1j*a*x).mean() * np.exp(1j*b*z).mean()
                        return abs(joint - marg)**2
                    def block(a):
                        return score(a, a) + score(a, -a)
                    six = direct_score(x, z, 'levy_long')
                    eight = direct_score(x, z, 'levy_long_eight')
                    if kind == 'known':
                        a = np.pi/2
                        expected = [score(a, a), score(a, -a), block(a), six, eight]
                    else:
                        b = np.sqrt(2.)
                        three = sum(score(a, s*c) for a, c in ((1, 1), (1, b), (b, 1))
                                    for s in (1., -1.))
                        expected = [three, three + score(b, b), eight, six, block(.125)]
                    np.testing.assert_allclose(row, expected, atol=3e-14, rtol=0.)


if __name__ == '__main__':
    unittest.main()
