"""Checks for the sharper counter bounds and the single moving location."""
import itertools
import math
import unittest
from fractions import Fraction as F

import numpy as np
import counter_bounds as cb
import one_point as op


class CounterBounds(unittest.TestCase):
    def test_outward(self):
        x=cb.Interval(F(-1,3),F(1,3))
        self.assertEqual(cb.outward(x,2),(-34,34))
        y=cb.Interval(F(4,5),F(6,7))
        interval=y**513
        self.assertLessEqual(interval.low,y.low**513)
        self.assertGreaterEqual(interval.high,y.high**513)

    def test_certificates(self):
        a,b,c=cb.bounds()
        self.assertLess(a.high,b.low)
        self.assertLess(b.high,c.low)
        self.assertLess(c.high-b.low,F('3.63e-9'))
        self.assertGreater(b.low,F('0.6494891505404157'))
        self.assertLess(b.high,F('0.6494891505404158'))
        self.assertLess(c.high,F('0.64948915416506'))
        for n in [80,128,256,512,1024]:
            _,lo,hi=cb.bounds(n)
            t=cb.approximation(n)
            self.assertGreater(n**3*(lo.low-t.high),F('.0055'))
            self.assertLess(n**3*(hi.high-t.low),F('.0133'))

    def test_conditional_level(self):
        n=10
        alpha=.4
        for k in range(4):
            for l in range(4):
                x=2*(np.arange(n)<k)
                outcomes=[]
                for ids in itertools.combinations(range(n),l):
                    y=np.zeros(n,dtype=int)
                    y[list(ids)]=2
                    # The only random rejection probabilities are 2/5 and 1/3.
                    outcomes.extend(cb.enhanced_test(x,y,(i+.5)/15,alpha) for i in range(15))
                prob=np.mean(outcomes)
                self.assertLessEqual(prob,alpha+1e-14)
                if min(k,l)==0 or (k,l)==(1,1):
                    self.assertAlmostEqual(prob,alpha)

    def test_increment_patterns(self):
        # Exhaust the 4^5 all-even records with per-cell states zero, either
        # axis, or both axes active. Conditional coin c=(5*.8-1)/4=.75.
        n=5
        states=np.array([[0,0],[2,0],[0,2],[2,2]])
        A,p,q=.6,.15,.1
        probs=np.array([A,p,p,q])
        gain=0.
        for ind in itertools.product(range(4),repeat=n):
            x,y=states[list(ind)].T
            if not x.any() or not y.any():
                continue
            s=np.mean([float(cb.enhanced_test(x,y,(i+.5)/4,.8))-
                       float(cb.parity_test(x,y,(i+.5)/4,.8)) for i in range(4)])
            self.assertGreaterEqual(s,0.)
            gain+=s*np.prod(probs[list(ind)])
        formula=n*(n-1)*A**(n-2)*(.75*p**2+2*p*q+q*q/2)+n*(n-1)*(n-2)*A**(n-3)*p*p*q
        self.assertAlmostEqual(gain,formula)


class OnePoint(unittest.TestCase):
    def test_true_discrepancy(self):
        for m in (2,128,4096,2**120):
            a,b=op.frequencies(m)
            self.assertAlmostEqual(b*math.log(1/a),a)
            self.assertEqual(op.population(a,b,False),0)
            joint=math.exp(op.RATE*(math.cos(a)*math.cos(b)-1)-op.SIGMA**2*(a*a+b*b)/2)
            margins=math.exp(op.RATE*(math.cos(a)+math.cos(b)-2)-op.SIGMA**2*(a*a+b*b)/2)
            self.assertAlmostEqual(joint-margins,op.population(a,b))
        self.assertAlmostEqual(op.population(a,b)/(a*b)**2,op.RATE/4,places=7)

    def test_centered_permutations(self):
        rng=np.random.default_rng(356)
        x,y=rng.normal(size=(2,3,45))
        orders=rng.permuted(np.broadcast_to(np.arange(45),(3,11,45)),axis=2)
        orders[:,0]=np.arange(45)
        one,pair=op.scores(x,y,orders)
        a,b=op.frequencies(45)
        for i,perms in enumerate(orders):
            for j,ids in enumerate(perms):
                def discrepancy(t):
                    z=np.exp(1j*a*x[i])
                    w=np.exp(1j*t*y[i,ids])
                    return abs((z*w).sum()-z.sum()*w.mean())**2
                self.assertAlmostEqual(one[i,j],discrepancy(b))
                self.assertAlmostEqual(pair[i,j],discrepancy(a)+discrepancy(-a))

    def test_limits_and_seed(self):
        self.assertAlmostEqual(op.fixed_scale_power(512**(-1/8)),.06650938141711771)
        self.assertAlmostEqual(op.fixed_scale_power(2.**-3),.27302548345338923)
        for shared in (True,False):
            checks=op.simulate(128,shared,17)
            np.testing.assert_array_equal(checks,op.simulate(128,shared,17))
            self.assertEqual(checks.shape,(2,17))


if __name__=='__main__':
    unittest.main()
