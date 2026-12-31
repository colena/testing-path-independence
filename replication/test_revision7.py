"""Independent checks for the four results and the moving population zero."""
import math
import unittest
import itertools
import numpy as np
import counter_bounds as cb
import fixed_stride as fs
import moving_pairs
import shrinking_scales as ss
import transport_path_test as api


class RevisionSeven(unittest.TestCase):
    def test_reciprocal_likelihood_moment(self):
        for r in (.1,.23,.42):
            v=(1/(1+r),1/(1-r))
            a=math.prod((x*(2-x))**(-.5) for x in v)
            self.assertAlmostEqual(a,(1-r*r)/math.sqrt(1-4*r*r))

    def test_local_power(self):
        p=[fs.rank(1,h) for h in range(4)]
        self.assertAlmostEqual(p[0],.05)
        self.assertTrue(all(a<b<1 for a,b in zip(p,p[1:])))
        self.assertAlmostEqual(p[2],.5021970066176483)

    def test_high_precision_adjacent_series(self):
        for H in (.5,.51,.75,.95,.999999):
            v,tail=fs.tau2(H)
            self.assertAlmostEqual(v,float(api._adjacent_variance(H)),places=12)
            if H<=.95:
                self.assertLess(tail,1.7e-10)
        self.assertAlmostEqual(fs.rank(math.sqrt(1.5)),.10752475,places=7)

    def test_same_filter_and_rank(self):
        x,y=np.random.default_rng(321).normal(size=(2,4097))
        ids=api._gaussian_indices(4096,adjacent=True)
        self.assertEqual(list(ids),list(range(2048,2075)))
        U,V=np.diff(x,2)[ids],np.diff(y,2)[ids]
        D=U[:-2]+2*U[1:-1]+U[2:]
        j=ids[:-2]
        np.testing.assert_allclose(D,x[j+4]-2*x[j+2]+x[j],atol=1e-13)
        args=dict(model='gaussian_adjacent',B=99,seed=418)
        result=api.transport_test(x,y,levels_resolved=True,**args)
        self.assertEqual(result,api.transport_test(U,V,input_kind='filtered',**args))
        u,v=U-U.mean(),V-V.mean()
        h=np.clip(.5*math.log2(np.sum((D-D.mean())**2)/(u@u)),.5,1-1/len(u))
        factor=fs.tau2(h)[0]
        denom=(u@u)*(v@v)
        score=lambda b,div: ((u@b)**2/div + (u*u)@(b*b))/denom
        obs=score(v,factor)
        self.assertAlmostEqual(obs,result.statistic)
        rng=np.random.default_rng(418)
        refs=[score(v[rng.permutation(len(u))],1.) for _ in range(99)]
        self.assertEqual(result.greater,sum(x>obs for x in refs))
        self.assertEqual(result.equal,1)
        self.assertAlmostEqual(result.pvalue,(result.greater+rng.random())/100)

    def test_degenerate_or_short(self):
        kw=dict(model='gaussian_adjacent',input_kind='filtered',B=19,seed=10)
        self.assertEqual(api.transport_test(np.ones(4),np.arange(4),**kw).equal,20)
        with self.assertRaises(ValueError):
            api.transport_test(np.ones(3),np.ones(3),**kw)
        with self.assertRaises(ValueError):
            api.transport_test(np.ones(4),np.arange(4),weight=2,**kw)

    def test_finite_bracket(self):
        lo,hi=cb.bracket()
        self.assertLess(lo.high,hi.low)
        self.assertLess(hi.high-lo.low,9e-7)
        self.assertLess(hi.high,1-.95/math.e)

    def test_conditional_level_parity(self):
        for u in ([1,0,0,0],[1,2,1,0],[2,0,0,0],[1,1,1,1]):
            u=np.array(u)
            for v in ([0,1,0,0],[1,1,0,2],[0,0,0,-2],[1,1,1,1]):
                tests=[cb.parity_test(u,np.array(w),.5,.25)
                       for w in itertools.permutations(v)]
                self.assertLessEqual(sum(tests),6)
        self.assertTrue(cb.parity_test(np.zeros(4),np.ones(4),.2,.25))
        self.assertFalse(cb.parity_test(np.zeros(4),np.ones(4),.3,.25))

    def test_shrinking_examples(self):
        a=1.e-6
        f,v=ss.population(a,True)
        self.assertAlmostEqual(f/(v*a**3),1.25,places=4)
        self.assertEqual(ss.population(a,False)[0],0)
        for shared in (True,False):
            first=ss.simulate(128,shared,15)
            self.assertEqual(first.shape,(2,15))
            np.testing.assert_array_equal(first,ss.simulate(128,shared,15))

    def test_moving_zero_variance_ratio(self):
        a=2.**(-60)
        for b,q,r in ((.25,1,1.),(.5,1,2.),(1,a,.25)):
            plus,minus,ratio=moving_pairs.population(a,b,True)
            self.assertEqual(plus,0)
            self.assertGreater(minus,0)
            self.assertAlmostEqual(q*ratio,r,places=6)


if __name__=='__main__':
    unittest.main()
