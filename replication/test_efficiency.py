"""Independent formula checks for the Gaussian local benchmarks."""
import unittest
from math import sqrt

import numpy as np

from efficiency import gamma, estimate, prewhiten, _cosine, power


class GaussianEfficiencyTest(unittest.TestCase):
    def test_brownian_covariance(self):
        m = 84
        wanted = np.eye(m)-.5*(np.eye(m,k=1)+np.eye(m,k=-1))
        np.testing.assert_allclose(gamma(.5,m),wanted,atol=1.e-11)

    def test_fractional_covariance_from_levels(self):
        t = np.arange(1.,15.)
        for H in (.55,.75,.95):
            s = t**(2*H)
            levels = .5*(s[:,None]+s[None,:]-abs(t[:,None]-t[None,:])**(2*H))
            cov = np.diff(np.diff(levels,n=2,axis=1),n=2,axis=0)
            np.testing.assert_allclose(gamma(H,len(t)-2),cov/(4-2**(2*H)),atol=1.e-11)
        for H in (.5,.99,1-1/84):
            self.assertGreater(np.linalg.eigvalsh(gamma(H,84)).min(),0)

    def test_direct_solve(self):
        m,n = 17,16384
        U,V = np.random.default_rng(82).normal(size=(2,4,m))
        self.assertGreater(np.max(estimate(U)),.5)
        for i,(u,v) in enumerate(zip(U,V)):
            lag2 = u[:-2]+2*u[1:-1]+u[2:]
            h = np.clip(.5*np.log2(np.sum((lag2-lag2.mean())**2)
                                  /np.sum((u-u.mean())**2)),.5,1-1/m)
            self.assertAlmostEqual(h,estimate(u))
            C = gamma(h,m)
            M = np.linalg.inv(C+(1/sqrt(m)+sqrt(m/n))**(1/3)*np.eye(m))
            q = np.sqrt(np.trace(C@M@C@M)/m)
            unscaled = sqrt(m)*abs(u@M@v)/np.sqrt((u@u)*(v@v))
            self.assertAlmostEqual(prewhiten(u,v,n,trace=False),unscaled)
            self.assertAlmostEqual(prewhiten(U,V,n)[i],unscaled/q)
            self.assertAlmostEqual(prewhiten(-.7*u,15*v,n),unscaled/q)

    def test_limits_and_cosine(self):
        self.assertAlmostEqual(power(0),.05)
        self.assertAlmostEqual(power(2*sqrt(3)),.933727,places=6)
        u = np.arange(5.)
        self.assertAlmostEqual(_cosine(u,2*u),sqrt(5))
        self.assertEqual(prewhiten(np.zeros(5),u,32),0.)

    def test_invalid_arguments(self):
        for u,v,n in [([1.,2.],[2.,3.],19),([0.,1.,2.,3.],[1.,2.,3.,4.],4),
                      ([1.,2.,3.,np.inf],[2.,3.,4.,5.],20)]:
            with self.assertRaises(ValueError):
                prewhiten(u,v,n)


if __name__ == '__main__':
    unittest.main()
