"""Exact constants, covariance identities and endpoint tests for the nested grids."""
from fractions import Fraction as Q
from math import exp, pi, sqrt
from statistics import NormalDist
import unittest
import numpy as np
from two_resolutions import levels, av, c, central_probability, small_change


class TwoGrids(unittest.TestCase):
    def test_constants(self):
        # Elementary convergents of pi and bounds on sqrt(2/pi).
        lo, hi=Q(797884,10**6), Q(797886,10**6)
        self.assertTrue(lo**2*Q(355,113)<2<hi**2*Q(103993,33102))

        def tail(x):
            # Integral of the alternating Taylor bounds through terms 32 and 33.
            term=total=x
            for j in range(1,34):
                term*=-x*x*Q(2*j-1,2*j*(2*j+1))
                total+=term
            return 1-hi*(total-term),1-lo*total

        l,u=Q(1959,1000),Q(1961,1000)
        self.assertTrue(tail(l)[0]>Q(1,20)>tail(u)[1])
        self.assertLess(Q(1385,1000)**2*2,l*l)
        self.assertLess(Q(277,100)**2,2*l*l)
        self.assertLess(tail(Q(1385,1000))[1],Q(167,1000))
        self.assertLess(tail(Q(277,100))[1],Q(6,1000))

        def curv(w0,w1,t):
            self.assertGreater(t*t,w1)
            s=term=Q(1)
            for j in range(1,20):
                term*=w0/(2*j)
                s+=term
            return hi*w1*w1*t*(w1-3)/(4*l**4*s)

        w0,w1=Q(81622,10000),Q(81623,10000)
        self.assertTrue((w0-5)**2<10<(w1-5)**2)
        self.assertLess(curv(w0,w1,Q(28571,10000)),Q(225,1000))
        self.assertLess(curv(u*u,u*u,Q(19611,10000)),Q(5,100))

    def test_central_rule(self):
        # The sign of the centred change does not matter. Boundary points
        # are excluded and a degenerate scale cannot trigger rejection.
        values=np.array([0., -2*c, c/2, -c/2, c, 0.])
        scales=np.array([1., 2., 1., 1., 1., 0.])
        np.testing.assert_array_equal(small_change(values,scales),
                                      [True,False,True,True,False,False])
        self.assertAlmostEqual(central_probability(1.),.05)
        normal=NormalDist()
        for v in (1.e-6, .03, .7, 1., 1.5, 2.):
            prob=normal.cdf(c/sqrt(v))-normal.cdf(-c/sqrt(v))
            self.assertAlmostEqual(central_probability(v),prob)

    def test_central_tangent_bound_and_signs(self):
        # Check the tangent lower bound and the strict gain for symmetric
        # two-point distributions of the rotation variable in Supplement E.5.
        slope=c*exp(-c*c/2)/sqrt(2*pi)
        for v in (1.e-6,c*c/3,.4,1.,1.5,1.999):
            self.assertGreaterEqual(central_probability(v)+1.e-15,.05+slope*(1-v))
        for r in (-.99,-.9,-.25,.25,.9,.99):
            for t in (0.,.2,.7,.999):
                powers=[central_probability((1-r*r)/(1+r*u)) for u in (t,-t)]
                self.assertGreater(sum(powers)/2,.05)
                self.assertLess(sum(powers)/2,1.)

    def test_endpoint_and_half_increments(self):
        n=41
        x,y=np.random.default_rng(3982).normal(size=(2,11,2*n+1))
        x[:,0]=y[:,0]=0
        a,b=x[:,:-1:2],y[:,:-1:2]
        X,Y=x[:,-1],y[:,-1]
        d,e=a.var(1),b.var(1)
        A=av(a*b)-av(a)*av(b)
        C=X*Y-X*av(b)-Y*av(a)
        L,mu,sd=levels(x,y,2,False)
        M=levels(x,y,2,True)[0]
        np.testing.assert_allclose((M-L)*np.sqrt(d*e),C/n-X*Y/n**2,atol=1e-14)
        np.testing.assert_allclose(L*np.sqrt(d*e),A)
        h,k=x[:,1::2]-a,y[:,1::2]-b
        a0,b0=a-av(a)[:,None],b-av(b)[:,None]
        fine=av(x[:,:-1]*y[:,:-1])-av(x[:,:-1])*av(y[:,:-1])
        np.testing.assert_allclose(n*(A-fine),-.5*(a0*k+b0*h+h*k).sum(1)
                                   +n*av(h)*av(k)/4,atol=1e-13)
        p=b0-(A/d)[:,None]*a0
        q=a0-(A/e)[:,None]*b0
        np.testing.assert_allclose(mu,(-C/4-A*(X*av(a)/2-X*X/4)/(2*d)
                                       -A*(Y*av(b)/2-Y*Y/4)/(2*e))/np.sqrt(d*e))
        for r in (-.95,0,.5,.99):
            np.testing.assert_allclose(av(p*p+q*q+2*r*p*q)/(16*d*e),
                                       sd**2*(1-2*r*A/(d+e)))
            P=(a+b)/sqrt(2*(1+r))
            Q0=(a-b)/sqrt(2*(1-r))
            t=(P.var(1)-Q0.var(1))/(P.var(1)+Q0.var(1))
            np.testing.assert_allclose(1-2*r*A/(d+e),(1-r*r)/(1+r*t))


if __name__=='__main__':
    unittest.main()
