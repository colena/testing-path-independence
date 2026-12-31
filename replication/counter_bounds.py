"""Rational enclosures for the finite grid and a constructive test."""
from fractions import Fraction as F
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Interval:
    low: F
    high: F

    def __add__(self, y):
        y = point(y)
        return Interval(self.low+y.low, self.high+y.high)
    __radd__ = __add__

    def __sub__(self, y):
        y = point(y)
        return Interval(self.low-y.high, self.high-y.low)

    def __rsub__(self, y):
        return point(y)-self

    def __mul__(self, y):
        y = point(y)
        assert min(self.low, y.low) >= 0
        return Interval(self.low*y.low, self.high*y.high)
    __rmul__ = __mul__

    def __pow__(self, n):
        """Repeated squaring with outward rounding to restrain denominator growth."""
        assert self.low >= 0 and n >= 0
        if n<=2:
            return Interval(self.low**n,self.high**n)
        half=self**(n//2)
        value=(half*half) if n%2==0 else (half*half*self)
        lo,hi=outward(value,48)
        return Interval(F(lo,10**48),F(hi,10**48))

    def inverse(self):
        assert self.low>0
        return Interval(1/self.high,1/self.low)

def point(x):
    return x if isinstance(x, Interval) else Interval(F(x),F(x))

def series(z, bessel=False):
    """Positive series at nonnegative rational z. Geometric tail after k=12."""
    z=F(z)
    assert 0<=z<1
    s=t=F(1)
    for k in range(1,14):
        t*=(z/(2*k))**2 if bessel else z/k
        if k<13:
            s+=t
    r=(z/28)**2 if bessel else z/14
    return Interval(s,s+t/(1-r))

def cell(n):
    """Single-cell probabilities and the Poisson comparison for lambda=1."""
    assert n>=3
    d=F(1,n)
    a=series(d).inverse()*series(d/2,True)**2
    r=series(d).inverse()*series(d,True)
    c=2*(r-a)
    e=F(1,2)*(1+series(2*d).inverse())
    t=n*c*a.inverse()
    et=Interval(series(t.low).low,series(t.high).high)
    return a,r,c,e,et


def bounds(n=128,alpha=F(1,20)):
    """Power intervals of the two rules and upper bound. Exact rational endpoints."""
    assert F(4,n)<=alpha<1 and isinstance(alpha,F)
    a,r,c,e,et=cell(n)
    lower=1-e**n-(1-e)**n+alpha*(2*r**n-a**n)+n*a**(n-1)*(e-a-c)
    upper=1-(a+c)**n+alpha*a**n*et
    p,q=r-a,e-a-c
    coin=(n*alpha-1)/(n-1)
    gain=n*(n-1)*a**(n-2)*(coin*p**2+2*p*q+F(1,2)*q**2)+(n*(n-1)*(n-2))*a**(n-3)*p**2*q
    return lower,lower+gain,upper


def approximation(n,alpha=F(1,20)):
    """Second-order expansion, lambda=1, using exp(-1)=exp(-1/2)^2."""
    c=1+F(3,8*n)+F(9,128*n*n)
    return 1-(1-alpha)*c*(series(F(1,2)).inverse()**2)


def bracket():
    """Original parity bound and upper bound at n=128."""
    lower,_,upper=bounds()
    assert F('.6494882643008')<lower.low<=lower.high<F('.6494882643009')
    assert F('.6494891541650')<upper.low<=upper.high<F('.6494891541651')
    return lower,upper

def parity_test(u,v,w,alpha=.05):
    """Exact integer increments of the two simulated counters, w uniform."""
    assert 1/len(u)<=alpha<1
    if not u.any() or not v.any():
        return w<=alpha
    i,j=u%2!=0,v%2!=0
    if i.any() or j.any():
        return bool(i.any() and not i.all() and np.array_equal(i,j))
    return bool((u!=0).sum()==1 and np.array_equal(u!=0,v!=0))


def enhanced_test(u,v,w,alpha=.05):
    """Improved rule on integer increments of the counters, w uniform."""
    n=len(u)
    assert n==len(v) and 4/n<=alpha<1
    if not u.any() or not v.any() or (u%2).any() or (v%2).any():
        return parity_test(u,v,w,alpha)
    x,y=u!=0,v!=0
    k,l=x.sum(),y.sum()
    if max(k,l)>2:
        return False
    if np.any(x&y):
        return True
    return bool(k==l==1 and w<=(n*alpha-1)/(n-1))


def outward(x,digits):
    """Integer numerators bounding the result after division by 10**digits."""
    return (x.low*10**digits)//1, -((-x.high*10**digits)//1)


if __name__=='__main__':
    for label,x in zip(('lower','upper'),bracket()):
        print(label,'outward bounds on probability, numerators with denominator 10^16',
              *outward(x,16))
    print("lambda=1, alpha=1/20. All bounds are outward. Columns give")
    print("n | enhanced lower | upper | expansion (all over 10^16) | n^3 (optimal power - expansion) over 10^8")
    for n in (80,128,256,512,1024):
        lower,step,upper=bounds(n)
        approx=approximation(n)
        err=Interval((step.low-approx.high)*n**3,(upper.high-approx.low)*n**3)
        print(n,'|',*outward(step,16),'|',*outward(upper,16),'|',
              *outward(approx,16),'|',*outward(err,8),flush=True)
