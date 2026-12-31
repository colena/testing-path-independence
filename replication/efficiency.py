"""Two power comparisons in the transformed Gaussian model.

Run python3 -B reproduce.py --only efficiency
Rows of arrays are independent records. No permutation calibration is used.
"""
from math import sqrt
from statistics import NormalDist

import numpy as np

from transport_path_test import _adjacent_variance

N = NormalDist()
Z = N.inv_cdf(.975)


def power(h):
    """Two-sided Gaussian power at level .05 and shift h."""
    return N.cdf(h-Z)+N.cdf(-h-Z)


def _centre(x):
    return x-x.mean(axis=-1,keepdims=True)


def _ss(x):
    return np.sum(x*x,axis=-1)


def _scale(x):
    a = np.max(np.abs(x), axis=-1, keepdims=True)
    return x/np.where(a > 0, a, 1.)


def estimate(u):
    """Hurst estimate from first-column second differences at steps one and two."""
    m = u.shape[-1]
    qu = _ss(_centre(u))
    qd = _ss(_centre(u[...,:-2]+2*u[...,1:-1]+u[...,2:]))
    good = (qu > 0) & (qd > 0)
    h = .5*(np.log2(np.where(good,qd,1.))-np.log2(np.where(good,qu,1.)))
    return np.clip(h,.5,1-1/m)


def gamma(H,m):
    """Adjacent, unit-variance second-difference covariance at scalar or vector H."""
    d = 2*(np.asarray(H,dtype=float)-1.)
    if np.any((d < -1) | (d >= 0) | ~np.isfinite(d)):
        raise ValueError("H must lie in [1/2,1)")
    # Remove the quadratic, whose fourth difference vanishes.
    k = np.abs(np.arange(-2.,m+2.))
    a = k**2*np.expm1(d[...,None]*np.log(np.maximum(1.,k)))
    c = np.diff(a,4,axis=-1)/(8*np.expm1(d[...,None]*np.log(2.)))
    idx = np.arange(m)
    return c[...,np.abs(idx[:,None]-idx)]


def weights(u,n):
    """Return H estimates, M u and trace factors for rescaled rows u."""
    m = u.shape[-1]
    h = estimate(u)
    ridge = (1/sqrt(m)+sqrt(m/n))**(1/3)
    val,vec = np.linalg.eigh(gamma(h,m))
    if (val <= 0).any():
        raise FloatingPointError("Covariance lost positive definiteness")
    inv = 1/(val+ridge)
    coef = np.einsum('...ji,...j->...i',vec,u)
    weighted = np.einsum('...ij,...j->...i',vec,coef*inv)
    q = np.sqrt(np.mean((val*inv)**2,axis=-1))
    return h,weighted,q


def _cosine(u,v,mu=None):
    num = np.sum((u if mu is None else mu)*v,axis=-1)
    den = np.sqrt(_ss(u)*_ss(v))
    return sqrt(u.shape[-1])*np.divide(num,den,out=np.zeros_like(den),where=den>0)


def prewhiten(u,v,n,*,trace=True):
    """Absolute normal score on resolved adjacent second differences.

    Supply two real vectors or two arrays with a record on each row and
    n equal to the number of mesh intervals in [0,1]. Use a two-sided
    normal cutoff. Set trace=False for the unadjusted regularised statistic.
    The covariance step requires O(m^2) storage and O(m^3) time per record.
    """
    if np.iscomplexobj(u) or np.iscomplexobj(v):
        raise ValueError("real observations required")
    u,v = (np.asarray(t,dtype=float) for t in (u,v))
    if (u.ndim not in (1,2) or u.shape != v.shape or u.shape[-1]<4
            or not np.isfinite(u).all() or not np.isfinite(v).all()
            or not isinstance(n,(int,np.integer)) or n < n//2+u.shape[-1]+1):
        raise ValueError("need at least four paired finite readings fitting the mesh")
    u,v = _scale(u),_scale(v)
    _,mu,q = weights(u,n)
    return np.abs(_cosine(u,v,mu))/(q if trace else 1)


def _reject(u,v,tau2=1):
    """Analytic cutoff for the original score or for the corrected adjacent score."""
    u,v = _centre(u),_centre(v)
    return (u.shape[-1]*(np.sum(u*v,axis=1)**2/tau2+_ss(u*v))
            >(1+Z**2)*_ss(u)*_ss(v))


def summarize(h,rows,limits):
    arr = np.concatenate(rows,axis=1).astype(float)
    pct = 100*arr.mean(axis=1)
    diff = arr[-1]-arr[0]
    se = 100*diff.std(ddof=1)/sqrt(len(diff))
    print("h", h,"counts",*arr.sum(axis=1).astype(int),"percent",*np.round(pct,3),
          "last minus first (pp), paired SE",round(pct[-1]-pct[0],3),round(se,3),
          "limits %",*(f'{100*power(z):.3f}' for z in limits))


def adjacent(H,n=65536,m=84,trials=20000):
    """Hermite transformations at m+2 equally spaced times in the local window."""
    rng = np.random.default_rng([728014,round(100*H)])
    t = .5+np.arange(m+2)/n
    s = t**(2*H)
    C = .5*(s[:,None]+s[None,:]-abs(t[:,None]-t[None,:])**(2*H))
    L = np.linalg.cholesky(C)
    results = {h:[] for h in (0,1,2)}
    factors = []
    for i in range(0,trials,100):
        k = min(trials-i,100)
        w,b = rng.standard_normal((2,k,m+2))@L.T
        u = _scale(np.diff(w*w-s,2,axis=1))
        hh,mu,q = weights(u,n)
        tau2 = _adjacent_variance(hh)
        factors.extend(q)
        for h in results:
            r = h/sqrt(m)
            y = r*w+sqrt(1-r*r)*b
            v = _scale(np.diff(y**3-3*s*y,2,axis=1))
            raw = np.abs(_cosine(u,v,mu))
            results[h].append(np.array([_reject(u,v,tau2),raw>Z,raw>Z*q]))
    print(f'H {H:.2f} mean trace factor {np.mean(factors):.6f}')
    for h,rows in results.items():
        summarize(h,rows,(h/sqrt(_adjacent_variance(H)),h,h))


def brownian(n=65536,m=84,trials=20000):
    """Spaced triples and all successive returns at the same ordered times."""
    rng = np.random.default_rng(728012)
    ell = int(np.ceil(m**.25))
    t = (n//2+np.arange(m)[:,None]*ell+np.arange(3)).ravel()/n
    dt = np.diff(t,prepend=0)
    results = {h:[] for h in (0,1,2)}
    for i in range(0,trials,200):
        k = min(trials-i,200)
        w,b = (rng.standard_normal((2,k,len(t)))*np.sqrt(dt)).cumsum(axis=2)
        X = w**2-t
        for h in results:
            r = h/sqrt(m)
            y = r*w+sqrt(1-r*r)*b
            Y = y**3-3*t*y
            u,v = (np.diff(q.reshape(k,m,3),n=2,axis=2)[:,:,0] for q in (X,Y))
            a,d = (np.diff(q,axis=1)/np.sqrt(dt[1:]) for q in (X,Y))
            results[h].append(np.array([_reject(u,v),abs(_cosine(a,d))>Z]))
    for h,rows in results.items():
        summarize(h,rows,(h,sqrt(3)*h))


if __name__=='__main__':
    print('NumPy',np.__version__,'20000 trials, n=65536 m=84, nominal 5%, r=h/sqrt(m)')
    print('Spaced, PCG64 728012, analytic cutoff and all returns')
    brownian()
    print('Adjacent, PCG64 [728014,round(100H)], corrected, regularised, trace-adjusted')
    for H in (.5,.75,.95):
        adjacent(H)
