"""Local Gaussian experiment using adjacent second differences.

python3 -B reproduce.py --only fixed_stride
The R trials within each H share drivers and randomizations across procedures.
The observed score alone is adjusted, as in the corrected adjacent test.
"""
import math
from statistics import NormalDist
from decimal import Decimal as D, localcontext
import numpy as np
from transport_path_test import _adjacent_variance

z = NormalDist().inv_cdf(.975)
def cutoff(tau, h=0.0):
    return (math.erfc((z-h)/(tau*math.sqrt(2)))+
            math.erfc((z+h)/(tau*math.sqrt(2))))/2

def rank(tau, h=0.0, order=64):
    # Integrate over the standard normal innovation, |Z|<=10.
    roots, weights = np.polynomial.legendre.leggauss(order)
    def integrand(y):
        p = math.erfc(abs(tau*y+h)/math.sqrt(2))
        return (math.exp(-y*y/2)/math.sqrt(2*math.pi) *
                math.fsum(math.comb(99,j)*p**j*(1-p)**(99-j) for j in range(5)))
    return math.fsum(.5*w*integrand(j+.5*(t+1))
                     for j in range(-10,10) for t,w in zip(roots,weights))

def tau2(H, K=512):
    # Use high precision to avoid cancellation in the fourth difference.
    with localcontext() as ctx:
        ctx.prec=45
        p = 2*D(str(H))
        c = 2*(4-D(2)**p)
        v = [D(j)**p for j in range(K+3)]
        cov = lambda k: -(v[k+2]-4*v[k+1]+6*v[k]-4*v[k-1]+v[abs(k-2)])/c
        t = 1+2*sum(cov(j)**2 for j in range(1,K+1))
        tail = 2*(p*(p-1)*(p-2)*(p-3)/c)**2*D(K-2)**(2*p-7)/(7-2*p)
        return float(t),float(tail)

def adjacency():
    print('H | tau^2 | tail bound | rank size % | cutoff size % | corrected rank h=2 %')
    for H in [.5,.75,.95]:
        v,tail=tau2(H)
        tau=math.sqrt(v)
        for t,h in [(tau,0.),(1.,2/tau)]:
            assert abs(rank(t,h)-rank(t,h,128))<1.e-11
        print(f'{H:.2f}  {v:.10f}  {tail:.3g}  {100*rank(tau):.6f}  '
              f'{100*cutoff(tau):.6f}  {100*rank(1.,2/tau):.6f}')
    print('Spaced rank / cutoff % for h=0,1,2,3')
    for h in range(4):
        print(h,100*rank(1.,h),100*cutoff(1.,h))



n,m,B,R = 65536,84,99,10000

def center(x):
    return x-x.mean(axis=1,keepdims=True)

def estimate(u,d):
    """u is centred, d contains lag-two differences, one sample per row."""
    q=(u*u).sum(1)
    w=(center(d)**2).sum(1)
    hh=np.full(q.shape,.5)
    good=(q>0)&(w>0)
    hh[good]=.5*np.log2(w[good]/q[good])
    return _adjacent_variance(np.clip(hh,.5,1-1/m))


def check(H):
    t=.5+np.arange(m+2)/n
    s=t**(2*H)
    C=.5*(s[:,None]+s[None,:]-abs(t[:,None]-t[None,:])**(2*H))
    L=np.linalg.cholesky(C)
    rng=np.random.default_rng([71431,round(100*H)])
    blocks=[]
    for start in range(0,R,100):
        size=min(100,R-start)
        a,z=rng.standard_normal((2,size,m+2))@L.T
        perm=rng.permuted(np.broadcast_to(np.arange(m),(size,B,m)),axis=2)
        w=rng.random(size)
        u=np.diff(a*a-s,2,axis=1)
        d=u[:,:-2]+2*u[:,1:-1]+u[:,2:]
        u=center(u)
        vv=estimate(u,d)
        out=[]
        for h in (0,2,2*math.sqrt(m/n),m**.25):
            r=h/math.sqrt(m)
            b=r*a+math.sqrt(1-r*r)*z
            v=center(np.diff(b**3-3*b*s,2,axis=1))
            prod=u[:,None,:]*v[np.arange(size)[:,None,None],perm]
            pf=prod.sum(axis=2)**2+(prod**2).sum(axis=2)
            linear=(u*v).sum(axis=1)**2
            constant=((u*v)**2).sum(axis=1)
            for factor in (1,vv):
                obs=(linear/factor+constant)[:,None]
                out.append(((pf>obs).sum(1)+w*(1+(pf==obs).sum(1)))<=5)
        blocks.append(np.array(out,dtype=int))
    y=np.concatenate(blocks,axis=1)
    print('H',H,'counts',*y.sum(1),'percent',*np.round(100*y.mean(1),3))
    for j in (0,2,4,6):
        diff=y[j+1]-y[j]
        print('corrected minus raw, pp +/- MC SE',round(100*diff.mean(),3),
              round(100*diff.std(ddof=1)/math.sqrt(R),3))
if __name__=='__main__':
    print('NumPy',np.__version__,n,m,B,R)
    adjacency()
    print('Adjacent rank pairs raw/corrected at r=0, 2/sqrt(m), 2/sqrt(n), m^(-1/4)')
    print('PCG64 [71431, round(100*H)], paths, permutations and tie variables shared')
    for H in [.5,.75,.95]:
        check(H)
