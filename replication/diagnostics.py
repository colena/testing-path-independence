"""Counter replay, calibrated limits and paired Gaussian simulations. Run python3 -B diagnostics.py.
Only NumPy and the standard library are required. No external inputs.
"""
import math
from counter_bounds import parity_test, enhanced_test
from statistics import NormalDist
from collections import defaultdict
import numpy as np

B, R, ALPHA = 99, 5000, .05
SEED = 20261215
def stream(*key):
    return np.random.Generator(np.random.PCG64([SEED, *key]))

def replay():
    """Shared clock, row 4 in experiments.py. Integer ranks, skip permutations on constants."""
    x, ranks = stream(4, 0), stream(4, 1)
    m = 128
    print("Shared counters, m=128. Trials, rejections at weights 1 and 2, gains, losses")
    parity=[]
    data = defaultdict(lambda: np.zeros(5, dtype=int))
    for _ in range(R):
        pp, pm, mp, mm = x.poisson(1/(4*m), size=(4, m))
        u, v = pp+pm-mp-mm, pp-pm+mp-mm
        count = int((pp+pm+mp+mm).sum())
        group = ('zero' if not count else 'one' if count == 1 else
                 'two same cell' if count == 2 and (pp+pm+mp+mm).max() == 2 else
                 'two opposite products' if count == 2 and u@v == 0 else
                 'two equal products' if count == 2 else 'three or more')
        raw_u,raw_v=u,v
        u = m*u-u.sum()
        v = m*v-v.sum()
        if u.any() and v.any():
            orders = np.array([np.arange(m)]+[ranks.permutation(m) for i in range(B)])
            assert 3*(m*int(np.max(abs(u)))*int(np.max(abs(v))))**2 < 2**63
            products = u*v[orders]
            first = products.sum(axis=1)**2
            second = (products**2).sum(axis=1)
        else:
            first = second = np.zeros(B+1, dtype=int)
        w = ranks.random()
        def reject(g):
            score = first+g*second
            return int(((score>score[0]).sum()+w*(score==score[0]).sum()) <= 5)
        a,b = reject(1),reject(2)
        parity.append([int(parity_test(raw_u,raw_v,w)),a,b,int(enhanced_test(raw_u,raw_v,w))])
        data[group] += [1, a, b, int(b>a), int(a>b)]
    for key in sorted(data):
        print(key,*data[key])
    n,a,b,g,l = sum(data.values())
    print('total',n,a,b,g,l,'gain pp',100*(g-l)/n,
          'paired SE',100*math.sqrt(((g+l)/n-((g-l)/n)**2)/(n-1)))
    assert n==R and a==3138 and tuple(data['zero'][:2])==(1847,86)
    new=np.asarray(parity)
    print('Parity test and both weights, counts',*new.sum(0)[:3])
    print('Enhanced, discordances with first parity rule',new[:,3].sum(),(new[:,3]!=new[:,0]).sum())
    for c in (1,2):
        diff=new[:,0]-new[:,c]
        print('parity minus c=',c,'pp, paired SE',100*diff.mean(),100*diff.std(ddof=1)/math.sqrt(R),
              'discordant counts',(diff>0).sum(),(diff<0).sum())
    def bin_prob(k,q):
        return math.comb(B,k)*q**k*(1-q)**(B-k)
    lost = sum(bin_prob(k,1/m)*max(0,1-5/(1+k)) for k in range(B+1))
    more = sum(bin_prob(k,4*(m-2)/(m*(m-1))) for k in range(5,B+1))
    print('single miss probability and expected count',lost,R*lost/math.e)
    print('opposite-product miss lower bound and expected count',more,R*(1-1/m)*more/(4*math.e))


    exact = opposite_miss(m)
    print('opposite including ties and expected count',exact,R*(1-1/m)*exact/(4*math.e))
    print('finite-grid bound, continuous bound',1-.95/math.e*np.i0(.5/m)**(2*m),1-.95/math.e)


def opposite_miss(m):
    """Exact miss probability at c=1, counting one- and two-position overlaps."""
    if m < 5:
        raise ValueError("Requires m >= 5")
    q = 4*(m-2)/(m*(m-1))
    t = 2/(m*(m-1))
    return math.fsum(math.comb(B,k)*math.comb(B-k,l)*
                     q**k*t**l*(1-q-t)**(B-k-l)*
                     min(1.,max(0.,1-(5-k)/(1+l)))
                     for k in range(B+1) for l in range(B-k+1))


def fbm(n, H):
    """Direct joint sampling on every level needed by both rules, regular grid."""
    m = int(n**.4)
    while (m+1)**5 <= n**2: m+=1
    while m**5>n**2: m-=1
    stride = math.ceil(m**.25)
    t = .5+np.arange((m-1)*stride+3)/n
    s = t**(2*H)
    K = .5*(s[:,None]+s[None,:]-np.abs(t[:,None]-t[None,:])**(2*H))
    L = np.linalg.cholesky(K)
    assert np.max(abs(L@L.T-K))<1e-13
    rng, ranks = stream(123,n,round(100*H),0),stream(123,n,round(100*H),1)
    critical = 1+NormalDist().inv_cdf(.975)**2
    out = []
    def evaluate(a,b,perm,w):
        a = a-a.mean(axis=1,keepdims=True)
        b = b-b.mean(axis=1,keepdims=True)
        prod = a[:,None,:]*b[np.arange(len(b))[:,None,None],perm]
        v = prod.sum(axis=2)**2+(prod**2).sum(axis=2)
        score = m*v[:,0]/((a*a).sum(axis=1)*(b*b).sum(axis=1))
        num = (v>v[:,[0]]).sum(axis=1)+w*(v==v[:,[0]]).sum(axis=1)
        return num<=5, score>critical
    for start in range(0,R,100):
        size = min(100,R-start)
        a,z = rng.normal(size=(2,size,len(t)))@L.T
        ords = np.broadcast_to(np.arange(m),(size,B+1,m)).copy()
        ords[:,1:]=ranks.permuted(ords[:,1:],axis=2)
        w = ranks.random(size)
        cols=[]
        for h in (0.,2.):
            r = h/math.sqrt(m)
            b = r*a+math.sqrt(1-r*r)*z
            x,y = np.diff(a*a-s,n=2,axis=1),np.diff(b**3-3*b*s,n=2,axis=1)
            for step in (stride,1):
                cols.extend(evaluate(x[:,::step][:,:m],y[:,::step][:,:m],ords,w))
        out.append(np.array(cols,dtype=int))
    d = np.concatenate(out,axis=1)
    print(n,m,stride,H,*d.sum(axis=1),flush=True)
    for shift in (0,4):
        diff=d[shift]-d[shift+2]
        print('   rank contrast spaced minus adjacent pp/SE',
              round(100*diff.mean(),3),round(100*diff.std(ddof=1)/math.sqrt(R),3))


def rank_tail(q):
    """Probability of at most four exceedances among B=99."""
    return sum(math.comb(B,k)*q**k*(1-q)**(B-k) for k in range(5))

def integrate(fun,points,n=96):
    x,w = np.polynomial.legendre.leggauss(n)
    return sum((b-a)/2*np.dot(w,fun((a+b)/2+(b-a)/2*x))
               for a,b in zip(points,points[1:]))

def gaussian_power(h):
    def fun(x):
        q = np.array([math.erfc(abs(t)/math.sqrt(2)) for t in x])
        return np.exp(-(x-h)**2/2)*rank_tail(q)/math.sqrt(2*math.pi)
    z = NormalDist().inv_cdf(.975)
    return integrate(fun,[-14,-4,-2,0,2,4,14]), NormalDist().cdf(-z-h)+NormalDist().cdf(h-z)

def spectral(setting,n):
    # Uniform six signed margins. Joint magnitude k has identical signs.
    a,step,k = {'shared_3':(np.pi/6,1.,3),'shared_1':(np.pi/2,1/3,1)}[setting]
    def phi(j):
        return math.exp(step*(sum(math.cos(a*j*h) for h in (1,2,3))/3-1))
    def F(j,l):
        c = math.cos((j+l)*k*a)-math.cos(j*k*a)-math.cos(l*k*a)+1
        return phi(j)*phi(l)*math.expm1(step*c/3)
    assert abs(F(1,1))<1e-14
    mu = phi(1)
    v0,p0 = (1-mu**2)**2,(phi(2)-mu**2)**2
    v,p = v0+2*mu**2*F(1,-1), p0+F(2,2)-4*mu*F(2,1)
    def eig(t,s):
        return np.array([(t+s)/2,(t-s)/2])
    observed,permuted = eig(v,p),eig(v0,p0)
    assert min(*observed,*permuted)>0
    # Conditional on the direction of a bivariate standard normal, the
    # squared norm after scaling is exponential with the mean below.
    angles = np.pi*(np.arange(n)+.5)/n
    def means(pair):
        return 2*(pair[0]*np.cos(angles)**2+pair[1]*np.sin(angles)**2)
    u,z = means(observed),means(permuted)
    def density(t):
        return (np.exp(-t[:,None]/u)/u).mean(axis=1)
    def f(t):
        q = np.exp(-t[:,None]/z).mean(axis=1)
        return density(t)*rank_tail(q)
    M = 2*max(*observed,*permuted)
    breaks = M*np.array([0,.5,1,2,3,4,6,10,20,42])
    return observed,permuted,integrate(f,breaks,n)

def limits():
    for h in (0.,1.,2.,3.):
        print('Gaussian shifts h / ranks / cutoff', h, *gaussian_power(h))
    for setting in ('shared_3','shared_1'):
        observed,perm,p = spectral(setting,128)
        assert abs(spectral(setting,64)[2]-p)<1.e-10
        print(setting,'observed eigenvalues',observed,'perm',perm,'rank power',p)
    print('Adjacent Brownian cutoff size', math.erfc(NormalDist().inv_cdf(.975)/math.sqrt(3)))

if __name__=='__main__':
    print('NumPy', np.__version__,'B', B, 'trials per setting', R)
    replay()
    limits()
    print('n m stride H | h=0 then h=2, each: spaced rank, cutoff, adjacent rank, cutoff')
    for n in (4096,65536):
        for H in (.5,.75,.95):
            fbm(n,H)
