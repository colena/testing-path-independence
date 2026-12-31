"""Single moving location under extra moments. Run python3 -B one_point.py."""
import math
import numpy as np

TRIALS, B, BASE, RATE, SIGMA = 5000, 99, 20261215, 1., .2


def frequencies(m):
    """Positive arguments of the asymmetric location, using natural logarithms."""
    if m < 2:
        raise ValueError("need at least two observations")
    a = m**(-1/8)
    return a, a / math.log(1/a)


def population(u,v,shared=True):
    """Exact discrepancy for the signed counters with independent Gaussian noise."""
    if not shared:
        return 0.
    s, t = 2*math.sin(u/2)**2, 2*math.sin(v/2)**2
    return math.exp(-RATE*(s+t) - SIGMA**2*(u*u+v*v)/2)*math.expm1(RATE*s*t)


def scores(x,y,orders):
    """Scores multiplied by m^2. Pairing 0 must be the identity."""
    a,b=frequencies(x.shape[1])

    def centre(z):
        return z-z.mean(axis=1,keepdims=True)

    u=centre(np.expm1(1j*a*x))
    rows=np.arange(len(y))[:,None,None]
    v=centre(np.expm1(1j*b*y))[rows,orders]
    one=abs(np.einsum('ij,ikj->ik',u,v))**2
    del v
    v=centre(np.expm1(1j*a*y))[rows,orders]
    pair=abs(np.einsum('ij,ikj->ik',u,v))**2+abs(np.einsum('ij,ikj->ik',u.conj(),v))**2
    return one,pair


def simulate(m,shared,trials=TRIALS):
    def stream(key):
        return np.random.Generator(np.random.PCG64([BASE,106+int(shared),m,key]))
    data, rank=stream(0),stream(1)
    out=[]
    for start in range(0,trials,12):
        n=min(12,trials-start)
        p,q,r,s=data.poisson(RATE/(4 if shared else 2),size=(4,n,m))
        x,y=(p+q-r-s,p-q+r-s) if shared else (p-q,r-s)
        z=SIGMA*data.standard_normal((2,n,m))
        orders=np.broadcast_to(np.arange(m),(n,B+1,m)).copy()
        orders[:,1:]=rank.permuted(orders[:,1:],axis=2)
        w=rank.random(n)
        def reject(t):
            return (t>t[:,[0]]).sum(1)+w*(t==t[:,[0]]).sum(1)<=5
        out.append([reject(t) for t in scores(x+z[0],y+z[1],orders)])
    return np.concatenate(out,axis=1).astype(int)


def fixed_scale_power(a):
    """Cauchy component, beta=1. Hold a fixed before taking the sample size limit."""
    V=-math.expm1(-4*a)
    ratio=1+2*math.exp(-6*a)*(-math.expm1(-2*a))/(V*V)
    return math.prod(j/(j+1/ratio) for j in range(5,100))


def main():
    print("NumPy",np.__version__,"trials",TRIALS,"B",B,"alpha .05","rate",RATE,
          "Gaussian SD",SIGMA)
    print("PCG64 [20261215, 106+shared, m, key], 0 observations, 1 permutations and W. Batch size 12.")
    for m in (512,2**24):
        print('Table 5 fixed-scale power, beta=1, a=',m,'^(-1/8)',fixed_scale_power(m**(-1/8)))
    print('Shared m a b F(a,b) F(a,a) | counts | percentages | SE in pp | pair minus one, paired SE in pp | gains losses')
    for m in (128,512,2048,4096):
        for shared in (False,True):
            a,b=frequencies(m)
            tests=simulate(m,shared)
            p=tests.mean(1)
            d=tests[1]-tests[0]
            print(int(shared),m,a,b,population(a,b,shared),population(a,a,shared),
                  '|',*tests.sum(1),'|',*np.round(100*p,2),
                  '|',*np.round(100*np.sqrt(p*(1-p)/TRIALS),3),
                  '|',round(100*d.mean(),3),round(100*d.std(ddof=1)/math.sqrt(TRIALS),3),
                  '|',(d>0).sum(),(d<0).sum(),flush=True)


if __name__=='__main__':
    main()
