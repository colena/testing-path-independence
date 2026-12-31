"""Brownian level correlations on two nested grids. Run python3 -B two_resolutions.py."""
from math import erf, sqrt
from statistics import NormalDist
import numpy as np
N=NormalDist()
z=N.inv_cdf(.975)
c=N.inv_cdf(.525)

def central_probability(variance):
    """Probability that a centred Gaussian has absolute value below c."""
    return erf(c/sqrt(2*variance))

def small_change(centred, sd):
    """Use the same left-endpoint, null-scaled statistic as the large-change rule."""
    return (sd>0)&(abs(centred)<c*sd)

def power(h): return N.cdf(h-z)+N.cdf(-h-z)
def paired(a,b):
    dif=b.astype(float)-a
    return (f'{a.sum()} {b.sum()} | {100*a.mean():.3f} {100*b.mean():.3f} | '
            f'{100*dif.mean():.3f} (paired SE {100*dif.std(ddof=1)/sqrt(len(a)):.3f}) pp')
def av(x): return x.mean(axis=1)

def levels(x,y,step,right):
    # arXiv:2510.23563v1, (1.1) left, (1.2)-(1.3) mixed. D always on left.
    a,b=x[:,:-1:step],y[:,:-1:step]
    X,Y=x[:,-1],y[:,-1]
    u,v=av(a),av(b)
    d,e=av(a*a)-u*u,av(b*b)-v*v
    if right:
        a,b=x[:,step::step],y[:,step::step]
    A=av(a*b)-av(a)*av(b)
    rho=A/np.sqrt(d*e)
    mu=(X*v+Y*u-X*Y)/(4*np.sqrt(d*e))-rho*((2*X*u-X*X)/d+(2*Y*v-Y*Y)/e)/8
    sd=np.sqrt(np.maximum(d*e-A*A,0)*(d+e))/(4*d*e)
    return rho,mu,sd

def check_grids(n,trials=20000,seed=728011):
    gen=np.random.default_rng(seed+n)
    cuts=[]; bad=np.zeros(2,dtype=int); shifted=[]
    for i in range(0,trials,100):
        k=min(100,trials-i)
        paths=gen.standard_normal((2,k,2*n+1))
        paths[:,:,0]=0
        x,y=paths.cumsum(axis=2)/sqrt(2*n)
        decisions=[]
        for j in (0,1):
            coarse,mu,sd=levels(x,y,2,j)
            fine=levels(x,y,1,j)[0]
            bad[j]+=(sd<=0).sum()
            decisions.append((sd>0)&(abs(n*(coarse-fine)-mu)>z*sd))
            if j==0:
                a,b=x[:,:-1:2],y[:,:-1:2]
                X,Y=x[:,-1],y[:,-1]
                shift=(X*Y-X*av(b)-Y*av(a))/(2*np.sqrt(a.var(1)*b.var(1))*sd)
                shifted.extend([power(s) for s in shift])
        cuts.append(np.array(decisions))
    print('n',n,paired(*np.concatenate(cuts,axis=1)),'undefined',*bad,
          f'plug-in shifted Gaussian {100*np.mean(shifted):.3f}%')

def fixed_r(n=1024,trials=20000,seed=728013):
    gen=np.random.default_rng(seed)
    results={r:[[],[],[],[],[]] for r in (0,.25,.5,.75,.9)}
    for i in range(0,trials,100):
        k=min(100,trials-i)
        paths=gen.standard_normal((2,k,2*n+1))
        paths[:,:,0]=0
        x,w=paths.cumsum(axis=2)/sqrt(2*n)
        for r,(cuts,powr,control,small,central) in results.items():
            y=r*x+sqrt(1-r*r)*w
            rho,mu,sd=levels(x,y,2,False)
            fine=levels(x,y,1,False)[0]
            centred=n*(rho-fine)-mu
            cuts.extend(abs(centred)>z*sd)
            small.extend(small_change(centred,sd))
            a,b=x[:,:-1:2],y[:,:-1:2]
            v=1-2*r*(av(a*b)-av(a)*av(b))/(a.var(1)+b.var(1))
            assert (sd>0).all() and (v>0).all()
            control.extend(abs(centred)>z*sd*np.sqrt(v))
            powr.extend([2*N.cdf(-z/sqrt(t)) for t in v])
            central.extend([central_probability(t) for t in v])
    for r,(cuts,powr,control,small,central) in results.items():
        print(f'r={r:.2f} count={sum(cuts)} actual {100*np.mean(cuts):.3f}% plug-in {100*np.mean(powr):.3f}% true scale control {100*np.mean(control):.3f}%')
    print(f'Same paths and null scale, |Z| < {c:.10f}, 5% central rule')
    for r,(cuts,_,_,small,central) in results.items():
        print(f'r={r:.2f} count={sum(small)} actual {100*np.mean(small):.3f}% plug-in {100*np.mean(central):.3f}%')
    print('Large then small absolute changes | paired comparison')
    for r,(cuts,_,_,small,_) in results.items():
        print(f'r={r:.2f}',paired(np.asarray(cuts),np.asarray(small)))

if __name__=='__main__':
    print('NumPy',np.__version__, 'trials 20000, 5% two-sided')
    print('Counts | percentages | second minus first')
    print('Independent Brownian paths, left then mixed endpoints')
    for n in (128,1024,4096):
        check_grids(n)
    print('Fixed correlation, consistent left endpoints, n=1024, null scale')
    fixed_r()
