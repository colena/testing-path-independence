"""Compare two shrinking scales for signed counters with independent Cauchy noises."""
import math
import numpy as np
from diagnostics import stream
B,R,RATE,SCALE=99,5000,2.,.2

def population(a,shared):
    c=2*math.sin(a/2)**2
    log_b2=-2*(SCALE*a+RATE*c)
    f=math.exp(log_b2)*math.expm1(RATE*c*c) if shared else 0.
    return f,-math.expm1(log_b2)

def paired(x,y,orders,a,w):
    u,v=np.exp(1j*a*x),np.exp(1j*a*y)
    u-=u.mean(1,keepdims=True)
    v-=v.mean(1,keepdims=True)
    right=v[np.arange(len(v))[:,None,None],orders]
    pos=np.einsum('ij,ikj->ik',u,right)
    neg=np.einsum('ij,ikj->ik',u.conj(),right)
    s=abs(pos)**2+abs(neg)**2
    return ((s>s[:,[0]]).sum(1)+w*(s==s[:,[0]]).sum(1))<=5

def simulate(m,shared,trials=R):
    row=90+int(shared)
    data,rank=stream(row,m,0),stream(row,m,1)
    out=[]
    for first in range(0,trials,12):
        size=min(trials-first,12)
        p,q,r,s=data.poisson(RATE/(4 if shared else 2),size=(4,size,m))
        x,y=(p+q-r-s,p-q+r-s) if shared else (p-q,r-s)
        noise=SCALE*data.standard_cauchy(size=(2,size,m))
        x,y=x+noise[0],y+noise[1]
        orders=np.broadcast_to(np.arange(m),(size,B+1,m)).copy()
        orders[:,1:]=rank.permuted(orders[:,1:],axis=2)
        w=rank.random(size)
        out.append([paired(x,y,orders,m**(-power),w) for power in (.125,.25)])
    return np.concatenate(out,axis=1).astype(int)

def main():
    print('NumPy',np.__version__,'trials',R,'B',B,'alpha .05','rate',RATE,'Cauchy scale',SCALE)
    print('PCG64 [20261215, 90+shared, m, k], k=0 observations, k=1 ranks. Batch size 12.')
    print('Shared | m | exponent | F | sqrt(m) F/V | count | percent | SE in pp')
    for m in (128,512,2048):
        for shared in (False,True):
            y=simulate(m,shared)
            for exponent,c in zip((.125,.25),y):
                f,v=population(m**(-exponent),shared)
                p=c.mean()
                print(int(shared),m,exponent,f,math.sqrt(m)*f/v,c.sum(),
                      round(100*p,3),round(100*math.sqrt(p*(1-p)/R),3),flush=True)
            d=y[0]-y[1]
            print('gain from exponent 1/8 (pp, paired SE)',round(100*d.mean(),3),
                  round(100*d.std(ddof=1)/math.sqrt(R),3),
                  'discordant counts',(d>0).sum(),(d<0).sum(),flush=True)

if __name__=='__main__':
    main()
