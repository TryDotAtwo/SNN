"""Independent exact pair-mass enumeration vs selected rule axis and gain for small categorical backbones."""
from fractions import Fraction as F
from itertools import product
import numpy as np
from native_flow import cats,mix_data,flow,wire
def run():
 checks=0;r=47
 for seed in range(4):
    ids=[1,17,191,233];P=tuple(F(1+(seed+i*3)%7) for i in range(4));P=tuple(x/sum(P) for x in P)
    C=tuple(F((seed+2*i)%5) for i in range(4));C=tuple(x/sum(C) for x in C)
    p=np.zeros((4,256));c=np.zeros_like(p);p[:,ids]=np.array(P,dtype=float);c[:,ids]=np.array(C,dtype=float)
    X=p,c,np.array(ids,dtype=np.uint8),np.array([True]*4)
    m,_=mix_data(X,r)
    for mode in ('base','cache','pair'):
        for aa,bb in product(range(4),repeat=2):
            j=(ids[aa]*256+ids[bb]) if mode=='pair' else ids[aa]
            t=(37*aa+19*bb+11)%256
            out=[F(0)]*4
            for i,y in product(range(4),repeat=2):
                use=(i==aa) if mode=='base' else ((y==aa) if mode=='cache' else (i==aa and y==bb))
                gate=F(t if use else r,256)
                out[i]+=P[i]*C[y]*(1-gate);out[y]+=P[i]*C[y]*gate
            pp,cc,grad,axis=cats(X,mode);A=axis(j);pred=m.copy()
            if A[0] is None:pred+=(t-r)/256*A[1]
            else:pred[A[0]]+=(t-r)/256*A[1]
            assert sum(out)==1 and np.max(abs(pred-np.array(out,float)))<3e-16
            assert abs(np.log(pred/m).sum()-flow(X,r,mode,{j:t}))<1e-13
            G=grad(m)[j];q=m if A[0] is None else m[A[0]]
            assert abs(G-(A[1]/q).sum())<2e-14
            # Net sampler joint enumeration includes exact coincidences, unchanged i=j.
            checks+=1
 return dict(density_replay_gradient_laws=checks)
if __name__=='__main__':print(run())
