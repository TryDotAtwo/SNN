"""FIT-only candidate hierarchy for exact relative-position count memory."""
import sys,time,math,struct,json,hashlib
from pathlib import Path
import numpy as np
from bayesian_state_fit import load,counts
from program_mixture_fit import parse
from wtq_grouped_attention import fitmix
LOG2=math.log(2)
def groups(a):
    I=np.argsort(a,kind='stable');z=a[I];ends=np.flatnonzero(z[1:]!=z[:-1])+1;return np.split(I,ends)
def wc(G,W,T):
    x=np.zeros(T,np.int64)
    for I in G:x[I]=np.arange(len(I))-np.searchsorted(I,I-W,'left')
    return x
if __name__=='__main__':
 st=time.perf_counter();path,base,out=sys.argv[1:4];K,T,x=load(path);q=x['q'].astype(np.int64);y=x['y'].astype(np.int64);B=x['b'].astype(float)/2.**64;n,c=counts(K,T,x);P,k=parse(Path(base).read_bytes());assert all(g==0 for a,g,b in P)
 L=[]
 for a,g,b in P:
    A=2.**a;L.append(np.bincount(q,weights=np.log(A*B+c)-np.log(A+n),minlength=K))
 L0=np.array(L).T;m=L0.max(axis=1);V=np.exp(L0-m[:,None]);old=float(np.sum(np.log(V@(np.array(k)/256))+m))/LOG2
 Q=groups(q);Y=groups(q*256+y);best=None;rows=[];oldwire=Path(base).stat().st_size
 for W in (1<<i for i in range(T.bit_length()) if (1<<i)<T):
    z=wc(Q,W,T);v=wc(Y,W,T)
    for a,g,b in P:
        A=2.**a;l=np.bincount(q,weights=np.log(A*B+v)-np.log(A+z),minlength=K);E=np.column_stack((L0,l));m=E.max(axis=1);V=np.exp(E-m[:,None]);S=V@(np.array(k+[0])/256)
        valbest=None
        for i,w in enumerate(k):
            d=(V[:,-1]-V[:,i])/256
            def val(t):
                zz=S+t*d
                if np.any(zz<=0):return -math.inf
                return float(np.sum(np.log(zz)+m))/LOG2
            lo,hi=0,w
            while lo<hi:
                mid=(lo+hi)//2
                if val(mid+1)>val(mid):lo=mid+1
                else:hi=mid
            for t in (lo,w):
                if not t:continue
                kk=k+[0];kk[i]-=t;kk[-1]+=t;charge=9-(5 if kk[i]==0 else 0)
                loss=val(t)-old;gain=loss-8*charge
                if valbest is None or gain>valbest[0]:valbest=(gain,loss,a,W,kk)
        if valbest:
            rows.append((W,a,valbest[0]))
            if best is None or valbest[0]>best[0]:best=valbest;print('CANDIDATE',best,flush=True)
 R=dict(old_bits=-old,old_wire=oldwire,best=best,rows=rows,seconds=time.perf_counter()-st,scope='FP finite temporal-window proposals only, no new reserve; exact certificate if meaningful')
 Path(out+'.json').write_text(json.dumps(R,indent=2));print('DONE',R['best'],R['seconds'])
