"""Exact bounded serial address control for a positive unifilar byte model."""
from functools import reduce
from math import gcd
from time import perf_counter
import numpy as np
def prep(F,E,H):
    m=len(E);E=np.asarray(E,dtype=np.int64);F=np.asarray(F,dtype=np.int64);a=E.shape[1]
    # Two raw symbols with identical complete transitions and proportional complete
    # likelihood columns are exactly interchangeable for this normalized retrieval task.
    actions={}
    for x in range(a):
        col=E[:,x];actions.setdefault((tuple(F[x]),tuple(col//np.gcd.reduce(col))),x)
    letters=list(actions.values());K=np.iinfo(np.int64).max//int(E.max());Q=1<<(int(K).bit_length()-1)
    b=[np.full((m,m),Q,dtype=np.int64)]
    for h in range(H):
        v=b[0].copy()
        for x in letters:
            z=F[x];w=E[:,x]
            v=np.minimum(v,(b[-1][z[:,None],z[None,:]]*w[None,:])//w[:,None])
        b.append(v)
    return Q,letters,[v.tolist() for v in b]
def serial(F,E0,programs,deadline_seconds=None):
    T=perf_counter();E=(1+256*np.asarray(E0,dtype=np.int64));F=np.asarray(F,dtype=np.int64)
    assert E.ndim==2 and E.shape[1]==256 and (E>0).all() and (E.sum(axis=1)==65536).all() and F.shape==(256,len(E))
    caps=[sum(map(len,p)) for p in programs];m=len(E);Q,letters,B=prep(F,E,max(caps));e=E.tolist();f=F.tolist()
    result=[]
    for i,H in enumerate(caps):
        seen=set();nodes=0;probes=0;cut=0;unknown=False
        # k = current target native state, d = target weight, w = aggregate rival buckets
        def dfs(k,d,w,h):
            nonlocal nodes,probes,cut,unknown
            key=(k,d,tuple(sorted(w.items())),h)
            if key in seen:return None
            nodes+=1
            if 3*sum(w.values())<=d:return b''
            if not h:return None
            if deadline_seconds is not None and perf_counter()-T>deadline_seconds:unknown=True;return None
            if 3*sum(n*B[h][k][r] for r,n in w.items())>d*Q:cut+=1;return None
            seen.add(key);cand=[]
            for x in letters:
                probes+=1;kn=f[x][k];dn=d*e[k][x];u={}
                for r,n in w.items():
                    z=f[x][r];u[z]=u.get(z,0)+n*e[r][x]
                score=sum(n*B[h-1][kn][r] for r,n in u.items())
                if 3*score>dn*Q:cut+=1;continue
                g=reduce(gcd,u.values(),dn);u={r:n//g for r,n in u.items()}
                cand.append((score/dn,x,kn,dn//g,u))
            for _,x,kn,dn,u in sorted(cand,key=lambda y:(y[0],y[1])):
                ans=dfs(kn,dn,u,h-1)
                if ans is not None:return bytes([x])+ans
                if unknown:return None
            return None
        ans=dfs(i,1,{j:1 for j in range(m) if j!=i},H)
        if ans is not None:
            states=list(range(m));v=[1]*m
            for x in ans:
                v=[n*e[r][x] for n,r in zip(v,states)];states=[f[x][r] for r in states]
            assert 4*v[i]>=3*sum(v) and len(ans)<=H
        result.append(dict(i=i,cap=H,status=('YES' if ans is not None else 'UNKNOWN' if unknown else 'NO'),
                           witness=None if ans is None else ans.hex(),states=nodes,steps=probes,pruned=cut))
    return dict(seconds=perf_counter()-T,rational_scale=Q,action_count=len(letters),rows=result)
