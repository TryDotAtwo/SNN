"""All-use weighted grammar proposals; authoritative exact raw paid replay.
No raw data access on import. Normalizer correction includes the proper reserve.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from time import perf_counter
from math import log
import numpy as np
from binary_composition_learning import Model,normalize
from weighted_composition_chart_v1 import Weighted,WeightedRules,canonical_weight
from grouped_composition_learner import propose_rows
from raw_graph_role_fit import rscore
from raw_record_schema import field
from big_factor_log_intervals import bounded

def posterior(W,D,raw_atoms,N,end):
    M=W.model;C=len(M.symbols);R=np.array([[list(map(float,M.law(a,b)))for b in range(C)]for a in range(C)])
    V=np.ones((C,C))
    for (a,b),e in W.exponents.items():V[a,b]=2.**e
    T=R*V[:,:,None];Ft=T.reshape(C*C,C);B=np.array(M.base,dtype=float);I={};seed={};ops=0
    for w in sorted({w for d in D for w,n in d}):
        if perf_counter()>=end:return None,None
        n=len(w);X={}
        for j,a in enumerate(w):X[j,j+1]=np.eye(C)[a]if 0<=a<C else B.copy()
        for k in range(2,n+1):
            for i in range(n-k+1):
                z=np.zeros(C);j=i+k
                for m in range(i+1,j):
                    z+=np.outer(X[i,m],X[m,j]).ravel()@Ft;ops+=1
                X[i,j]=z
        I[w]=X;seed[w]=np.zeros(C)
    rho=np.array([2.**(-9*len(y)-1)for y in raw_atoms])
    for d,c in D.items():
        A=sum(n*I[w][0,len(w)] for w,n in d);S=A.sum();v=np.asarray(c)
        if S<=0 or not np.all(np.isfinite(A)):return None,None
        Y=N*A+rho*S
        # d log(raw target probability)/d A_i, exactly evaluated formula
        # in floats ONLY to propose. Exact integer replay below decides.
        Z=N*v/Y+np.sum(v*rho/Y)-v.sum()/S
        for w,n in d:seed[w]+=n*Z
    G=np.zeros_like(T)
    for w,X in I.items():
        if perf_counter()>=end:return None,None
        n=len(w);O=defaultdict(lambda:np.zeros(C));O[0,n]=seed[w]
        for k in range(n,1,-1):
            for i in range(n-k+1):
                j=i+k;z=O[i,j];P=np.tensordot(T,z,axes=(2,0))
                if not np.any(z):continue
                for m in range(i+1,j):
                    a,b=X[i,m],X[m,j]
                    G+=np.outer(a,b)[:,:,None]*z[None,None,:];O[i,m]+=P@b;O[m,j]+=P.T@a
    E=G*T
    # Each derivation has fixed operation count. Simultaneous common log
    # weight change cancels exactly; finite numerical residual diagnostic.
    return E,dict(splits=ops,gauge_error=float(E.sum()))

def fit(W,D,raw_atoms,N,seconds):
    t=perf_counter();end=t+seconds
    P=WeightedRules(W).laws(D,end)
    if P is None:return W,None,dict(status="unresolved initial weighted law",seconds=perf_counter()-t)
    L=rscore(D,P,W.model,raw_atoms,N)
    init=bounded(L.items(),F(1,4))[:2];moves=[];checks=0;status='budget';C=len(W.model.symbols)
    while perf_counter()<end:
        E,stats=posterior(W,D,raw_atoms,N,end)
        if E is None:break
        grad=E.sum(axis=2)
        # No hand-picked pair mask; all signed nonzero gradient candidates.
        # Offer zero restoration too as a lower code-cost action.
        candidates=[]
        for a in range(C):
            for b in range(C):
                p=a,b;cur=W.exponents.get(p,0);g=grad[p]
                for v in {cur+1,cur-1,0}-{cur}:
                    X=dict(W.exponents)
                    if v:X[p]=v
                    else:X.pop(p,None)
                    Z=Weighted(W.model,X);fee=len(field(Z.wire()))-len(field(W.wire()))
                    rank=g*(v-cur)-8*fee*log(2)
                    candidates.append((rank,p,v))
        # Candidate family is finite each step; not a general prune based on
        # the gradient. Try whole ranked positive set and singleton moves.
        candidates.sort(key=lambda x:(-x[0],x[1],x[2]))
        best={}
        for s,p,v in candidates:
            if s>0 and p not in best:best[p]=(s,p,v)
        # Positive part of signed expected counts only ranks row proposals; 
        # no mathematical EM-monotonicity claimed after normalization.
        rows,complete=propose_rows(W.model,np.maximum(E,0),8,end)
        if perf_counter()>=end:break
        menus=[]
        if best and rows:menus.append((list(best.values()),rows))
        if len(best)>1:menus.append((list(best.values()),[]))
        if rows:menus.append(([],rows))
        menus += [([z],[])for z in candidates]
        menus += [([],[z])for z in rows];win=False
        for move,rowmove in menus:
            if perf_counter()>=end:break
            X=dict(W.exponents)
            for _,p,v in move:
                if v:X[p]=v
                else:X.pop(p,None)
            r=dict(W.model.rows)
            for _,p,v in rowmove:
                if v is None:r.pop(p,None)
                else:r[p]=v
            Z=canonical_weight(Weighted(Model(W.model.symbols,W.model.base,r),X));Q=WeightedRules(Z).laws(D,end)
            if Q is None:break
            R=rscore(D,Q,Z.model,raw_atoms,N)
            g=L.copy();g.subtract(R);g[2]-=8*(len(field(Z.wire()))-len(field(W.wire())))
            l,u,_=bounded(g.items(),F(1,4));checks+=1
            if l>0:
                moves.append(dict(count=len(move),row_count=len(rowmove),wire_bytes=len(Z.wire()),paid_gain=[str(l),str(u)],gauge_error=stats['gauge_error']))
                W,P,L=Z,Q,R;win=True;break
        if not win:
            status='complete offered weight menu'if perf_counter()<end else 'budget';break
    return W,P,dict(status=status,initial_raw_NLL=list(map(str,init)),final_raw_NLL=list(map(str,bounded(L.items(),F(1,4))[:2])),changes=moves,exact_replays=checks,seconds=perf_counter()-t,exponents=len(W.exponents))

def control():
    M=Model((b'0',b'1'),normalize((1,1)),{})
    # A strictly proper NAND-like operation: length-two laws determine every
    # row, so distinct weighted length-three law cannot be represented by
    # ANY unweighted model preserving those exact length-two laws.
    M.rows={(a,b):(1,3,(7,1)if a*b else(1,7))for a in range(2)for b in range(2)}
    A=Weighted(M,{});B=Weighted(M,{(0,0):2})
    D={(((a,b),1),):(1,1)for a in range(2)for b in range(2)};d3=(((0,0,1),1),);D[d3]=(50,120)
    X=WeightedRules(A).laws(D);Y=WeightedRules(B).laws(D)
    assert all(X[d]==Y[d]for d in D if d!=d3) and X[d3]!=Y[d3]
    e,st=posterior(B,D,[b'0',b'1'],sum(sum(c)for c in D.values()),float('inf'))
    assert abs(e.sum())<1e-10
    print(dict(status='PASS',unweighted_length3=list(map(str,X[d3])),weighted_length3=list(map(str,Y[d3])),gauge_error=st['gauge_error']))
if __name__=='__main__':control()
