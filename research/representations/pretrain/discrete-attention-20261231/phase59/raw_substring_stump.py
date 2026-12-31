"""RSS1 exact greedy binary decision tree over arbitrary byte substring presence.
Suffix automaton compresses all masks to shortest wire representative. All leaf
label rows positive, physically encoded. Unknown label explicit OOV.
"""
from raw_substring_presence import masks
from raw_lexical_odds import put,get,read_frames
from big_factor_log_intervals import bounded
from fractions import Fraction as F
from math import log2
from collections import Counter
import sys,time,json,resource
from pathlib import Path

def row(mask,Y):return tuple((mask&m).bit_count()+1 for m in Y)
def body(T):
    if T[0]=='leaf':return b'\x00'+b''.join(put(x)for x in T[1])
    _,ch,f,L,R=T
    return b'\x01'+bytes([ch])+put(len(f))+f+body(L)+body(R)
def wire(S,T):return b'RSS1'+put(len(S))+b''.join(put(len(s))+s for s in S)+body(T)
def read(z):
    assert z[:4]==b'RSS1';n,p=get(z,4);S=[]
    for _ in range(n):l,p=get(z,p);S.append(z[p:p+l]);p+=l
    def r(p):
        a=z[p];p+=1
        if a==0:
            q=[]
            for _ in S:v,p=get(z,p);assert v>0;q.append(v)
            return ('leaf',tuple(q)),p
        assert a==1;ch=z[p];p+=1;k,p=get(z,p);f=z[p:p+k];p+=k
        assert ch<2 and f;L,p=r(p);R,p=r(p);return ('node',ch,f,L,R),p
    T,p=r(p);assert p==len(z)and wire(S,T)==z and S==sorted(set(S));return S,T
def factors(mask,Y,Q):
    C=Counter();C[sum(Q)]+=mask.bit_count()
    for m,q in zip(Y,Q):C[q]-=(mask&m).bit_count()
    return C
def replace(T,path,X):
    if not path:return X
    _,ch,f,L,R=T
    if path[0]:return ('node',ch,f,L,replace(R,path[1:],X))
    return ('node',ch,f,replace(L,path[1:],X),R)
def leaves(T,mask,Fmap,path=()):
    if T[0]=='leaf':yield path,mask,T[1];return
    _,ch,f,L,R=T;a=mask&Fmap[ch,f]
    yield from leaves(L,mask^a,Fmap,path+(0,));yield from leaves(R,a,Fmap,path+(1,))
def fit(I,A,seconds):
    t=time.perf_counter();end=t+seconds;S=sorted(set(A));Y=[sum(1<<i for i,a in enumerate(A)if a==s)for s in S];allm=(1<<len(A))-1
    Fmap={};stats=[]
    for ch,k in enumerate(('source','query')):
        D,n=masks([x[k]for x in I]);Fmap.update({(ch,f):m for m,f in D.items()});stats.append(dict(states=n,masks=len(D),seconds=time.perf_counter()-t))
    T=('leaf',row(allm,Y));base=wire(S,T);history=[];checks=0;unresolved=0;rounds=0;complete=False
    while time.perf_counter()<end:
        rounds+=1;opts=[]
        for path,M,Q in leaves(T,allm,Fmap):
            old=body(('leaf',Q));L0=sum(c*(log2(sum(Q))-log2(q))for c,q in zip(( (M&m).bit_count()for m in Y),Q))
            # identical restricted support, choose shortest actual feature wire.
            candidates={}
            for (ch,f),FM in Fmap.items():
                if time.perf_counter()>=end:break
                a=M&FM
                if not a or a==M:continue
                key=(len(put(len(f)))+len(f),ch,f)
                if a not in candidates or key<candidates[a][0]:candidates[a]=(key,ch,f)
            for a,(_,ch,f) in candidates.items():
                if time.perf_counter()>=end:break
                b=M^a;X=row(b,Y);Z=row(a,Y)
                C=('node',ch,f,('leaf',X),('leaf',Z));fee=8*(len(body(C))-len(old))
                l=sum((m&b).bit_count()*(log2(sum(X))-log2(q))+(m&a).bit_count()*(log2(sum(Z))-log2(r))for m,q,r in zip(Y,X,Z))
                opts.append((L0-l-fee,path,M,a,Q,X,Z,C,fee))
        opts.sort(key=lambda x:-x[0]);accepted=False
        for est,path,M,a,Q,X,Z,C,fee in opts:
            if time.perf_counter()>=end:break
            R=factors(M,Y,Q);R.subtract(factors(M^a,Y,X));R.subtract(factors(a,Y,Z));R[2]-=fee
            lo,hi,_=bounded(R.items(),F(1,4));checks+=1
            if lo<=0<hi:
                lo,hi,_=bounded(R.items(),F(1,256))
                if lo<=0<hi:unresolved+=1
            if lo>0:
                U=replace(T,path,C);assert 8*(len(wire(S,U))-len(wire(S,T)))==fee;T=U
                history.append(dict(paid_gain=[float(lo),float(hi)],bytes=len(wire(S,T)),elapsed=time.perf_counter()-t));accepted=True;break
        if not accepted:
            complete=time.perf_counter()<end and unresolved==0;break
    Z=wire(S,T);assert read(Z)==(S,T)
    R=factors(allm,Y,row(allm,Y));B=bounded(R.items(),F(1,4))[:2];R=Counter()
    for path,M,Q in leaves(T,allm,Fmap):R.update(factors(M,Y,Q))
    E=bounded(R.items(),F(1,4))[:2]
    return Z,dict(rows=len(A),classes=len(S),support=stats,features=len(Fmap),rounds=rounds,exact_checks=checks,unresolved=unresolved,local_no_improvement=complete,accepted=len(history),bytes=len(Z),baseline_bytes=len(base),baseline_NLL=list(map(float,B)),final_NLL=list(map(float,E)),paid_gain=[float(B[0]-E[1]-8*(len(Z)-len(base))),float(B[1]-E[0]-8*(len(Z)-len(base)))],seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,history=history)
def evaluate(z,I,A):
    S,T=read(z);R=Counter();correct=0;unknown=0
    for x,a in zip(I,A):
        if a not in S:unknown+=1;continue
        j=S.index(a);L=T
        while L[0]=='node':
            _,ch,f,l,r=L;L=r if f in x[('source','query')[ch]]else l
        Q=L[1];R[sum(Q)]+=1;R[Q[j]]-=1;correct+=int(j==max(range(len(S)),key=lambda j:Q[j]))
    lo,hi,_=bounded(R.items(),F(1,4))
    return dict(rows=len(I),correct=correct,OOV=unknown,raw_NLL=[float(lo),float(hi)]if not unknown else None,bytes=len(z),paid_NLL=[float(lo+8*len(z)),float(hi+8*len(z))]if not unknown else None)
if __name__=='__main__':
    i,a,o,sec=sys.argv[1:];I,A=read_frames(i,a);z,R=fit(I,A,float(sec));Path(o+'.bin').write_bytes(z);Path(o+'.json').write_text(json.dumps(R,indent=2));print(json.dumps({k:v for k,v in R.items() if k!='history'}))
