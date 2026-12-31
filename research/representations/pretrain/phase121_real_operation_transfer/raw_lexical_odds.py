"""RAL1: generic byte lexical classifier, source/query channels separated.
Categorical law p(y|x) proportional to integer prior_y*2**sum a_fg(x).
Feature occurrences or presence of adjacent bytes; no linguistic parsing.
Candidate priority approximates likelihood; each accepted action uses directed
integer log bounds of actual complete canonical wire. Heldout separate.
"""
import json, sys, time, resource, hashlib, base64
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import log2
import numpy as np
from big_factor_log_intervals import bounded
def put(n):
    assert n>=0;out=bytearray()
    while n>=128:out.append((n&127)|128);n>>=7
    out.append(n);return bytes(out)
def get(data,i):
    j=i;n=s=0
    while True:
        if i>=len(data):raise ValueError('truncated')
        b=data[i];i+=1;n|=(b&127)<<s
        if b<128:
            assert data[j:i]==put(n);return n,i
        s+=7


def val(a):return 2*a if a>=0 else -2*a-1
def inv(a):return a//2 if a%2==0 else -(a//2)-1
def features(row):
    z={}
    for ch,k in enumerate(('source','query')):
        w=row[k]; c=Counter(bytes([a]) for a in w);c.update(w[i:i+2] for i in range(len(w)-1))
        for f,n in c.items():
            z[ch,0,f]=1;z[ch,1,f]=n
    return z
def pack(labels,prior,weights):
    z=b'RAL1'+put(len(labels))
    for l,n in zip(labels,prior):z+=put(len(l))+l+put(n)
    z+=put(len(weights))
    for (ch,mode,f,y),a in sorted(weights.items()):
        assert a and ch in (0,1) and mode in (0,1) and len(f) in (1,2)
        z+=bytes([ch*4+mode*2+len(f)-1])+f+put(y)+put(val(a))
    return z
def unpack(z):
    assert z[:4]==b'RAL1';C,p=get(z,4);S=[];N=[]
    for _ in range(C):
        n,p=get(z,p);S.append(z[p:p+n]);p+=n;n,p=get(z,p);N.append(n)
    T,p=get(z,p);W={}
    for _ in range(T):
        m=z[p];p+=1;ch=m//4;mode=(m//2)%2;n=m%2+1;f=z[p:p+n];p+=n;y,p=get(z,p);a,p=get(z,p);W[ch,mode,f,y]=inv(a)
    assert p==len(z) and pack(S,N,W)==z and all(N)
    return S,N,W
def laws(prior,E):
    # Exact integer unnormalized outcomes, common exponent removed.
    return [n << (int(k)-min(map(int,E))) for n,k in zip(prior,E)]
def gain(prior,old,new,y):
    R=Counter()
    for e,f,j in zip(old,new,y):
        a=laws(prior,e);b=laws(prior,f)
        R[b[j]]+=1;R[sum(a)]+=1;R[a[j]]-=1;R[sum(b)]-=1
    return R
def read_frames(i,a):
    I=[json.loads(s) for s in open(i)];A={x['id']:base64.b64decode(x['answer'],validate=True) for x in map(json.loads,open(a))}
    for r in I:
        for k in ('source','query'):r[k]=base64.b64decode(r[k],validate=True)
    assert len(I)==len(A)==len({x['id'] for x in I}) and {x['id']for x in I}==set(A)
    return I,[A[x['id']]for x in I]
def loss(prior,E,y):
    R=Counter()
    for e,j in zip(E,y):
        a=laws(prior,e);R[sum(a)]+=1;R[a[j]]-=1
    return bounded(R.items(),F(1,4))[:2]
def fit(I,A,seconds):
    t=time.perf_counter();end=t+seconds;S=sorted(set(A));y=np.array([S.index(a)for a in A]);C=len(S);N=len(y)
    # add-one proper count prior, encoded, not free label access at TEST.
    prior=[int(sum(y==j))+1 for j in range(C)]
    W={};E=np.zeros((N,C),dtype=np.int64);base=pack(S,prior,W);wire=base
    Fmap=defaultdict(list)
    for i,r in enumerate(I):
        for f,n in features(r).items():Fmap[f].append((i,n))
    # exact unary candidate gain upper: at most current loss on affected support
    # compared to actual shortest wire including dictionary. No frequency cutoff.
    Flist=[(f,np.array([i for i,n in v]),np.array([n for i,n in v]))for f,v in Fmap.items()]
    history=[];checked=0;rounds=0;unresolved=0
    while time.perf_counter()<end:
        rounds+=1;L=E.astype(float)+np.log2(prior);L-=L.max(axis=1,keepdims=True);P=np.exp2(L);P/=P.sum(axis=1,keepdims=True)
        candidates=[]
        for f,idx,counts in Flist:
            if time.perf_counter()>=end:break
            for j in range(C):
                p=P[idx,j];true=(y[idx]==j)
                a=W.get((*f,j),0)
                for d in (-1,1):
                    # approximate evaluated actual step; stable numeric formula
                    z=counts*d
                    with np.errstate(divide='ignore',invalid='ignore'):
                        l=np.logaddexp(np.log(p)+z*np.log(2),np.log1p(-p))/np.log(2)
                    v=float(np.sum(z*true-l));b=a+d
                    W2=dict(W)
                    if b:W2[*f,j]=b
                    else:W2.pop((*f,j),None)
                    fee=8*(len(pack(S,prior,W2))-len(wire))
                    if np.isfinite(v):candidates.append((v-fee,f,j,d,idx,counts,fee))
        candidates.sort(key=lambda x:-x[0]);accepted=False
        for est,f,j,d,idx,counts,fee in candidates:
            if time.perf_counter()>=end:break
            # exact affected-only replay. Estimated order not a safe prune.
            X=E[idx].copy();X[:,j]+=d*counts
            R=gain(prior,E[idx],X,y[idx]);R[2]-=fee
            lo,hi,_=bounded(R.items(),F(1,4));checked+=1
            if lo<=0<hi:
                lo,hi,_=bounded(R.items(),F(1,256))
                if lo<=0<hi:unresolved+=1
            if lo>0:
                old=W.get((*f,j),0);b=old+d
                if b:W[*f,j]=b
                else:W.pop((*f,j),None)
                Wwire=pack(S,prior,W);assert 8*(len(Wwire)-len(wire))==fee
                E[idx]=X;wire=Wwire
                history.append(dict(paid_gain=[float(lo),float(hi)],bytes=len(wire),affected=len(idx),elapsed=time.perf_counter()-t));accepted=True;break
        if not accepted:break
    S2,P2,W2=unpack(wire);assert S2==S and P2==prior and W2==W
    initial=loss(prior,np.zeros_like(E),y);final=loss(prior,E,y)
    return wire,dict(scope='conditional raw lexical train only',rows=N,classes=C,features=len(Fmap),baseline_bytes=len(base),bytes=len(wire),accepted=len(history),exact_checks=checked,rounds=rounds,unresolved_signs=unresolved,seconds=time.perf_counter()-t,baseline_NLL=list(map(float,initial)),final_NLL=list(map(float,final)),paid_gain=[float(initial[0]-final[1]-8*(len(wire)-len(base))),float(initial[1]-final[0]-8*(len(wire)-len(base)))],history=history,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def evaluate(wire,I,A):
    S,P,W=unpack(wire);rows=defaultdict(list)
    for (ch,m,f,y),a in W.items():rows[ch,m,f].append((y,a))
    E=np.zeros((len(I),len(S)),dtype=np.int64);Y=[S.index(a)for a in A]
    for i,r in enumerate(I):
        for f,n in features(r).items():
            for y,a in rows.get(f,()):E[i,y]+=a*n
    lo,hi=loss(P,E,Y);good=sum(Y[i]==max(range(len(S)),key=lambda j:laws(P,E[i])[j])for i in range(len(I)))
    return dict(rows=len(I),correct=good,raw_NLL=[float(lo),float(hi)],bytes=len(wire),paid_NLL=[float(lo+8*len(wire)),float(hi+8*len(wire))])
if __name__=='__main__':
    i,a,out,seconds=sys.argv[1:];I,A=read_frames(i,a);wire,R=fit(I,A,float(seconds));Path(out+'.bin').write_bytes(wire);Path(out+'.json').write_text(json.dumps(R,indent=2));print(json.dumps({k:v for k,v in R.items() if k!='history'}))
