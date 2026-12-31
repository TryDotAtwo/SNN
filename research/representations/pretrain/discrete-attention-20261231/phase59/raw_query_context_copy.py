"""QCC1: combine a frozen proper QCT1 query context predictor with
source-interval COPY through an exactly learned global categorical gate.
The literal step (including STOP) is source-free; COPY uses only non-STOP
mass, so base OFF is exactly QCT1. Raw likelihood on source/query only.
"""
from raw_query_copy import Frame,put,get,law,gain,score
from raw_query_context import decode
from big_factor_log_intervals import bounded
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
from math import log,exp,isfinite
from collections import Counter
import numpy as np
import json,sys,base64,resource

class Model:
    def __init__(self,base,K=0,a=1,b=0):
        from math import gcd
        assert a>0 and b>=0 and K>=0
        g=gcd(a,b);self.a=a//g;self.b=b//g;self.K=K;self.base=base
    def pack(self):
        if not self.b:return self.base
        return b'QCC1'+put(len(self.base))+self.base+put(self.K)+put(self.a)+put(self.b)
    @classmethod
    def read(cls,z):
        if z[:4]==b'QCT1':return cls(z)
        assert z[:4]==b'QCC1';n,p=get(z,4);base=z[p:p+n];p+=n;K,p=get(z,p);a,p=get(z,p);b,p=get(z,p);X=cls(base,K,a,b);assert p==len(z)and X.pack()==z;return X

class ContextFrame:
    def __init__(self,x,q,T):
        self.f=Frame(x,q);self.L=len(q);self.Q=q;self.rows=[]
        for j in range(self.L+1):
            u=T
            for c in reversed(q[:j]):
                if c not in u[1]:break
                u=u[1][c]
            r=u[0];v=sum(r.values())+257;s=r.get(256,0)+1;lit=r.get(q[j],0)+1 if j<len(q)else 0
            self.rows.append((v,s,lit))
        self.edge_ratios=[[]for _ in range(self.L+1)]
        # ratios relative to source-free literal prefix law, FP proposals.
        p=[lit/v for v,s,lit in self.rows[:-1]]
        pref=[1.]
        for x in p:pref.append(pref[-1]*x)
        for j in range(1,self.L+1):
            for k,n in self.f.hits[j]:
                v,s,_=self.rows[j-k]
                self.edge_ratios[j].append((k,n*(1-s/v)*pref[j-k]/pref[j]))
    def exact(self,M):
        N=self.f.count_intervals(M.K)
        if not N or not M.b:
            u=1;v=1
            for d,s,l in self.rows[:-1]:u*=l;v*=d
            d,s,l=self.rows[-1];return u*s,v*d
        T=M.a+M.b;D=[d*T*N for d,s,l in self.rows[:-1]];P=[1]
        for d in D:P.append(P[-1]*d)
        A=[1]+[0]*self.L
        for j in range(1,self.L+1):
            d,s,l=self.rows[j-1];A[j]=A[j-1]*M.a*l*N
            for k,n in self.f.hits[j]:
                if not M.K or k<=M.K:
                    i=j-k;d,s,l=self.rows[i]
                    A[j]+=A[i]*M.b*(d-s)*n*(P[j]//P[i+1])
        d,s,l=self.rows[-1];return A[-1]*s,P[-1]*d
    def profile(self,K,r,posterior=False):
        N=self.f.count_intervals(K)
        if not N or not r:return 1.,(self.L,0.)
        # likelihood ratio versus frozen context literal law; avoids
        # underflow from tiny absolute queries; FP ONLY.
        A=np.zeros(self.L+1);A[0]=1.
        for j in range(1,self.L+1):
            A[j]=A[j-1]*(1-r)+sum(A[j-k]*r*z/N for k,z in self.edge_ratios[j] if not K or k<=K)
        if not np.isfinite(A[-1])or A[-1]<=0:raise ArithmeticError('FP proposal range')
        if not posterior:return A[-1],None
        B=np.zeros(self.L+1);B[-1]=1.;count=[0.,0.]
        for j in range(self.L,0,-1):
            v=B[j]*(1-r);B[j-1]+=v;count[0]+=v*A[j-1]/A[-1]
            for k,z in self.edge_ratios[j]:
                if not K or k<=K:
                    v=B[j]*r*z/N;B[j-k]+=v;count[1]+=v*A[j-k]/A[-1]
        return A[-1],count

def fit(D,base,seconds):
    t=perf_counter();deadline=t+seconds;off=Model(base);P0=law(off,D);P=P0;best=off;checks=0;hist=[]
    maxlen=max(f.L for f in D);N=sum(f.L for f in D)
    # Source-only global K menu, rank by derivative at c=0 (FP proposal).
    order=[]
    for K in range(maxlen+1):
        v=sum(sum(z for J in f.edge_ratios for k,z in J if not K or k<=K)/max(1,f.f.count_intervals(K))-f.L for f in D)
        order.append((v,K))
    order.sort(reverse=True)
    # Every dyadic amplitude up to observed event-count resolution, plus
    # 1−r symmetric; keep ranked candidates, no certified global exclusion.
    C=[];d=2
    while d<=2*max(1,N):
        C.append((d-1,1))
        if d>2:C.append((1,d-1))
        d*=2
    visited=0
    for derivative,K in order:
        if perf_counter()>=deadline:break
        opts=[]
        for a,b in C:
            if perf_counter()>=deadline:break
            r=b/(a+b);X=Model(base,K,a,b)
            try:v=sum(log(f.profile(K,r)[0],2) for f in D)-8*(len(X.pack())-len(base))
            except ArithmeticError:continue
            opts.append((v,X))
        visited+=1
        for v,X in sorted(opts,key=lambda x:-x[0]):
            if perf_counter()>=deadline:break
            Q=law(X,D);g=gain(P,Q,len(X.pack())-len(best.pack()));checks+=1
            if g[0]>0:
                best=X;P=Q;hist.append(dict(kind='birth',K=X.K,row=[X.a,X.b],gain=list(map(float,g)),seconds=perf_counter()-t));break
        if best.b:break
    rounds=0
    while best.b and perf_counter()<deadline:
        rounds+=1;A=B=0.
        try:
            for f in D:
                _,(a,b)=f.profile(best.K,best.b/(best.a+best.b),True);A+=a;B+=b
        except ArithmeticError:break
        r=B/(A+B);C=[(max(1,round(A)),max(1,round(B)))]
        n=2
        while n<=2*max(1,N):
            b=max(1,min(n-1,round(r*n)));C.append((n-b,b));n*=2
        improved=False
        for a,b in C:
            if perf_counter()>=deadline:break
            X=Model(base,best.K,a,b)
            if X.pack()==best.pack():continue
            Q=law(X,D);g=gain(P,Q,len(X.pack())-len(best.pack()));checks+=1
            if g[0]>0:
                best=X;P=Q;improved=True;hist.append(dict(kind='EM',K=X.K,row=[X.a,X.b],gain=list(map(float,g)),seconds=perf_counter()-t))
        if not improved:break
    a,b=bounded(score(P0).items(),F(1,4))[:2];c,d=bounded(score(P).items(),F(1,4))[:2];g=gain(P0,P,len(best.pack())-len(base))
    assert Model.read(best.pack()).pack()==best.pack()
    return best,dict(scope='actual source/query raw byte conditional training, QCT1 frozen proper context baseline, no answer labels',rows=len(D),query_bytes=N,base_bytes=len(base),bytes=len(best.pack()),K=best.K,row=[best.a,best.b],base_NLL=[float(a),float(b)],final_NLL=[float(c),float(d)],paid_gain=list(map(float,g)),K_offered=len(order),K_ranked=visited,exact_checks=checks,iterations=rounds,seconds=perf_counter()-t,history=hist)
if __name__=='__main__':
    i,cp,o,sec=sys.argv[1:];t=perf_counter();base=Path(cp).read_bytes();T=decode(base);D=[]
    for s in open(i):
        r=json.loads(s);assert set(r)=={'id','source','query'};D.append(ContextFrame(base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True),T))
    prep=perf_counter()-t;M,R=fit(D,base,max(0,float(sec)-prep));R.update(prep_seconds=prep,total_seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(o+'.bin').write_bytes(M.pack());Path(o+'.json').write_text(json.dumps(R,indent=2));print(json.dumps({k:v for k,v in R.items()if k!='history'}))
