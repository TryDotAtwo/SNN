"""QCP1 conditional query-string pretraining on raw source/query bytes.
A STOP/literal/copy categorical process; copy uniformly picks a source
interval of length <= learned K (K=0 all), literal byte law shared globally.
Proper on any finite source including empty. Exact all-use paid acceptance.
No answer input or semantic parsing.
"""
from collections import Counter
from math import gcd,log
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
from functools import reduce
import json,sys,base64,resource
import numpy as np
from raw_lexical_odds import put,get
from big_factor_log_intervals import bounded

def norm(a):
    g=reduce(gcd,a);return tuple(n//g for n in a)
class CP:
    def __init__(self,K,row,B):
        self.K=K;self.row=norm(row);self.B=norm(B)
        assert K>=0 and len(row)==3 and row[0]>0 and row[1]>0 and row[2]>=0 and len(B)==256 and min(B)>0
    def pack(self):
        # Uniform byte prior implicit. Otherwise positive baseline 1 and
        # exact sparse excess counts. Model includes all operation tickets.
        return b'QCP1'+put(self.K)+b''.join(put(n)for n in self.row)+put(sum(n!=1 for n in self.B))+b''.join(bytes([i])+put(n-1)for i,n in enumerate(self.B)if n!=1)
    @classmethod
    def unpack(cls,b):
        assert b[:4]==b'QCP1';p=4;K,p=get(b,p);R=[]
        for _ in range(3):n,p=get(b,p);R.append(n)
        m,p=get(b,p);B=[1]*256
        for _ in range(m):i=b[p];p+=1;n,p=get(b,p);B[i]=1+n
        M=cls(K,R,B);assert p==len(b)and M.pack()==b;return M

class Frame:
    def __init__(self,x,q):
        self.x=x;self.q=q;self.N=len(x);self.L=len(q);self.hits=[[]for _ in range(self.L+1)]
        for j in range(1,self.L+1):
            for k in range(1,j+1):
                w=q[j-k:j];i=x.find(w);n=0
                while i>=0:n+=1;i=x.find(w,i+1)
                if n:self.hits[j].append((k,n))
    def count_intervals(self,K):
        k=min(self.N,K or self.N);return k*self.N-k*(k-1)//2
    def exact(self,M):
        T=sum(M.row);s,l,c=M.row;B=M.B;V=sum(B);N=self.count_intervals(M.K)
        # Empty source: copy uses literal law, so proper general fallback.
        if not N:N=1;l+=c;c=0
        D=T*V*N;power=[1]
        for i in range(self.L):power.append(power[-1]*D)
        A=[1]+[0]*self.L
        for j in range(1,self.L+1):
            A[j]=A[j-1]*l*B[self.q[j-1]]*N
            if c:
                for k,n in self.hits[j]:
                    if not M.K or k<=M.K:A[j]+=A[j-k]*c*V*n*power[k-1]
        return A[-1]*s,power[-1]*T
    def expect(self,M):
        T=sum(M.row);s,l,c=(a/T for a in M.row);V=sum(M.B);N=self.count_intervals(M.K);Q=self.q
        if not N:l+=c;c=0;N=1
        # Finite real proposal only: exact DP accepts actual CP later.
        A=np.zeros(self.L+1);A[0]=1.
        Ed=[]
        for j in range(1,self.L+1):
            e=[(1,l*M.B[Q[j-1]]/V,0)]
            if c:e.extend((k,c*n/N,1)for k,n in self.hits[j]if not M.K or k<=M.K)
            Ed.append(e);A[j]=sum(A[j-k]*w for k,w,t in e)
        if not np.isfinite(A[-1])or A[-1]<=0:raise ArithmeticError("FP proposal underflow")
        Z=np.zeros(self.L+1);Z[-1]=1.;counts=np.zeros(3);counts[0]=1.;B=np.zeros(256);spans=[]
        for j in range(self.L,0,-1):
            for k,w,t in Ed[j-1]:
                val=Z[j]*w*A[j-k]/A[-1];Z[j-k]+=Z[j]*w
                counts[1+t]+=val
                if not t:B[Q[j-1]]+=val
                elif val:spans.append((j-k,j,val))
        return counts,B,spans,float(log(A[-1]*s,2))

def law(M,D):return [f.exact(M)for f in D]
def score(P):
    R=Counter()
    for n,d in P:assert n>0;R[d]+=1;R[n]-=1
    return R
def gain(P,Q,fee):
    R=score(P);R.subtract(score(Q));R[2]-=8*fee
    return bounded(R.items(),F(1,4))[:2]

def fit(D,seconds):
    t=perf_counter();deadline=t+seconds;N=len(D);C=Counter(b for f in D for b in f.q);chars=sum(C.values());B=tuple(C[i]+1 for i in range(256))
    uniform=CP(0,(N,chars,0),(1,)*256);base=CP(0,(N,chars,0),B)
    P0=law(uniform,D);P1=law(base,D);g=gain(P0,P1,len(base.pack())-len(uniform.pack()))
    if g[0]>0:best=base;P=P1
    else:best=uniform;P=P0
    initial=best;initialP=P;hist=[];checks=0
    # Candidate K selection: all lengths present in the observed query plus 0
    # for all source spans. No maximum introduced for a particular template.
    maxlen=max(f.L for f in D);Ks=range(maxlen+1)
    # Cheap complete scan by exact observed input-support likelihood on
    # first candidate row. Copy birth shares same mass as one literal event
    # in observed frame totals, one pseudo-observation (proper positive).
    initial_candidates=[]
    for k in Ks:
        if perf_counter()>=deadline:break
        X=CP(k,(N,chars,max(N,1)),best.B)
        # Float ranking only; exact all-use evaluation of selected order
        # below. No unsafe prune of untested K.
        try:v=sum(f.expect(X)[3]for f in D)-8*len(X.pack())
        except ArithmeticError:continue
        initial_candidates.append((v,k,X))
    initial_candidates.sort(key=lambda x:-x[0])
    # Selection via strict certified actual whole-law score; reserve time
    # only if available, no claim complete K optimization.
    for v,k,X in initial_candidates:
        if perf_counter()>=deadline:break
        Q=law(X,D);g=gain(P,Q,len(X.pack())-len(best.pack()));checks+=1
        if g[0]>0:
            best=X;P=Q;hist.append(dict(kind='copy birth',K=k,row=best.row,bytes=len(best.pack()),paid_gain=list(map(float,g)),seconds=perf_counter()-t))
            # Keep best candidate as seed for EM, not all independent fits.
            break
    # Proposal EM: expected sufficient statistics in one shared global row;
    # round expected counts (one pseudo count per byte) and accept exact.
    # Discrete outer precision menu: scale via powers two until observed
    # expected total precision, bounded by actual wall and physical code.
    rounds=0
    while best.row[2] and perf_counter()<deadline:
        rounds+=1;counts=np.zeros(3);bc=np.zeros(256)
        try:
            for f in D:
                a,b,_,_=f.expect(best);counts+=a;bc+=b
        except ArithmeticError:break
        # Count-resolution natural proposals, not universal optimum.
        row=tuple(max(1,int(round(a)))for a in counts)
        B=tuple(max(1,int(round(a))+1)for a in bc)
        # Both fixed byte row and co-adapted byte row, actual cost paid.
        opts=[CP(best.K,row,best.B),CP(best.K,row,B)]
        # Powers of two precision refinement within observed operation count,
        # e.g. coarse low-bit row vs high-precision count resolution.
        limit=sum(row);d=2
        while d<=limit:
            r=tuple(max(1,int(round(a*d/sum(counts))))for a in counts)
            opts.append(CP(best.K,r,best.B));d*=2
        winner=best;W=P;improved=False
        for X in opts:
            if perf_counter()>=deadline:break
            if X.pack()==winner.pack():continue
            Q=law(X,D);g=gain(W,Q,len(X.pack())-len(winner.pack()));checks+=1
            if g[0]>0:
                winner=X;W=Q;improved=True;hist.append(dict(kind='EM all-use',K=X.K,row=X.row,bytes=len(X.pack()),paid_gain=list(map(float,g)),seconds=perf_counter()-t))
        if not improved:break
        best=winner;P=W
    lu=bounded(score(initialP).items(),F(1,4))[:2];lf=bounded(score(P).items(),F(1,4))[:2];g=gain(initialP,P,len(best.pack())-len(initial.pack()))
    assert CP.unpack(best.pack()).pack()==best.pack()
    return best,dict(scope='source/query raw byte unsupervised conditional text, no answer labels',rows=N,query_bytes=chars,prior_bytes=len(initial.pack()),model_bytes=len(best.pack()),K=best.K,row=best.row,initial_NLL=list(map(float,lu)),final_NLL=list(map(float,lf)),paid_gain=list(map(float,g)),candidate_K_offered=len(initial_candidates),checks=checks,iterations=rounds,seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,history=hist)
def control():
    M=CP(1,(1,1,1),(1,)*256);f=Frame(b'aa',b'a');n,d=f.exact(M);assert F(n,d)==F(1,9)*(1+F(1,256))
    f=Frame(b'',b'a');n,d=f.exact(M);assert F(n,d)==F(2,9*256)
    f=Frame(b'a',b'aa');n,d=f.exact(M);assert F(n,d)==F(1,27)*(1+F(1,256))**2
if __name__=='__main__':
    control();i,out,sec=sys.argv[1:];start=perf_counter();D=[]
    for s in open(i):
        r=json.loads(s);assert set(r)=={'id','source','query'};D.append(Frame(base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True)))
    prep=perf_counter()-start;M,R=fit(D,max(0,float(sec)-prep));R['prep_seconds']=prep;R['total_seconds']=perf_counter()-start
    Path(out+'.bin').write_bytes(M.pack());Path(out+'.json').write_text(json.dumps(R,indent=2));print(json.dumps({k:v for k,v in R.items()if k!='history'}))
