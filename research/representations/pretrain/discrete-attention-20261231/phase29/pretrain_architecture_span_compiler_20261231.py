"""Exact parser-free raw-substring write/continuation mixture.
Index built offline over observed bytes for teacher likelihood; every query has causal cutoff t.
A generation consumer may build from its current raw prefix; future bytes never needed.
"""
from fractions import Fraction as F
from collections import Counter
from bisect import bisect_left,bisect_right
from heapq import merge
from math import comb
from time import perf_counter
import itertools,json,random,sys
class Archive:
    def __init__(self,raw,degree=0):
        self.h=bytes(raw);self.degree=degree;self.to=[{}];self.link=[-1];self.length=[0];self.pref=[0]
        def new(l,link,trans):
            self.to.append(trans);self.link.append(link);self.length.append(l);return len(self.to)-1
        for x in raw:
            cur=new(self.length[self.pref[-1]]+1,-1,{});p=self.pref[-1]
            while p>=0 and x not in self.to[p]:self.to[p][x]=cur;p=self.link[p]
            if p<0:self.link[cur]=0
            else:
                q=self.to[p][x]
                if self.length[p]+1==self.length[q]:self.link[cur]=q
                else:
                    c=new(self.length[p]+1,self.link[q],self.to[q].copy())
                    while p>=0 and self.to[p].get(x)==q:self.to[p][x]=c;p=self.link[p]
                    self.link[q]=self.link[cur]=c
            self.pref.append(cur)
        N=len(self.to);C=[[]for _ in range(N)]
        for i in range(1,N):C[self.link[i]].append(i)
        self.tin=[0]*N;self.tout=self.tin.copy();k=0;stack=[(0,False)]
        while stack:
            u,exit=stack.pop()
            if exit:self.tout[u]=k
            else:
                self.tin[u]=k;k+=1;stack.append((u,True))
                for v in reversed(C[u]):stack.append((v,False))
        P=1<<(N-1).bit_length();self.P=P;A=[[]for _ in range(2*P)];self.A=A
        for e,s in enumerate(self.pref[1:],1):A[P+self.tin[s]].append(e)
        for p in range(P-1,0,-1):A[p]=list(merge(A[p*2],A[p*2+1]))
        # Clock shifts of a polynomial/exact positional moment are linear combinations of the same basis.
        V=[None]*(2*P);self.V=V
        for p,w in enumerate(A):
            if w:
                v=[[0]for _ in range(degree+1)]
                for e in w:
                    for i,c in enumerate(v):c.append(c[-1]+e**i)
                V[p]=v
    def walk(self,q,s=0):
        for c in q:
            s=self.to[s].get(c,-1)
            if s<0:break
        return s
    def pieces(self,s):
        if s<0:return
        lo=self.P+self.tin[s];hi=self.P+self.tout[s]
        while lo<hi:
            if lo&1:yield lo;lo+=1
            if hi&1:hi-=1;yield hi
            lo//=2;hi//=2
    def windows(self,s,lo,hi):
        if lo>hi:return
        for p in self.pieces(s):
            a=self.A[p]
            i=bisect_left(a,lo);j=bisect_right(a,hi)
            if j>i:yield p,i,j
    def moment_sum(self,s,lo,hi):
        z=[0]*(self.degree+1)
        for p,i,j in self.windows(s,lo,hi):
            for k,c in enumerate(self.V[p]):z[k]+=c[j]-c[i]
        return z
    def weighted(self,s,lo,hi,weight,shift):
        """Polynomial coefficients in raw endpoint, or arbitrary causal callback (exact fallback).
        Returns sum_e W(e-shift) over selected raw end positions.
        """
        if callable(weight):
            return sum((weight(e-shift)for p,i,j in self.windows(s,lo,hi)for e in self.A[p][i:j]),F(0))
        P=list(map(F,weight));assert len(P)<=self.degree+1
        r=[sum((P[k]*comb(k,j)*(-shift)**(k-j)for k in range(j,len(P))),F(0))for j in range(len(P))]
        return sum((x*y for x,y in zip(r,self.moment_sum(s,lo,hi))),F(0))
    def suffix_classes(self,t):
        s=self.pref[t]
        while s:
            yield s,self.length[self.link[s]]+1,min(t,self.length[s]);s=self.link[s]
    def source_from_state(self,s,r,t,weight,hazard,complete=False,min_end=1):
        """One nonempty-key state. Common write/end restriction only; no hidden key-specific future state."""
        assert 0<=t<=len(self.h)
        if s<0:return None
        den=self.weighted(s,min_end,t-1,weight,0)
        if not den:return None
        if not r:return F(0) if complete else F(1)
        d=len(r);q=self.walk(r,s)
        if q<0:return F(0)
        mass=self.weighted(q,min_end+d,t,weight,d)
        if not mass:return F(0)
        survival=F(1)
        for j in range(1,d):
            z=hazard(r[:j]);assert 0<=z<=1;survival*=1-z
        if complete:
            z=hazard(r);assert 0<=z<=1
            tail=self.weighted(q,t,t,weight,d) if t>=min_end+d else F(0)
            mass=z*mass+(1-z)*tail
        return survival*mass/den
    def source(self,q,r,t,weight,hazard,complete=False,min_end=1):
        assert q and len(q)<=t
        return self.source_from_state(self.walk(q),r,t,weight,hazard,complete,min_end)
    def mixsuffix(self,r,t,weight,hazard,alpha_prefix,complete=False):
        """All suffix lengths 1..t, alpha_prefix[L] = sum_{l<=L} raw prior weights.
        Eligibility depends on common write source availability. Caller supplies fallback if none.
        """
        m=F(0);z=F(0);groups=0
        for s,lo,hi in self.suffix_classes(t):
            a=alpha_prefix[hi]-alpha_prefix[lo-1]
            if not a:continue
            v=self.source_from_state(s,r,t,weight,hazard,complete)
            if v is not None:z+=a;m+=a*v;groups+=1
        return m/z if z else None,groups
    def structure_cost(self):
        return dict(raw_bytes=len(self.h),states=len(self.to),transitions=sum(map(len,self.to)),endpos_endpoint_copies=sum(map(len,self.A)),moment_integer_cells=sum(sum(map(len,v))for v in self.V if v),range_nodes=len(self.A))
def brute(raw,q,r,t,weight,hazard,complete=False,min_end=1):
    e=[i for i in range(max(len(q),min_end),t)if raw[i-len(q):i]==q];D=sum((weight(i)for i in e),F(0))
    if not D:return None
    if not r:return F(0) if complete else F(1)
    z=F(0);d=len(r)
    for i in e:
        if i+d>t or raw[i:i+d]!=r:continue
        s=weight(i)
        for j in range(1,d):s*=1-hazard(r[:j])
        if complete and i+d<t:s*=hazard(r)
        z+=s
    return z/D
def controls():
    start=perf_counter();checks=0;cases=[b'ababaac',b'aaaaaaa',b'abcacba',b'\x00\xff\x00\xff\x00']
    rg=random.Random(0)
    cases.extend(bytes(rg.randrange(97,100)for _ in range(n))for n in range(2,10))
    cost=[]
    for raw in cases:
        A=Archive(raw,2);cost.append(A.structure_cost());w=lambda e:F(1+e+e*e)
        h=lambda r:F(1+(sum(r)%2),4)
        keys_all=sorted({raw[i:j]for i in range(len(raw))for j in range(i+1,len(raw)+1)})
        U=[b'']+keys_all+[b'not-in-source']
        for t in range(1,len(raw)+1):
            P=[0]+list(itertools.accumulate((k+1 for k in range(t))))
            for q in keys_all:
                if len(q)>t:continue
                # All possible prefix/complete emissions supported by entire finite source (including impossible at this past cutoff).
                for r in U:
                    for complete in (False,True):
                        x=brute(raw,q,r,t,w,h,complete);assert x==A.source(q,r,t,[1,1,1],h,complete)==A.source(q,r,t,w,h,complete);checks+=1
            for r in U:
                for c in (False,True):
                    v=F(0);z=F(0)
                    for k in range(1,t+1):
                        y=brute(raw,raw[t-k:t],r,t,w,h,c)
                        if y is not None:v+=y*k;z+=k
                    a,n=A.mixsuffix(r,t,[1,1,1],h,P,c);assert a==(v/z if z else None);checks+=1
            # For every eligible source, sum complete outcome probability over all possible nonempty spellings.
            for q in keys_all:
                if len(q)<=t and A.source(q,b'',t,[1,1,1],h) is not None:
                    z=sum(A.source(q,r,t,[1,1,1],h,True)for r in keys_all);assert z==1;checks+=1
    return dict(exact_rational_checks=checks,cases=len(cases),wall_s=perf_counter()-start,scope='synthetic causal correctness only; exact offline cutoff and arbitrary-weight fallback, full output normalization',structures=cost)
def bench(raw):
    # No corpus model or fitting. Compare complete all-suffix mixtures by independent exact direct suffix scan.
    # Query at half known raw cutoff; use entire supplied raw only for offline data structure.
    t=len(raw)//2;h=lambda r:F(1,2);r=raw[t:t+1];P=list(range(t+1));start=perf_counter();A=Archive(raw,0);prep=perf_counter()-start
    st=perf_counter();x,k=A.mixsuffix(r,t,[1],h,P);compiled=perf_counter()-st
    st=perf_counter();w=lambda e:F(1);z=F(0);y=F(0)
    for n in range(1,t+1):
        u=brute(raw,raw[t-n:t],r,t,w,h)
        if u is not None:y+=u;z+=1
    v=y/z if z else None;assert v==x
    return dict(**A.structure_cost(),cutoff=t,latent_suffix_keys=t,eligible_index_classes=k,exact_law=str(x),prep_s=prep,compiled_query_s=compiled,direct_reference_query_s=perf_counter()-st,scope='one query; no assertion of end-to-end speed without prep, no raw model fit')
if __name__=='__main__':
    print(json.dumps(controls(),sort_keys=True))
