"""Causal old-shard chronology certificates; read-only diagnostics, no changes to frozen model or RNG."""
from collections import Counter
import hashlib
import numpy as np

def raw_edges(xs):
    z=256; A=Counter()
    for a in xs:A[z,a]+=1;z=a
    return A

def joint_witness(raw,W,V,v):
    """Reconstruct a real alternate raw prefix, no fictitious old value/key table. Returns bytes and small diagnostics."""
    N=len(raw); assert N
    row=Counter(raw[:-1]);row[256]+=1;col=Counter(raw);t=raw[-1];w=lambda i:int(W[i]);m=min(map(w,row))
    target=sum(c for j,c in col.items() if V[j]==v)
    low=[i for i,n in row.items() if w(i)==m]
    assert 0<target<sum(row[i] for i in low)
    r=next(i for i in low if row[i]>=2);a=Counter({r:1});left=target-1
    for i in low:
        add=min(left,row[i]-(2 if i==r else 0));a[i]+=add;left-=add
    assert not left
    J={z:iter([j for j,n in col.items() if bool(V[j]==v)==z for _ in range(n)]) for z in (False,True)}
    A=Counter()
    for i,n in row.items():
        for z,num in ((True,a[i]),(False,n-a[i])):
            for _ in range(num):A[i,next(J[z])]+=1
    assert all(next(it,None) is None for it in J.values())
    def comps():
        P={i:i for i in set(row)|set(col)}
        def root(j):
            while P[j]!=j:P[j]=P[P[j]];j=P[j]
            return j
        for (i,j),n in A.items():
            if n:P[root(i)]=root(j)
        P[root(t)]=root(256) # artificial closure only for proving connectivity
        return {i:root(i) for i in P}
    copies=0
    while True:
        C=comps();base=C[r]
        e=next(((a,b) for (a,b),n in A.items() if n and C[a]!=base),None)
        if e is None:break
        i,j=e;k,l=next((a,b) for (a,b),n in A.items() if n and C[a]==base and (V[b]==v)==(V[j]==v))
        A[i,j]-=1;A[k,l]-=1;A[i,l]+=1;A[k,j]+=1;copies+=1
    out={}
    for (i,j),n in A.items():
        if n:out.setdefault(i,[]).extend([j]*n)
    s=[256];vs=[]
    while s:
        if out.get(s[-1]):s.append(out[s[-1]].pop())
        else:vs.append(s.pop())
    vs.reverse();assert vs[0]==256 and vs[-1]==t
    alt=bytes(vs[1:]);assert len(alt)==N and Counter(alt)==col and Counter([256,*alt[:-1]])==row
    edges=raw_edges(alt);assert sum(w(i)*n for (i,j),n in edges.items() if V[j]==v)==m*target
    return alt,dict(target_count=target,minimum_weight=m,minimum_score=m*target,components_joined=copies,old_word_changed=alt!=raw,word_hash=hashlib.sha256(alt).hexdigest())

class Chronology:
    def __init__(self,V):self.V=V;self.pages=[];self.ev=Counter();self.sample=None
    def begin(self,blk,oldH,M,bh):
        self.raw=bytes(blk);self.seen=bytearray();self.M=M;self.bh=bh;self.states=set(range(len(bh.e)));self.page=dict(old_bytes=len(blk),first_sync_after=None);self.pages.append(self.page)
        self.flag=[];self.cnt=oldH.sum(axis=1);v=oldH.sum(axis=0);self.mx=int(v.max());self.target=int(v.argmax())
        active=self.cnt>0
        for row in M:
            w=row[active];m=int(w.min());ix=active&(row==m)
            self.flag.append((bool((w==m).all()),self.mx<int(self.cnt[ix].sum()) and int(self.cnt[ix].max())>=2))
    def step(self,q,x):
        flat,struct=self.flag[q];syn=len(self.states)==1
        if syn and self.page['first_sync_after'] is None:self.page['first_sync_after']=len(self.seen)
        self.ev['queries']+=1;self.ev['FWA_synchronized']+=syn;self.ev['flat']+=flat;self.ev['chronology_given_only_margins']+=flat or struct;self.ev['structural_including_current_FWA']+=flat or (struct and syn)
        if self.sample is None and not flat and struct and syn:
            alt,cert=joint_witness(self.raw,self.M[q],self.V,self.target)
            def st(seq):
                s=0
                for x in seq:s=self.bh.f[x][s]
                return s
            assert st(alt+self.seen)==st(self.raw+self.seen)==self.bh.state
            Aq=sum(int(self.M[q,i])*n for (i,b),n in raw_edges(self.raw).items() if self.V[b]==self.target)
            self.sample=dict(page=len(self.pages)-1,preserved_suffix_length=len(self.seen),queried_weight_function_is_nonconstant=True,original_score=Aq,**cert)
        self.states={self.bh.f[x][s] for s in self.states};self.seen.append(x)
    def report(self):return dict(counts=dict(self.ev),pages=self.pages,earliest_nonflat_witness=self.sample)
