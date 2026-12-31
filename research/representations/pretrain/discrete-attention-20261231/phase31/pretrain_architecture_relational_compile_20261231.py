"""Parser-free exact relational raw-memory compiler with all ambiguous observed matches.
Exogenous writes: every completed match A X B Y C, X,Y nonempty, not a selected hidden parser.
Common nonnegative actual pair weight may be a signed finite-rank expansion.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from bisect import bisect_right
from time import perf_counter
import json,math,random
from pretrain_architecture_span_compiler_20261231 import Archive
from pretrain_architecture_span_compiler_batch_20261231 import exactbatch
def starts(h,w):
    assert w;at=h.find(w)
    while at>=0:yield at;at=h.find(w,at+1)
class Relation:
    def __init__(self,archive,A,B,C,factors):
        assert B and C and factors
        self.I=archive;self.h=archive.h;self.A=A;self.B=B;self.C=C;self.n=len(self.h);self.factors=factors;self.cc=list(starts(self.h,C));self.V=[]
        for u,v in factors:
            pos=set(self.cc);z=0;a=[]
            for c in range(self.n+1):
                if c in pos:z+=v(c)
                a.append(z)
            self.V.append(a)
    def key(self,x):
        assert x
        return self.I.walk(self.A+x+self.B)
    def key_from_class(self,s):
        assert not self.A and s>0
        return self.I.walk(self.B,s)
    def weight(self,s,lo,hi,func,shift=0):
        return self.I.weighted(s,lo,hi,func,shift)
    def mass(self,s,t):
        U=t-len(self.C);z=F(0)
        if U<1 or s<0:return z
        for (u,v),V in zip(self.factors,self.V):
            z+=self.weight(s,1,U-1,lambda p:u(p)*(V[U]-V[p]))
        assert z>=0
        return z
    def numerator(self,s,r,t,complete=False):
        assert 0<=t<=self.n
        if s<0:return F(0)
        if not r:return F(0)if complete else self.mass(s,t)
        d=len(r);k=len(self.C);U=t-k;z=F(0)
        if U<1:return z
        if complete:
            s=self.I.walk(r+self.C,s)
            for (u,v),V in zip(self.factors,self.V):
                z+=self.weight(s,d+k+1,t,lambda p:u(p)*v(p+d),d+k)
        else:
            s=self.I.walk(r,s)
            for (u,v),V in zip(self.factors,self.V):
                z+=self.weight(s,d+1,U,lambda p:u(p)*(V[U]-V[p+d-1]),d)
        assert z>=0
        return z
    def law_state(self,s,r,t,complete=False):
        d=self.mass(s,t)
        if not d:return None
        z=self.numerator(s,r,t,complete);assert 0<=z<=d
        return z/d
    def law(self,x,r,t,complete=False):
        return self.law_state(self.key(x),r,t,complete)
    def class_values(self,s,t):
        """All output Y spellings, aggregated by their end-position class. Works for subsequent right-anchor-only decoder."""
        total=self.mass(s,t);M=defaultdict(F);checks=0
        if not total:return {},0
        U=t-len(self.C)
        for c in self.cc[:bisect_right(self.cc,U)]:
            if c<=1:continue
            for y,l,h in self.I.suffix_classes(c):
                lo=max(1,c-h);hi=c-l
                if lo>hi:continue
                v=F(0)
                for u,g in self.factors:v+=g(c)*self.weight(s,lo,hi,u)
                assert v>=0
                if v:M[y]+=v
                checks+=1
        assert sum(M.values())==total
        return {q:v/total for q,v in M.items()},checks
    def batch(self,requests):
        """requests=(raw_key,requested_payload,t,complete). Adaptive reuse arbitrary shifted role weights."""
        K=[self.key(x)for x,r,t,c in requests];I=self.I;S={};M=[F(0)]*len(requests);D=[F(0)]*len(requests);cost=Counter()
        def batch(Q,W):
            z,a=exactbatch(I,Q,W)
            cost['weight_calls']+=a['selected_weight_calls'];cost['naive_occurrence_calls']+=a['all_reference_occurrence_count'];cost['swept_endpoints']+=a['selected_swept_endpoints'];cost['count_queries']+=len(Q);cost['shift_group_passes']+=len(a['decisions'])
            return z
        T=sorted(set((s,t)for s,(_,_,t,_)in zip(K,requests)));ix={x:i for i,x in enumerate(T)};DD=[F(0)]*len(T);U=[(s,1,t-len(self.C)-1,0)for s,t in T]
        for j,((u,v),V) in enumerate(zip(self.factors,self.V)):
            a=batch(U,u);b=batch(U,lambda p:u(p)*V[p])
            for i,((s,t),x,y) in enumerate(zip(T,a,b)):
                if t>=len(self.C):DD[i]+=F(x)*V[t-len(self.C)]-y
        for i,(s,(_,_,t,_))in enumerate(zip(K,requests)):D[i]=DD[ix[s,t]]
        by=defaultdict(list)
        for i,(s,(x,r,t,c))in enumerate(zip(K,requests)):
            if not D[i]:continue
            if not r:M[i]=F(0)if c else D[i];continue
            by[len(r),c].append((i,s,r,t))
        for (d,c),L in sorted(by.items()):
            k=len(self.C)
            if c:
                Qs=[(I.walk(r+self.C,s),d+k+1,t,d+k)for i,s,r,t in L]
                for (u,v),V in zip(self.factors,self.V):
                    a=batch(Qs,lambda p:u(p)*v(p+d))
                    for (i,s,r,t),w in zip(L,a):M[i]+=w
            else:
                Qs=[(I.walk(r,s),d+1,t-k,d)for i,s,r,t in L]
                for (u,v),V in zip(self.factors,self.V):
                    a=batch(Qs,u);b=batch(Qs,lambda p:u(p)*V[p+d-1])
                    for (i,s,r,t),w,z in zip(L,a,b):M[i]+=F(w)*V[t-k]-z
        assert all(0<=a<=b for a,b in zip(M,D))
        out=[a/b if b else None for a,b in zip(M,D)]
        return out,dict(**cost,unique_denominators=len(T),requests=len(requests))
def chain(R,x,r,t,complete=False):
    """Exact multi-hop raw relation composition using sufficient endpos classes. No materialized intermediate spellings.
    Missing source maps to failure mass; caller must provide a proper fallback law there.
    All relations after the first must have A=b'' and identical archive, no output-dependent hidden controls outside class.
    """
    assert R and all(z.I is R[0].I for z in R)and not any(z.A for z in R[1:])
    p={R[0].key(x):F(1)};fail=F(0);work=0;seen=[]
    for i,A in enumerate(R[:-1]):
        nxt=R[i+1];z=defaultdict(F)
        for s,w in p.items():
            v,c=A.class_values(s,t);work+=c
            if not v:fail+=w;continue
            for j,u in v.items():z[nxt.key_from_class(j)]+=w*u
        p=dict(z);seen.append(len(p))
    mass=F(0)
    for s,w in p.items():
        v=R[-1].law_state(s,r,t,complete)
        if v is None:fail+=w
        else:mass+=w*v
    assert 0<=mass+fail<=1
    return mass,fail,dict(class_steps=work,states_at_hop=seen)
def brute(A,x,t):
    h=A.h;k=A.A+x+A.B;D=Counter()
    for p in range(len(k),t):
        if h[p-len(k):p]!=k:continue
        for c in range(p+1,t-len(A.C)+1):
            if h[c:c+len(A.C)]!=A.C:continue
            w=sum((u(p)*v(c)for u,v in A.factors),F(0));assert w>=0
            if w:D[h[p:c]]+=w
    z=sum(D.values())
    return {y:w/z for y,w in D.items()}if z else None
def brute_chain(R,x,t):
    p={x:F(1)};fail=F(0)
    for A in R:
        z=Counter()
        for y,w in p.items():
            D=brute(A,y,t)
            if D is None:fail+=w
            else:
                for d,v in D.items():z[d]+=w*v
        p=dict(z)
    assert sum(p.values())+fail==1
    return p,fail
def eval_brute(p,r,c):
    return None if p is None else sum((v for y,v in p.items()if (y==r if c else y.startswith(r))),F(0))
def checks():
    st=perf_counter();counts=Counter();M=[];g=random.Random(0)
    cases=[(b'ab|c!c|d!ab|e!e|f!',b'',b'|',b'!'),(b'aaaaaaabaaaaab',b'a',b'a',b'b'),(b'abbababcabbbac',b'ab',b'b',b'c'),(bytes([0,1,0,1,0,2,0,1,0,2]),bytes([0]),bytes([1]),bytes([2]))]
    cases.extend((bytes(g.randrange(97,100)for i in range(n)),b'',bytes([98]),bytes([99]))for n in range(6,13))
    for raw,a,b,c in cases:
        I=Archive(raw,0);f=[(lambda p:p+2,lambda c:c+1),(lambda p:-1,lambda c:1)]
        A=Relation(I,a,b,c,f);U=sorted({raw[i:j]for i in range(len(raw))for j in range(i+1,len(raw)+1)})+[b''];R=[];truth=[]
        keys=[x for x in U[:-1]if a+x+b in raw]+[b'absent-key']
        for t in range(1,len(raw)+1):
            for x in keys:
                p=brute(A,x,t)
                if p:
                    D,op=A.class_values(A.key(x),t);E=Counter()
                    for y,v in p.items():E[I.walk(y)]+=v
                    assert D==dict(E);counts['class_aggregate_checks']+=1
                payload=sorted({b'',b'absent-output'}|{y[:i]for y in (p or {}) for i in range(1,len(y)+1)})
                for r in payload:
                    for c0 in (False,True):
                        z=eval_brute(p,r,c0);q=A.law(x,r,t,c0);assert z==q;truth.append(q);R.append((x,r,t,c0));counts['rational_single_checks']+=1
        rr,cost=A.batch(R);assert rr==truth;counts['rational_batch_checks']+=len(rr)
        # No left anchor for intermediate computed address. Test full failure mass and raw terminal spellings.
        B=Relation(I,b'',b,c,[(lambda p:1,lambda c:c+1)]);C=Relation(I,b'',b,c,[(lambda p:p+1,lambda c:1)])
        for t in (len(raw)//2,len(raw)):
            for x in keys:
                pp,fail=brute_chain([A,B,C],x,t)
                payload=sorted({b'',b'absent-output'}|{y[:i]for y in pp for i in range(1,len(y)+1)})
                for r in payload:
                    for co in (False,True):
                        z,f0,work=chain([A,B,C],x,r,t,co);assert z==eval_brute(pp,r,co)and f0==fail;counts['three_hop_checks']+=1
        M.append(dict(raw_bytes=len(raw),archive_states=len(I.to),cost=cost))
    return dict(cases=len(cases),checks=counts,wall_s=perf_counter()-st,structures=M)
def bench():
    raw=(b'aaab'*(4096//4));st=perf_counter();I=Archive(raw,0);A=Relation(I,b'',b'a',b'b',[(lambda p:1+raw[p-1],lambda c:1+c%3)]);prep=perf_counter()-st
    X=b'a';Q=[(X,b'a',t,False)for t in range(1,len(raw)+1)]+[(X,b'aa',t,True)for t in range(1,len(raw)+1)]
    st=perf_counter();P,cost=A.batch(Q);batch_s=perf_counter()-st
    st=perf_counter();V=[A.law(x,r,t,c)for x,r,t,c in Q];ref_s=perf_counter()-st;assert P==V
    # Number of actual all-parse writes under key X at final snapshot, independent count oracle.
    ptr=0;total=0;ends=[i for i in range(2,len(raw)+1)if raw[i-2:i]==b'aa']
    for c in starts(raw,b'b'):
        while ptr<len(ends)and ends[ptr]<c:ptr+=1
        total+=ptr
    return dict(**I.structure_cost(),**cost,raw_possible_write_pairs=total,prep_s=prep,batch_s=batch_s,direct_reference_s=ref_s,exact_checks=len(Q),scope='synthetic overlapping all-parse matching/compiler only; no data fit or physical GPU')
if __name__=='__main__':
    print(json.dumps(dict(controls=checks(),bench=bench()),sort_keys=True))
