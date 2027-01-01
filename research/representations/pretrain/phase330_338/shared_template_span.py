"""Proper finite stopped-span donor law from existing committed old role state.
All template/atom render paths are probability-marginalized; no selected
canonical target parse in scoring. Factorized normalizer when actual syntax
proves every path valid, generic exact finite enumeration fallback otherwise.
"""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from phase333_shared_atom_span import valid_cut

class Row:
    def __init__(self,law):
        # Actual finite observed atom portion of old proper capture law,
        # conditional on choosing an existing registered raw atom/donor.
        self.L=law;self.maps=((law.gcoef,law.global_atoms),(law.acoef,law.atoms),(law.dcoef,law.donors));self.total=sum((a*sum(D.values())for a,D in self.maps if a),F(0))
    def mass(self,w):return sum((a*D.get(w,0)for a,D in self.maps if a),F(0))/self.total if self.total else F(0)
    def support(self):return {w for a,D in self.maps if a for w,n in D.items()if n}

class Expert:
    def __init__(self,A,p,D,work):
        self.D=D;self.A=A;self.p=p;self.w=work;self.T,self.K=A.rows[p];self.rows={r:Row(L)for r,L in A.laws(p).items()};self.offers=[];self.cached=None
        # Eligibility and structural complete support only from actual old
        # rows, not the current target. For generally invalid renders, use
        # exact finite path quotient with explicit refusal; no semantics changed.
        used={r for r,R in self.rows.items()if R.total}
        fast=len(D)<=1 and all(len(v)==1 for i,v in D)
        bad=tuple(v for _,v in D)
        for k,t in enumerate(A.G.templates):
            R=tuple(self.rows[p,k,i]for i in range(len(t.namespaces)))
            if any(not r.total for r in R):continue
            self.offers.append((k,t,R))
            if fast and any(q in w for q in bad for w in t.anchors):fast=False
        if fast:
            seen=set()
            for k,t,R in self.offers:
                for r in R:
                    for a,C in r.maps:
                        if not a or id(C)in seen:continue
                        seen.add(id(C));self.w(len(C));
                        if any(q in x for q in bad for x in C):fast=False;break
        if fast:self.normal=sum(self.T[k]for k,t,R in self.offers)*sum(self.K)
        else:
            C=defaultdict(F)
            for k,t,R in self.offers:
                for V in product(*(r.support()for r in R)):
                    self.w(1+sum(map(len,V)));q=F(self.T[k]);w=t.anchors[0]
                    for r,v,a in zip(R,V,t.anchors[1:]):q*=r.mass(v);w+=v+a
                    for d,z in enumerate(self.K):
                        if valid_cut(D,w,d):C[w,d]+=q*z
            self.cached=C;self.normal=sum(C.values())
    def mass(self,w,d):
        if not self.normal:return F(0)
        if self.cached is not None:return self.cached.get((w,d),F(0))/self.normal
        if not valid_cut(self.D,w,d):return F(0)
        s=F(0)
        for k,t,R in self.offers:
            a0=t.anchors[0]
            if not w.startswith(a0):continue
            P={len(a0):F(1)}
            for r,a in zip(R,t.anchors[1:]):
                Z=defaultdict(F)
                for i,p in P.items():
                    for j in range(i,len(w)-len(a)+1):
                        self.w(1)
                        if w.startswith(a,j):
                            q=r.mass(w[i:j]);
                            if q:Z[j+len(a)]+=p*q
                P=Z
            s+=self.T[k]*P.get(len(w),0)
        return s*self.K[d]/self.normal

class Prefix:
    """All finite stopped-word continuations, same normalized (possibly
    overlapping) template paths. Strict prefix moment uses exact old maps;
    one requested prefix direct, optional full projection chosen by caller.
    """
    def __init__(self,E,admit=None,guard=None):
        self.E=E;self.cache={};self.index={};self.values={(): F(1) if E.normal else F(0)};self.named=8;self.admit=admit or (lambda n:None);self.guard=guard or (lambda q:q)
    def take(self,n):
        self.admit(n);self.named+=n
    def project(self):
        E=self.E
        if E.cached is not None:return
        for R in E.rows.values():
            for a,D in R.maps:
                if not a or id(D) in self.index:continue
                from collections import Counter
                C=Counter()
                for w,n in D.items():
                    E.w(1+len(w))
                    for i in range(len(w)):
                        k=w[:i]
                        if k not in C:self.take(8+len(k))
                        C[k]+=n
                self.index[id(D)]=C
    def strict(self,R,p):
        if not R.total:return F(0)
        z=F(0)
        for a,D in R.maps:
            if not a:continue
            if id(D) in self.index:n=self.index[id(D)].get(p,0)
            else:
                k=id(D),p
                if k not in self.cache:
                    self.E.w(len(D));self.take(8+len(p));self.cache[k]=sum(n for w,n in D.items()if len(w)>len(p) and w.startswith(p))
                n=self.cache[k]
            z+=a*n
        return self.guard(z/R.total)
    def mass(self,p):
        p=tuple(p);E=self.E
        if p in self.values:return self.values[p]
        if not E.normal:return F(0)
        if E.cached is not None:
            v=F(0)
            for (w,d),q in E.cached.items():
                E.w(1);s=tuple(w)+(tuple(dict(E.D)[d])if d else(256,))
                if s[:len(p)]==p:v+=q
            z=v/E.normal
        else:
            from functools import lru_cache
            v=F(0)
            for k,T,R in E.offers:
                for d,weight in enumerate(E.K):
                    if not weight:continue
                    C=[]
                    for i,a in enumerate(T.anchors):
                        C.append(tuple(a))
                        if i<len(R):C.append(R[i])
                    C.append(tuple(dict(E.D)[d])if d else(256,))
                    @lru_cache(None)
                    def f(j,i):
                        if i==len(p):return F(1)
                        if j==len(C):return F(0)
                        x=C[j];E.w(1)
                        if isinstance(x,tuple):
                            r=min(len(x),len(p)-i)
                            return f(j+1,i+len(x))if x[:r]==p[i:i+r] and r==len(x)else F(int(x[:r]==p[i:i+r] and r==len(p)-i))
                        suf=p[i:];n=0
                        while n<len(suf) and suf[n]<256:n+=1
                        a0=bytes(suf[:n]);z=F(0)
                        for l in range(n+1):
                            q=x.mass(a0[:l]);
                            if q:z+=q*f(j+1,i+l)
                        if n==len(suf):z+=self.strict(x,a0)
                        return self.guard(z)
                    v=self.guard(v+E.T[k]*weight*f(0,0))
            z=v/E.normal
        if not 0<=z<=1:raise ArithmeticError('actual positive prefix law')
        z=self.guard(z);self.take(8+len(p));self.values[p]=z;return z
