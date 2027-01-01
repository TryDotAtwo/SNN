"""Exact all-use positive moment tape for fixed complete weighted relation support.

This is source computation/cache, not a new deployed model or feature family.
An input monomial from event-owned relational reference expansion supplies
(ordered root tuple, actual coefficient interval, owner->required predicate
set). Pre-observed renderer and complete target inverse are bound once.
Aggregate identical dependency products, then reevaluate all retained
products under *any* new owner joint law on this SAME actual complete
candidate support, including zeros. No first-order approximation of shared
parameter replacement. Graph/renderer/support changes require actual new
construction unless owner certifies a common complete tagged superset.

For each owner the expression is linear in its required-set moment cells;
derivative exposure uses exact leave-one-factor-out products (zero-safe).
Cells of the same owner are constrained true joint probabilities, not
independent trainable knobs. Source derivatives are proposal/exposure only.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from event_owned_relation_moments import Moments,monomials
from causal_native_package import index

@dataclass(frozen=True)
class Result:
    total:tuple
    target:tuple
    exposure:object=None # caller-owned retained result; actual (owner,required) -> (d total,d target)
    @property
    def active(self):return bool(self.total[1])
    def law(self,A,rate):
        q=F(rate)
        if not 0<=q<1:raise ValueError("actual strict old reserve")
        if not q or not self.total[1]:return A.one,A.zero
        if not self.total[0]:raise Refused("actual positive witness normalizer unresolved")
        return A.number(1-q),A.mul(A.number(q),A.div(self.target,self.total))

class Tape:
    """Actual retained weighted witness coefficients. Scope includes
    complete source graph support, renderer, target and policy; caller
    owns immutable semantic_token identifying that whole actual law.
    """
    def __init__(self,A,source,arity,word,renderer,render_ports,*,allowed=None,semantic_token=None,owner_certified=False):
        if owner_certified is not True or semantic_token is None or type(arity)is not int or arity<0 or type(word)is not bytes:raise ValueError("actual complete source graph/renderer inverse binding")
        if allowed is not None and not allowed(word):raise ValueError("actual observed supported word")
        self.A=A;self.L=A.L;self.H=Arena(self.L);self.token=semantic_token;self.D={};self.valid=False;self.visits=0
        O=tuple(index(i,arity)for i in render_ports);Q=iter(source)
        try:
            for X,c,P in Q:
                self.L.charge(1+len(O)+len(P));self.visits+=1
                if len(X)!=arity:raise ValueError("actual ordered root arity")
                V=renderer(tuple(X[i]for i in O))
                if V is None:continue
                n=h=A.zero;V=iter(V)
                try:
                    for y,w in V:
                        if type(y)is not bytes or type(w)is not int and not isinstance(w,F)or w<=0:raise ValueError("actual finite positive prior render path")
                        if allowed is not None and not allowed(y):continue
                        w=A.number(w);n=A.add(n,w)
                        if y==word:h=A.add(h,w)
                finally:
                    if hasattr(V,"close"):V.close()
                if not n[1]:continue
                # No zero moment pruning: only a zero actual physical
                # coefficient or absent actual renderer deletes a term.
                if not c[1]:continue
                k=frozenset((o,r)for o,r in P.items()if r)
                if k not in self.D:self.H.add(5+sum(2+len(r)for o,r in k));self.D[k]=(A.zero,A.zero)
                a,b=self.D[k];self.D[k]=(A.add(a,A.mul(c,n)),A.add(b,A.mul(c,h)))
            self.valid=True
        except BaseException:self.close();raise
        finally:
            if hasattr(Q,"close"):Q.close()
    @classmethod
    def primitive(cls,G,P,bindings,A,word,renderer,render_ports,**kw):
        return cls(A,monomials(G,P,bindings,A),len(P.roots),word,renderer,render_ports,**kw)
    def close(self):
        self.valid=False;self.D.clear();self.H.close()
    def evaluate(self,joint,*,semantic_token,exposure=False):
        # Named result exposure ownership transfers to caller; H covers
        # only complete temporary construction, not future retained use.
        if not self.valid or semantic_token!=self.token:raise ValueError("actual retained source law mismatch")
        A=self.A;L=self.L;M=Moments(A,joint);D={};H=Arena(L);n=h=A.zero
        try:
            for k,(a,b)in self.D.items():
                V=tuple(k);L.charge(1+len(V));R=Arena(L)
                try:
                    R.add(1+len(V)*(5 if exposure else 2))
                    P=tuple(M.get(o,r)for o,r in V)
                    if exposure:
                        Q=[A.one]
                        for w in P:Q.append(A.mul(Q[-1],w))
                        z=Q[-1];s=A.one
                        for i in range(len(V)-1,-1,-1):
                            key=V[i];w=A.mul(Q[i],s);s=A.mul(s,P[i])
                            if key not in D:H.add(5+len(key[1]));D[key]=(A.zero,A.zero)
                            u,v=D[key];D[key]=(A.add(u,A.mul(a,w)),A.add(v,A.mul(b,w)))
                    else:
                        z=A.one
                        for w in P:
                            z=A.mul(z,w)
                            if not z[1]:break
                    n=A.add(n,A.mul(a,z));h=A.add(h,A.mul(b,z))
                finally:R.close()
            return Result(n,h,D if exposure else None)
        finally:M.close();H.close()

