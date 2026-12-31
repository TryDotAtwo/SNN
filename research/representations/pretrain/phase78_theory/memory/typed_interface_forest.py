"""SYN2 support forest + latent type inside; uses exactly the scalar
positive syntax union and target-assignment ABI. No independent redraw
for repetitions in rule.Y. Type/list weights shared over all uses.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from latent_capture_factor import cap, Refused
from latent_symbolic_decision import Arena,lift_positive
from latent_symbolic_mdl import likelihood,maximize,ScoreCompare
from pretrain_native_resource_circuit_20261231 import Circuit
from typed_interface_bank import Bank,Nat,primitive_rows,weights,rowwire
class TypedInside:
    def __init__(self,P,bank,max_queries=None,max_terms=None):
        if tuple(r.arity for r in P.rules)!=bank.shape.arity:raise ValueError("source union grammar / type arity")
        self.P=P;self.B=bank;self.S=bank.S;self.zero=(self.S.zero,)*bank.shape.k
        self.T={};self.E={};self.qcap=cap(max_queries);self.tcap=cap(max_terms);self.terms=0
    def check(self):
        if self.qcap is not None and len(self.T)+len(self.E)>=self.qcap:raise Refused("typed cache query cap")
    def term(self):
        if self.tcap is not None and self.terms>=self.tcap:raise Refused("typed target term cap")
        self.terms+=1
    def combine(self,Z):
        Z=tuple(Z);return tuple(self.S.sum(v[t]for v in Z)for t in range(self.B.shape.k))
    def total(self,x):
        if x in self.T:return self.T[x]
        self.check();N=self.P.node(x);V=[]
        for j,C in N.derivations:
            self.term();V.append(self.B.fold(j,tuple(self.total(c)for c in C)))
        z=self.combine(V);self.check();self.T[x]=z;return z
    def event(self,x,y,prefix=False):
        if prefix and not y:return self.total(x)
        key=x,y,bool(prefix)
        if key in self.E:return self.E[key]
        self.check();N=self.P.node(x);V=[]
        if N.total and len(y)<=N.high and (prefix or len(y)>=N.low):
            for j,C in N.derivations:
                r=self.P.rules[j]
                for E,P in self.P.target_assignments(r,C,y,prefix):
                    self.term();a=dict(E)
                    v=self.B.fold(j,tuple(self.event(c,a[i])if i in a else self.event(c,P[1],True)if P is not None and i==P[0]else self.total(c)for i,c in enumerate(C)))
                    V.append(v)
        z=self.combine(V);self.check();self.E[key]=z;return z
    def partition(self,x):return self.B.root(self.total(x))
    def joint(self,x,y,prefix=False):return self.B.root(self.event(x,y,prefix))
    def report(self):return dict(typed_total_queries=len(self.T),typed_event_queries=len(self.E),typed_terms=self.terms,**self.B.report())
@dataclass(frozen=True)
class Observation:
    x:bytes
    y:bytes
    prefix:bool
    base:F  # proper raw base mass for same frame event
    gate:F
    n:int=1
    def __post_init__(self):
        b,g=F(self.base),F(self.gate)
        if type(self.x)!=bytes or type(self.y)!=bytes or type(self.prefix)!=bool or not 0<b<=1 or not 0<=g<=1 or type(self.n)!=int or self.n<1:raise ValueError("proper counted event")
        object.__setattr__(self,'base',b);object.__setattr__(self,'gate',g)
def eventmass(Z,J,o):
    if not 0<=J<=Z:raise RuntimeError("typed intersection")
    return o.base if not Z else (1-o.gate)*o.base+o.gate*F(J,Z)
def event_dd(A,Z,J,o):
    # Pointwise exact: unsupported input disables native launch. Neither
    # missing syntax nor zero event mass normalized away.
    return A.sum((A.mul(A.const(o.gate),A.div(J,Z)),A.mul(A.const((1-o.gate)*o.base),A.div(Z,Z)),A.mul(A.const(o.base),A.eq(Z,A.zero))))
def observations(P,B,O,**caps):
    I=TypedInside(P,B,**caps);roots=tuple((I.partition(o.x),I.joint(o.x,o.y,o.prefix))for o in O)
    return roots,I.report()
class Learn:
    def __init__(self,P,shape,options,obs,*,max_circuit=None,max_mul=None,max_cache=None,max_queries=None,max_terms=None):
        self.shape=shape;self.O=tuple(obs);self.C=Circuit(max_circuit);self.options,V=primitive_rows(shape,self.C,options)
        B=Bank(shape,self.C,V,max_mul=max_mul,max_cache=max_cache);self.roots,self.compile=observations(P,B,self.O,max_queries=max_queries,max_terms=max_terms)
        self.fees=tuple(tuple(len(rowwire(v))for v in R)for R in self.options)
    def wire(self,d):return self.shape.wire(tuple(v[i]for v,i in zip(self.options,d)))
    def evaluate(self,d):
        if len(d)!=len(self.options)or any(type(i)!=int or not 0<=i<len(v)for v,i in zip(self.options,d)):raise ValueError("typed domain assignment")
        V,stats=self.C.values(weights(self.C,self.options,d));return V,stats
    def mass(self,V):
        p=F(1)
        for (z,j),o in zip(self.roots,self.O):p*=eventmass(V[z],V[j],o)**o.n
        return p
    def credit(self,V):
        """Signed observed log-likelihood gradient. Full tied numerator
        AND per-input input partition. Valid on fixed positive-support
        cells; zero Z is a separate fallback branch. No counts fabricated
        for zero numerator posterior."""
        if V.circuit is not self.C:raise ValueError("old valuation")
        S=defaultdict(F);undef=0
        for (z,j),o in zip(self.roots,self.O):
            Z,J=V[z],V[j];p=eventmass(Z,J,o)
            if not Z:undef+=1;continue
            if not p:raise ValueError("zero observed event")
            S[j]+=o.n*o.gate/(Z*p);S[z]-=o.n*o.gate*J/(Z*Z*p)
        G,stats=self.C.reverse(V.__getitem__,S);return G,dict(unsupported_inputs=undef,**stats)
    def posterior(self,V,which):
        # Complete-data sufficient statistic for a given successful
        # typed observation or source parse event; repeated path uses count.
        if V.circuit is not self.C or not V[which]:raise ValueError("positive conditioned event")
        G,stats=self.C.reverse(V.__getitem__,{which:1/V[which]})
        return {k:a*V[self.C.vars[k]]for k,a in G.items()},stats
    def dd(self,max_nodes=None,max_apply=None,max_hist_entries=None):
        A=Arena(tuple(map(len,self.options)),max_nodes,max_apply,max_hist_entries)
        blocks={k:A.leaf(k[0],tuple(r[k[1]]for r in self.options[k[0]]))for k in self.C.vars}
        V=lift_positive(self.C,A,blocks)
        L=likelihood(A,((event_dd(A,V[z],V[j],o),o.n)for (z,j),o in zip(self.roots,self.O)))
        return A,L
    def select(self,*,prefix=b'',max_nodes=None,max_apply=None,max_dp_nodes=None,compare=None):
        A,L=self.dd(max_nodes,max_apply)
        q=maximize(A,L,self.fees,len(prefix)+len(self.shape.header()),compare=compare,max_dp_nodes=max_dp_nodes)
        d=q['assignment'];w=prefix+self.wire(d);V,stats=self.evaluate(d)
        if len(w)!=q['fee_bytes']or self.mass(V)!=q['mass']:raise RuntimeError("actual typed selected score/wire")
        return q,w,A.report(),stats
    def direct(self,*,prefix=b'',max_models=None,compare=None):
        from itertools import product
        from math import prod
        cap(max_models);C=ScoreCompare()if compare is None else compare
        n=prod(map(len,self.options))
        if max_models is not None and n>max_models:raise Refused("direct typed model count cap")
        B=None;ops=0
        for d in product(*(range(len(v))for v in self.options)):
            V,s=self.evaluate(d);ops+=s['scalar_ops'];p=self.mass(V);w=prefix+self.wire(d)
            r=1 if B is None else C.cmp(p,len(w),B[0],len(B[2]))
            if r>0 or r==0 and(len(w),d)<(len(B[2]),B[1]):B=(p,d,w)
        return dict(certified=True,mass=B[0],assignment=B[1],fee_bytes=len(B[2]),models=n,scalar_ops=ops,comparison=C.report()),B[2]
