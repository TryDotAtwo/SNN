"""Portable finite positive recursive support over actual typed raw rows.

Primitive relations keep their original deterministic BAG multiplicity
for downstream WRL query. Rule closure uses Boolean existence, derives
only declared extra relations on the finite ACTUAL observed typed key
domain, each derived ground tuple has count one. No infinite recursive
proof multiplicity, no generated raw name or hidden semantic predicate.

Least fixed point materialization and bounded-proof lazy graph expose
the SAME primitive+derived typed relation interface. Every derivable
ground atom has proof depth <= total possible derived ground tuples,
so finite-domain exhaustive proof is an exact lower-retention fallback,
not a claimed efficient route. Resource refusal never means false.
"""
from dataclasses import dataclass
from itertools import product
from collections import defaultdict
from sys import maxsize
from causal_native_package import Reader,u,finish,index
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from deterministic_relation_program import Spec,Graph

def nat(x):return type(x)is int and x>=0
def vec(X):return u(len(X))+b"".join(map(u,X))
def readvec(R):return tuple(R.uint()for _ in range(R.uint()))
def prod(X):
    z=1
    for x in X:z*=x
    return z

@dataclass(frozen=True)
class Atom:
    relation:int
    args:tuple
    def __post_init__(self):
        if not nat(self.relation)or type(self.args)is not tuple or any(not nat(i)for i in self.args):raise ValueError("actual typed rule atom")
    def wire(self):return u(self.relation)+vec(self.args)
    @classmethod
    def read(cls,R):return cls(R.uint(),readvec(R))

@dataclass(frozen=True)
class Rule:
    types:tuple
    head:Atom
    body:tuple
    def __post_init__(self):
        if type(self.types)is not tuple or any(not nat(t)for t in self.types)or not isinstance(self.head,Atom)or type(self.body)is not tuple or any(not isinstance(a,Atom)for a in self.body):raise ValueError("actual positive finite typed rule")
        V={i for a in self.body for i in a.args}
        if V!=set(range(len(self.types)))or not set(self.head.args)<=V:raise ValueError("actual range-restricted no-new-key rule")
    def wire(self):return vec(self.types)+self.head.wire()+u(len(self.body))+b"".join(a.wire()for a in self.body)
    @classmethod
    def read(cls,R):return cls(readvec(R),Atom.read(R),tuple(Atom.read(R)for _ in range(R.uint())))

@dataclass(frozen=True)
class Program:
    base:Spec
    extra:tuple
    rules:tuple
    def __post_init__(self):
        if not isinstance(self.base,Spec)or type(self.extra)is not tuple or not isinstance(Spec(self.extra),Spec)or type(self.rules)is not tuple or any(not isinstance(r,Rule)for r in self.rules):raise ValueError("actual finite recursive support program")
        S=self.spec
        for r in self.rules:
            if r.head.relation<len(self.base.ports):raise ValueError("rule heads only actual derived schema")
            for a in (r.head,*r.body):
                if tuple(r.types[index(i,len(r.types))]for i in a.args)!=S.ports[index(a.relation,len(S.ports))]:raise ValueError("actual ordered typed rule signature")
    @property
    def spec(self):return Spec(self.base.ports+self.extra)
    def wire(self):return b"RSP1"+u(len(self.extra))+b"".join(vec(r)for r in self.extra)+u(len(self.rules))+b"".join(r.wire()for r in self.rules)
    @classmethod
    def read(cls,w,S):
        R=Reader(w)
        if R.raw(4)!=b"RSP1":raise ValueError("actual recursive support program")
        T=tuple(readvec(R)for _ in range(R.uint()));M=cls(S,T,tuple(Rule.read(R)for _ in range(R.uint())));finish(R,M.wire());return M
    def bound(self,G):
        if not G.valid or G.S!=self.base:raise ValueError("actual same prior primitive graph")
        return sum(prod(len(G.domains.get(t,()))for t in s)for s in self.extra)
    def _rows(self,G,r):
        L=G.L
        def go(J,D):
            H=Arena(L)
            try:
                H.add(2+len(J)+2*len(D));L.charge()
                if not J:yield tuple(D[i]for i in r.head.args);return
                def bound(j):return {k:D[v]for k,v in enumerate(r.body[j].args)if v in D}
                j=min(J,key=lambda j:(len(G.candidates(r.body[j].relation,bound(j))),j));a=r.body[j];B=bound(j);K=tuple(i for i in J if i!=j)
                Q=G.matches(a.relation,B,None)
                try:
                    for X,c in Q:
                        L.charge(1+len(X));E=dict(D);ok=True
                        for v,x in zip(a.args,X):
                            if v in E and E[v]!=x:ok=False;break
                            E[v]=x
                        if ok:yield from go(K,E)
                finally:Q.close()
            finally:H.close()
        yield from go(tuple(range(len(r.body))),{})
    def materialize(self,G):
        """Actual finite least positive closure, retaining primitive
        bag counts; sequential rule batches until whole pass stable."""
        if not G.valid or G.S!=self.base:raise ValueError("actual same primitive relation closure")
        L=G.L;R=Graph(self.spec,L,owner_certified=True)
        try:
            for j,D in enumerate(G.rows):
                for X,c in D.items():R.add(j,X,c)
            changed=True
            while changed:
                changed=False
                for r in self.rules:
                    T=Arena(L);U=set();p=r.head.relation;Q=None
                    try:
                        Q=self._rows(R,r)
                        for X in Q:
                            if X not in R.rows[p]and X not in U:T.add(2+len(X));U.add(X)
                        for X in U:R.add(p,X);changed=True
                    finally:
                        if Q is not None:Q.close()
                        T.close()
            return R
        except RecursionError as e:R.close();raise Refused("actual finite recursive closure stack")from e
        except BaseException:R.close();raise
    def prove(self,G,p,X,depth=None):
        """Exact finite-depth proof search, no least-closure table.
        Depth bound is number of all possible derived ground tuples.
        Primitive facts always exact existence, derived at depth0 false."""
        if not G.valid or G.S!=self.base or tuple(x.sort for x in X)!=self.spec.ports[index(p,len(self.spec.ports))]:raise ValueError("actual typed ground proof")
        if any(x not in G.values for x in X):return False
        L=G.L;B=self.bound(G)if depth is None else depth
        if not nat(B):raise ValueError("actual finite proof depth")
        D=defaultdict(list)
        for r in self.rules:D[r.head.relation].append(r)
        n=len(self.base.ports)
        def go(p,X,d):
            L.charge()
            if p<n:return X in G.rows[p]
            if not d:return False
            H=Arena(L)
            try:
                H.add(2+len(X))
                for r in D.get(p,()):
                    A={};ok=True
                    for i,x in zip(r.head.args,X):
                        if i in A and A[i]!=x:ok=False;break
                        A[i]=x
                    if not ok:continue
                    J=tuple(i for i in range(len(r.types))if i not in A)
                    for Y in product(*(G.domains.get(r.types[i],())for i in J)):
                        L.charge(1+len(J));V=dict(A);V.update(zip(J,Y))
                        if all(go(a.relation,tuple(V[i]for i in a.args),d-1)for a in r.body):return True
                return False
            finally:H.close()
        try:return go(p,tuple(X),B)
        except RecursionError as e:raise Refused("actual bounded ground proof stack")from e
    def open(self,G,mode="auto"):
        """Select admitted materialization vs exact lazy proof graph.
        Conservative named row quote, not running-time prediction."""
        if mode not in("auto","materialize","proof"):raise ValueError("actual support representation route")
        B=self.bound(G);L=G.L;prim=sum(2+len(X)for R in G.rows for X in R)+sum(3+len(v.key)for v in G.values)
        quote=prim+sum(prod(len(G.domains.get(t,()))for t in s)*(2+len(s))for s in self.extra)
        if mode=="materialize"or mode=="auto"and quote<=max(0,L.cells-L.live):
            try:return self.materialize(G)
            except Refused:
                if mode=="materialize":raise
        return LazyGraph(self,G,B)

class _Domain:
    """Actual typed value product with an exact/saturated size quote."""
    def __init__(self,P,B,G):
        self.P=P;self.B=B;self.G=G;self.D=tuple((B[i],)if i in B else G.domains.get(t,())for i,t in enumerate(P))
    def __len__(self):return min(maxsize,prod(map(len,self.D)))
    def __iter__(self):return product(*self.D)

class LazyGraph(Graph):
    """Read-only same-law Graph interface over unmaterialized support."""
    def __init__(self,P,G,B):
        self.program=P;self.base=G;self.S=P.spec;self.L=G.L;self.values=G.values;self.domains=G.domains;self.valid=True;self.B=B;self.rows=tuple(G.rows)+tuple(_Domain(s,{},G)for s in P.extra);self.occurrences=None
    def close(self):self.valid=False;self.rows=()
    def add(self,*_):raise ValueError("actual read-only proof graph")
    def candidates(self,r,B,mode="auto"):
        if r<len(self.base.rows):return self.base.candidates(r,B,mode)
        return _Domain(self.S.ports[r],B,self.base)
    def matches(self,r,B,alias,mode="auto"):
        if not self.valid or not self.base.valid:raise ValueError("actual live prior proof graph")
        if r<len(self.base.rows):yield from self.base.matches(r,B,alias,mode);return
        for X in self.candidates(r,B,mode):
            self.L.charge(1+len(X))
            if alias is not None:
                D={};S=tuple(D.setdefault(x,len(D))for x in X)
                if S!=alias:continue
            if self.program.prove(self.base,r,X,self.B):yield X,1

