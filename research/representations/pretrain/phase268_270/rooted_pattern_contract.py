"""Native typed rooted homomorphism-count operation from actual causal graph.

Portable anonymous variable-arity incidence pattern payload (for owner
operator bank; no new top-level CP). Edge variables eliminated exactly
through their actual functional ordered ports; duplicate actual raw rows
count as distinct occurrence choices. Repeated variables are true aliases.
General root tensor via owner's exact sparse natural join, adaptive factor
elimination or streaming direct fallback. No source raw IO/answer labels.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from contextlib import contextmanager
from causal_native_package import u,index
from context_key_graph import Schema
from latent_relation_memory import Pattern as JoinPattern,join
from causal_join_emitter import add,mul
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

def _uint(x):
    if type(x)is not int or x<0:raise ValueError("actual anonymous variable")
    return x
def _alias(A):
    D={};return tuple(D.setdefault(v,len(D))for v in A)

@dataclass(frozen=True)
class Edge:
    route:int
    links:tuple # sorted (actual ordered port, anonymous value variable)
    alias:object=None
    def __post_init__(self):
        _uint(self.route)
        if type(self.links)is not tuple or tuple(sorted(set(self.links)))!=self.links:raise ValueError("actual incidence pattern links")
        for j,v in self.links:_uint(j);_uint(v)
        if self.alias is not None and(type(self.alias)is not tuple or any(type(v)is not int or v<0 for v in self.alias)or _alias(self.alias)!=self.alias):raise ValueError("actual exact edge alias type")
    def wire(self,S):
        return u(self.route)+(b"\0"if self.alias is None else b"\1"+b"".join(map(u,self.alias)))+u(len(self.links))+b"".join(u(j)+u(v)for j,v in self.links)
    @classmethod
    def read(cls,R,S):
        r,t=R.uint(),R.raw(1)[0];n=len(S.routes[index(r,len(S.routes))].ports)
        if t not in (0,1):raise ValueError("actual pattern alias tag")
        A=tuple(R.uint()for _ in range(n))if t else None
        return cls(r,tuple((R.uint(),R.uint())for _ in range(R.uint())),A)

@dataclass(frozen=True)
class Pattern:
    types:tuple # value namespace int or None wildcard
    edges:tuple # each distinct pattern vertex chooses an actual edge occurrence independently
    roots:tuple # ordered output value variables, alias repetition allowed
    def __post_init__(self):
        if type(self.types)is not tuple or any(x is not None and(type(x)is not int or x<0)for x in self.types)or type(self.edges)is not tuple or any(not isinstance(e,Edge)for e in self.edges)or type(self.roots)is not tuple:raise ValueError("actual typed incidence pattern")
        for e in self.edges:
            for j,v in e.links:index(v,len(self.types))
        for v in self.roots:index(v,len(self.types))
    def check(self,S):
        if not isinstance(S,Schema):raise ValueError("actual declared incidence schema")
        for e in self.edges:
            R=S.routes[index(e.route,len(S.routes))]
            if e.alias is not None and len(e.alias)!=len(R.ports):raise ValueError("actual alias pattern arity")
            for j,v in e.links:index(j,len(R.ports))
    def payload(self,S):
        self.check(S)
        return u(len(self.types))+b"".join(u(0 if t is None else t+1)for t in self.types)+u(len(self.edges))+b"".join(e.wire(S)for e in self.edges)+u(len(self.roots))+b"".join(map(u,self.roots))
    @classmethod
    def read_payload(cls,R,S):
        T=tuple(x-1 if x else None for x in(R.uint()for _ in range(R.uint())));E=tuple(Edge.read(R,S)for _ in range(R.uint()));O=tuple(R.uint()for _ in range(R.uint()));P=cls(T,E,O);P.check(S);return P

def from_witness(G,context,roots,selected,*,alias=True):
    """Actual source-born anonymous operation. selected=(actual edge ID,
    iterable selected port indexes); repeated same edge ID unifies the
    actual edge variable. Every future compatible occurrence contributes,
    not the chosen source witness ID. Root/edge IDs never serialized.
    """
    if not G.sealed:raise ValueError("actual complete sealed prior graph")
    ctx=G.contexts[index(context,len(G.contexts))];nodes=set(ctx.nodes.values());J={};E={};R=tuple(roots)
    if any(v not in nodes for v in R):raise ValueError("actual rooted same prior context")
    for v in R:J.setdefault(v,len(J))
    for e,P in selected:
        x=G.edges[index(e,len(G.edges))]
        if any(v not in nodes for v in x.nodes):raise ValueError("actual same-context witness edge")
        V=E.setdefault(e,set())
        for j in P:index(j,len(x.nodes));V.add(j)
    A=[];bound=set()
    for e,P in E.items():
        x=G.edges[e];C=[]
        for j in sorted(P):
            v=x.nodes[j];i=J.setdefault(v,len(J));bound.add(i);C.append((j,i))
        A.append(Edge(x.route,tuple(C),x.alias if alias else None))
    T=tuple(None if i in bound else G.node_types[v]for v,i in J.items())
    return Pattern(T,tuple(A),tuple(J[v]for v in R))

class Ring:
    def __init__(self,L,q=None):
        if q is not None and(type(q)is not int or q<2):raise ValueError("actual modular count carrier")
        if q is not None and L.bits is not None and 2*q.bit_length()+1>L.bits:raise Refused("actual modular count limbs")
        self.L=L;self.q=q
    def add(self,a,b):
        if self.q is None:return add(a,b,self.L)
        self.L.charge();return(a+b)%self.q
    def mul(self,a,b):
        if self.q is None:return mul(a,b,self.L)
        self.L.charge();return(a*b)%self.q

@dataclass
class Factor:
    scope:tuple
    rows:dict
    arena:Arena
    def close(self):self.rows.clear();self.arena.close()

def _insert(F,k,v,R):
    if not v:return
    D=F.rows;A=F.arena;w=D.get(k,0);z=R.add(w,v);old=(w.bit_length()+7)//8;new=(z.bit_length()+7)//8
    if not w:
        if z:A.add(1+len(k)+new);D[k]=z
    elif z:
        d=new-old
        if d>0:A.add(d)
        elif d<0:A.drop(-d)
        D[k]=z
    else:
        A.drop(1+len(k)+old);del D[k]

def _factor(scope,L):return Factor(tuple(scope),{},Arena(L))

@contextmanager
def factors(P,G,context,R):
    """Eliminate independently chosen edge occurrence vertices through
    their functional ports. Actual positive row counts are factor weights.
    Equal source projection rows ADD rather than dedup witness choices.
    """
    if not G.sealed:raise ValueError("actual complete sealed prior graph")
    P.check(G.schema);ctx=G.contexts[index(context,len(G.contexts))];L=R.L;A=Arena(L);F=[]
    try:
        V=tuple(ctx.nodes.values());A.add(len(V));E=set()
        for v in V:
            for e,j in G.incidence[v]:
                L.charge()
                if e not in E:A.add(1);E.add(e)
        Q=defaultdict(list)
        for e in E:A.add(1);Q[G.edges[e].route].append(G.edges[e])
        implied=defaultdict(set)
        for e in P.edges:
            S=tuple(sorted(set(v for j,v in e.links)));B=_factor(S,L);F.append(B)
            route=G.schema.routes[e.route]
            for j,v in e.links:implied[v].add(route.ports[j].namespace)
            for x in Q[e.route]:
                L.charge(1+len(e.links))
                if e.alias is not None and x.alias!=e.alias:continue
                D={};ok=True
                for j,v in e.links:
                    z=x.nodes[j];t=P.types[v]
                    if (t is not None and t!=G.node_types[z])or(v in D and D[v]!=z):ok=False;break
                    D[v]=z
                if ok:_insert(B,tuple(D[v]for v in S),1,R)
        for v,t in enumerate(P.types):
            # Existing incident factors already enforce declared type.
            # Isolated variables need their actual complete value domain.
            if v in implied:continue
            B=_factor((v,),L);F.append(B)
            for z in V:
                L.charge()
                if t is None or G.node_types[z]==t:_insert(B,(z,),1,R)
        yield F
    finally:
        for x in F:x.close()
        A.close()

def _join(F,S,R):
    """Exact owner sparse positive support join. Numeric coefficient
    ring is applied only after actual consistent full assignments."""
    L=R.L;Q=tuple(F);B=_factor(S,L)
    try:
        if any(not f.rows for f in Q):return B
        D=tuple(f.rows for f in Q);P=tuple(JoinPattern(i,f.scope)for i,f in enumerate(Q));w=join(D,P,L)
        try:
            for E in w:
                v=1
                for f in Q:
                    v=R.mul(v,f.rows[tuple(E[x]for x in f.scope)])
                    if not v:break
                if v:_insert(B,tuple(E[x]for x in S),v,R)
        finally:w.close()
        return B
    except BaseException:B.close();raise

def tensor(P,G,context,*,modulus=None,mode="auto"):
    """Exact count tensor over ordered roots. Ordinary call chooses
    actual sparse factor elimination or streaming full join if its
    intermediate-support upper exceeds available named row capacity.
    Choice is a safe resource quote, not a semantic exclusion or speed
    optimum. Caller owns returned root table; no source data replay.
    """
    if mode not in ("auto","direct"):raise ValueError("actual tensor execution mode")
    L=G.L;R=Ring(L,modulus);O=tuple(sorted(set(P.roots)));X=None;out=Arena(L)
    with factors(P,G,context,R)as F:
        try:
            hidden=set(range(len(P.types)))-set(O)
            while hidden and mode=="auto":
                offers=[]
                for v in hidden:
                    I=tuple(i for i,f in enumerate(F)if v in f.scope)
                    if not I:raise AssertionError("actual full variable domain")
                    S=tuple(sorted(set(x for i in I for x in F[i].scope)-{v}))
                    # Actual product of supports is an upper, not an
                    # asserted general join output size.
                    cap=max(0,L.cells-L.live);q=1
                    for i in I:q=min(cap+1,q*len(F[i].rows))
                    offers.append((min(cap+1,q*(1+len(S))),len(S),v,I,S));L.charge(1+len(I)+len(S))
                quote,_,v,I,S=min(offers)
                if quote>L.cells-L.live:break
                try:B=_join(tuple(F[i]for i in I),S,R)
                except Refused:break # same unchanged factors; exact direct fallback if resources remain
                for i in reversed(I):F.pop(i).close()
                F.append(B);hidden.remove(v)
            X=_join(F,O,R);D={}
            for k,v in X.rows.items():
                E=dict(zip(O,k));z=tuple(E[x]for x in P.roots);out.add(1+len(z)+(v.bit_length()+7)//8);D[z]=v
            return D
        finally:
            if X is not None:X.close()
            out.close() # returned table caller-owned, transient duplication admitted

def rooted_values(P,G,*,modulus=None,mode="auto"):
    """One root contextual scalar operation on exact same actual graphs.
    Each root's disconnected witnesses remain within its own actual prior
    context, including other components. No cross-frame node join."""
    if len(P.roots)!=1:raise ValueError("actual scalar rooted count operation")
    L=G.L;n=len(G.node_types);L.take(n)
    try:
        V=[0]*n
        for i,c in enumerate(G.contexts):
            for (v,),w in tensor(P,G,i,modulus=modulus,mode=mode).items():V[v]=w
        L.take(n)
        try:return tuple(V)
        finally:L.release(n) # caller owns immutable output
    finally:L.release(n)

