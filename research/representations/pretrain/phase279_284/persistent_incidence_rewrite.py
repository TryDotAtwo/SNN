"""Reusable typed edge-local structural transductions on persistent memory.

A physical old occurrence can emit zero/multiple new typed occurrences
by selecting/reordering/duplicating old ports or inserting actual live
argument handles. Choice depends only on its COMPLETE observable port
profile. Same edge occurrence chosen by multiple pattern-edge variables
is correctly counted as ordinary homomorphisms.

Finite observer pullback closure: edge variable count and anonymous value
variable count do not grow. Each target link either maps to a source
port or becomes a live-argument condition. Every actual source pattern
bank is retained, so each rewrite is a positive LINEAR map of open
incidence profile tensors. Arbitrary cross-occurrence joins may exceed
this closure and need a different proof/direct graph route.
"""
from dataclasses import dataclass
from itertools import product
from collections import Counter,defaultdict
from causal_native_package import u,index
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from rooted_pattern_contract import Pattern,Edge,Ring
from persistent_incidence_memory import Summary,Graph,Sig,_Rows,_canon,_bits,_subs,_valid,_residue,_uint,_mask

@dataclass(frozen=True,order=True)
class Port:
    kind:int # 0 old physical port, 1 actual bound live argument
    index:int
    def __post_init__(self):
        if type(self.kind)is not int or self.kind not in (0,1):raise ValueError("actual rewrite port source")
        _uint(self.index)
    def wire(self):return u(2*self.index+self.kind)
    @classmethod
    def read(cls,R):
        a=R.uint();return cls(a&1,a>>1)

@dataclass(frozen=True,order=True)
class Shape:
    route:int
    ports:tuple
    def __post_init__(self):
        _uint(self.route)
        if type(self.ports)is not tuple or any(not isinstance(p,Port)for p in self.ports):raise ValueError("actual typed target shape")
    def check(self,S,old,args):
        T=S.ports[index(self.route,len(S.ports))]
        if len(T)!=len(self.ports):raise ValueError("actual target arity")
        for p,t in zip(self.ports,T):
            A=old if p.kind==0 else args
            if A[index(p.index,len(A))]!=t:raise ValueError("actual typed structural rewrite port")
    def wire(self):return u(self.route)+b"".join(p.wire()for p in self.ports)
    @classmethod
    def read(cls,R,S):
        r=R.uint();return cls(r,tuple(Port.read(R)for _ in S.ports[index(r,len(S.ports))]))

@dataclass(frozen=True)
class Test:
    port:int
    kind:int # equals argument, interior, live, aliases old second port, distinct
    value:int=0
    def __post_init__(self):
        _uint(self.port);_uint(self.value)
        if type(self.kind)is not int or self.kind not in range(5)or(self.kind in (1,2)and self.value):raise ValueError("actual profile rule test")
    def check(self,old,args):
        index(self.port,len(old))
        if self.kind==0:index(self.value,len(args))
        if self.kind in (3,4):index(self.value,len(old))
    def match(self,p,args):
        x=p[self.port]
        if self.kind==0:return x==args[self.value]
        if self.kind==1:return x<0
        if self.kind==2:return x>=0
        return (x==p[self.value])==(self.kind==3)
    def wire(self):
        return u(self.port)+bytes((self.kind,))+(u(self.value)if self.kind in (0,3,4)else b"")
    @classmethod
    def read(cls,R):
        p,t=R.uint(),R.raw(1)[0];return cls(p,t,R.uint()if t in (0,3,4)else 0)

@dataclass(frozen=True)
class Rule:
    source:int
    tests:tuple
    outputs:tuple # (actual shape, positive multiplicity)
    def __post_init__(self):
        _uint(self.source)
        if type(self.tests)is not tuple or any(not isinstance(t,Test)for t in self.tests)or type(self.outputs)is not tuple:raise ValueError("actual ordered typed rewrite rule")
        D=defaultdict(int)
        for s,c in self.outputs:
            if not isinstance(s,Shape)or type(c)is not int or c<=0:raise ValueError("actual occurrence output multiplicity")
            D[s]+=c
        object.__setattr__(self,"outputs",tuple(sorted(D.items())))
    def wire(self):
        return u(self.source)+u(len(self.tests))+b"".join(t.wire()for t in self.tests)+u(len(self.outputs))+b"".join(s.wire()+u(c)for s,c in self.outputs)
    @classmethod
    def read(cls,R,S):
        j=R.uint();T=tuple(Test.read(R)for _ in range(R.uint()));O=tuple((Shape.read(R,S),R.uint())for _ in range(R.uint()));return cls(j,T,O)

@dataclass(frozen=True)
class Rewrite:
    arg_types:tuple
    rules:tuple
    keep:bool=True # unmatched occurrences kept unchanged or deleted
    def __post_init__(self):
        if type(self.arg_types)is not tuple or any(type(t)is not int or t<0 for t in self.arg_types)or type(self.rules)is not tuple or any(not isinstance(r,Rule)for r in self.rules)or type(self.keep)is not bool:raise ValueError("actual reusable structural operation")
    def check(self,S):
        for r in self.rules:
            T=S.ports[index(r.source,len(S.ports))]
            for t in r.tests:t.check(T,self.arg_types)
            for s,c in r.outputs:s.check(S,T,self.arg_types)
    def args(self,live,handles):
        A=tuple(handles);B=dict(live)
        if len(A)!=len(self.arg_types)or any(type(h)is not int or B.get(h)!=t for h,t in zip(A,self.arg_types)):raise ValueError("actual typed live structural arguments")
        return A
    def outputs(self,S,r,p,args,L):
        for a in self.rules:
            L.charge(1+len(a.tests))
            if a.source==r and all(t.match(p,args)for t in a.tests):return a.outputs
        if not self.keep:return ()
        return ((Shape(r,tuple(Port(0,j)for j in range(len(S.ports[r])))),1),)
    def inverse(self,S):
        self.check(S);D=defaultdict(set)
        for r in self.rules:
            for s,c in r.outputs:D[s.route].add((r.source,s))
        if self.keep:
            for r,T in enumerate(S.ports):
                s=Shape(r,tuple(Port(0,j)for j in range(len(T))));D[r].add((r,s))
        return {r:tuple(sorted(A))for r,A in D.items()}
    def payload(self,S):
        self.check(S);return u(len(self.arg_types))+b"".join(map(u,self.arg_types))+bytes((int(self.keep),))+u(len(self.rules))+b"".join(r.wire()for r in self.rules)
    @classmethod
    def read_payload(cls,R,S):
        T=tuple(R.uint()for _ in range(R.uint()));k=R.raw(1)[0]
        if k not in (0,1):raise ValueError("actual rewrite default")
        X=cls(T,tuple(Rule.read(R,S)for _ in range(R.uint())),bool(k));X.check(S);return X

def preimage(e,r,s):
    if e.route!=s.route:raise ValueError("actual target pattern edge type")
    # A new live port has no old linked variable. At runtime new profile
    # validation enforces its actual live argument and external status.
    C=set()
    for j,v in e.links:
        p=s.ports[j]
        if p.kind==0:C.add((p.index,v))
    return Edge(r,tuple(sorted(C)),None)

def _replace(P,j,e):
    A=list(P.edges);A[j]=e
    return Pattern(P.types,tuple(A),P.roots)

def closure(S,patterns,ops,L):
    """Complete finite pullback pattern bank. Each inverse transformation
    changes only route and maps/deletes links of one existing edge
    variable. No new anonymous variable/edge occurrence is introduced.
    Cap refusal is unresolved, not evidence of no closure."""
    A=Arena(L);Q=[];D=set();O=tuple(ops)
    def add(P):
        if P not in D:
            S.check_pattern(P);A.add(1+len(P.types)+len(P.roots)+sum(2+len(e.links)+(len(e.alias)if e.alias else 0)for e in P.edges))
            D.add(P);Q.append(P)
    try:
        for P in patterns:add(P)
        F=defaultdict(set)
        for op in O:
            if not isinstance(op,Rewrite):raise ValueError("actual structural operation bank")
            for r,A0 in op.inverse(S).items():F[r].update(A0)
        F={r:tuple(sorted(A0))for r,A0 in F.items()}
        for P in Q:
            for j,e in enumerate(P.edges):
                for r,s in F.get(e.route,()):
                    L.charge(1+len(e.links));add(_replace(P,j,preimage(e,r,s)))
        return tuple(Q)
    finally:A.close()

def _choices(P,E,F):
    J=tuple(_bits(E));A=tuple(F.get(P.edges[j].route,())for j in J)
    for V in product(*A):
        Q=P
        for j,(r,s)in zip(J,V):Q=_replace(Q,j,preimage(P.edges[j],r,s))
        yield Q,J,V

def rewrite(M,op,handles,L):
    """Actual exact linear rewrite in a COMPLETE pullback bank.
    Missing source pattern requires compile from actual direct graph/replay,
    never pretend the unobserved discarded history is zero.
    """
    if not isinstance(op,Rewrite):raise ValueError("actual reusable rewrite")
    S=M.spec;op.check(S);args=op.args(M.live,handles);F=op.inverse(S);R=Ring(L,M.modulus);I={p:i for i,p in enumerate(M.patterns)};banks=[];hold=Arena(L)
    # Verify complete syntactic pullback bank before sparse support pruning.
    for P in M.patterns:
        for j,e in enumerate(P.edges):
            for r,s in F.get(e.route,()):
                L.charge(1+len(e.links))
                if _replace(P,j,preimage(e,r,s))not in I:raise Refused("actual observer pullback closure requires direct state/replay")
    # Index actual nonzero selected-edge masks over full common skeleton.
    cache={};A=Arena(L);masks=defaultdict(set)
    def skeleton(P):return P.types,P.roots,len(P.edges)
    def rows(j,E):
        if j not in cache:
            D=defaultdict(list)
            for s,c in M.banks[j]:
                L.charge();A.add(1);D[s.edges].append((s,c))
            cache[j]=D
        return cache[j].get(E,())
    try:
        for P,b in zip(M.patterns,M.banks):
            D=masks[skeleton(P)]
            for s,c in b:
                L.charge()
                if s.edges not in D:A.add(1);D.add(s.edges)
        for P in M.patterns:
            T=_Rows(R)
            try:
                for E in sorted(masks[skeleton(P)]):
                    for Q,J,V in _choices(P,E,F):
                        L.charge(1+len(J));j=I.get(Q)
                        if j is None:raise Refused("actual observer pullback closure requires direct state/replay")
                        for a,c in rows(j,E):
                            Z=[];w=c
                            for k,((r,s),p)in enumerate(zip(V,a.profiles)):
                                L.charge(1+len(s.ports))
                                D=dict(op.outputs(S,r,p,args,L));n=D.get(s,0)
                                if not n:w=0;break
                                w=R.mul(w,_residue(R,n))
                                if not w:break
                                z=_canon(tuple(p[q.index]if q.kind==0 else args[q.index]for q in s.ports));Z.append(z)
                            if w:
                                U=dict(zip(J,Z))
                                if _valid(P,a.internal,E,U):T.put(Sig(a.internal,E,tuple(Z)),w)
                hold.add(sum(T.cells(s,c)for s,c in T.D.items()));banks.append(T.finish())
            finally:T.close()
        return Summary(S,M.patterns,M.live,tuple(banks),M.modulus)
    finally:A.close();hold.close()

def direct(G,op,handles,L):
    """Actual arbitrary old graph identities retained. No pullback bank
    prerequisite. Preserve physical occurrence multiplicity exactly."""
    S=G.spec;op.check(S);A=op.args(G.live_types,handles);B=dict(G.live);D={v:h for h,v in B.items()};E={};R=Ring(L)
    for (r,p),c in G.edges:
        L.charge(1+len(p));Z={};q=tuple(D[v]if v in D else Z.setdefault(v,-1-len(Z))for v in p)
        for s,w in op.outputs(S,r,q,A,L):
            k=s.route,tuple(p[x.index]if x.kind==0 else B[A[x.index]]for x in s.ports);E[k]=R.add(E.get(k,0),R.mul(c,w))
    return G._new(dict(G.vertices),B,E)

def bound(S,P):
    """Finite closure upper for a fixed anonymous skeleton; all original
    links can be deleted or mapped to one of max physical arity ports.
    Original alias guards plus absent guard are the only possibilities."""
    a=max(map(len,S.ports),default=0);m=len(S.ports);n=1
    for e in P.edges:n*=max(1,m)*(a+1)**len(e.links)*(2 if e.alias is not None else 1)
    return n

