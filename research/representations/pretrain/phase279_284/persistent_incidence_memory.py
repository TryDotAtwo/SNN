"""Persistent typed graph memory via open incidence profile tensors.

Exact observer family: finite arbitrary-arity rooted incidence patterns;
value identity and occurrence multiplicity are real. A live boundary
contains the only directly addressable vertices. Sealed interior cannot
be directly targeted by later edits, except profile-defined occurrence
edits. Full ordered boundary/interior-port profile is retained for each
chosen pattern edge; external value aliases are diagonalized ONLY at
readout. This is essential for noninjective boundary transport.

No source IO, no actual run. Direct weighted graph fallback has identical
declared semantics. New observer/unsupported interior edit needs actual
direct state or replay; not free reconstruction from compressed summary.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from itertools import combinations
from causal_native_package import u,index
from joint_latent_parse import Refused
from latent_rule_provenance import Arena
from rooted_pattern_contract import Pattern,Ring,_factor,_insert,_join

def _uint(x):
    if type(x)is not int or x<0:raise ValueError("actual graph identifier")
    return x
def _bits(m):
    while m:
        a=m&-m;yield a.bit_length()-1;m^=a
def _subs(m):
    x=m
    while True:
        yield x
        if not x:return
        x=(x-1)&m
def _alias(A):
    D={};return tuple(D.setdefault(v,len(D))for v in A)
def _canon(A):
    # Only sealed-interior labels are local equality names. Live handle
    # labels are actual nonnegative public identity, not canonically renumbered.
    D={};return tuple(v if v>=0 else D.setdefault(v,-1-len(D))for v in A)
def _mask(k):return (1<<k)-1

def _residue(R,x):
    if R.q is None or x<R.q:return x
    if R.L.bits is not None and x.bit_length()>R.L.bits:raise Refused("actual count conversion limb cap")
    R.L.charge(max(1,(x.bit_length()+63)//64));return x%R.q

@dataclass(frozen=True)
class Spec:
    ports:tuple # actual edge type -> ordered value namespace IDs
    def __post_init__(self):
        if type(self.ports)is not tuple or any(type(r)is not tuple or any(type(t)is not int or t<0 for t in r)for r in self.ports):raise ValueError("actual typed relational carrier")
    @classmethod
    def from_schema(cls,S):return cls(tuple(tuple(p.namespace for p in r.ports)for r in S.routes))
    def check_pattern(self,P):
        if not isinstance(P,Pattern):raise ValueError("actual finite observer pattern")
        for e in P.edges:
            R=self.ports[index(e.route,len(self.ports))]
            if e.alias is not None and len(e.alias)!=len(R):raise ValueError("actual observer alias arity")
            for j,v in e.links:index(j,len(R));index(v,len(P.types))

@dataclass(frozen=True,order=True)
class Sig:
    internal:int
    edges:int
    profiles:tuple # in increasing actual pattern-edge ID order
    def __post_init__(self):
        _uint(self.internal);_uint(self.edges)
        if type(self.profiles)is not tuple or len(self.profiles)!=self.edges.bit_count()or any(type(p)is not tuple or any(type(x)is not int for x in p)or _canon(p)!=p for p in self.profiles):raise ValueError("actual open incidence profile")
    def map(self):return dict(zip(_bits(self.edges),self.profiles))

ZERO=Sig(0,0,())

@dataclass(frozen=True)
class Summary:
    spec:Spec
    patterns:tuple
    live:tuple # sorted (actual boundary handle, fixed namespace)
    banks:tuple # one sorted (Sig,nonzero count/residue) row tuple per pattern
    modulus:object=None
    @property
    def cells(self):
        return len(self.live)*2+sum(1+sum(3+sum(1+len(p)for p in s.profiles)+(c.bit_length()+7)//8 for s,c in b)for b in self.banks)
    @classmethod
    def empty(cls,S,P,live=(),modulus=None):
        P=tuple(P);B=tuple(sorted(live))
        if not isinstance(S,Spec)or any(type(h)is not int or h<0 or type(t)is not int or t<0 for h,t in B)or len({h for h,t in B})!=len(B):raise ValueError("actual empty typed boundary")
        if modulus is not None and(type(modulus)is not int or modulus<2):raise ValueError("actual finite residue carrier")
        for p in P:S.check_pattern(p)
        return cls(S,P,B,tuple(((ZERO,1),)for _ in P),modulus)

class _Rows:
    """Actual temporary row ownership; caller owns immutable result."""
    def __init__(self,R):self.R=R;self.A=Arena(R.L);self.D={}
    @staticmethod
    def cells(s,c):return 3+sum(1+len(p)for p in s.profiles)+(c.bit_length()+7)//8
    def put(self,s,c):
        if not c:return
        a=self.D.get(s,0);v=self.R.add(a,c)
        if not a:
            if v:self.A.add(self.cells(s,v));self.D[s]=v
        elif v:
            d=self.cells(s,v)-self.cells(s,a)
            if d>0:self.A.add(d)
            elif d<0:self.A.drop(-d)
            self.D[s]=v
        else:self.A.drop(self.cells(s,a));del self.D[s]
    def finish(self):return tuple(sorted(self.D.items()))
    def close(self):self.D.clear();self.A.close()

def _valid(P,I,E,profiles):
    if I>>len(P.types)or E>>len(P.edges):return False
    for j,e in enumerate(P.edges):
        if not (E>>j)&1:
            if any((I>>v)&1 for k,v in e.links):return False
        else:
            p=profiles[j]
            if any(((I>>v)&1)!=(p[k]<0)for k,v in e.links):return False
    return True

def _bound_types(S,P,I,E,A,B):
    # Internal variables typed when introduced/sealed. External types are
    # checked at final diagonal; actual edge port types are always fixed.
    for j,p in A.items():
        T=S.ports[P.edges[j].route]
        if len(T)!=len(p):return False
        if any(x>=0 and B.get(x)!=t for t,x in zip(T,p)):return False
    return True

def _check_compatible(A,B):
    if A.spec!=B.spec or A.patterns!=B.patterns or A.live!=B.live or A.modulus!=B.modulus:raise ValueError("actual same typed boundary/observer family")

def _update(M,L,live,fn):
    """Apply positive linear row expansion independently to each actual
    pattern bank. Old state immutable if a resource limit refuses.
    """
    R=Ring(L,M.modulus);banks=[];hold=Arena(L)
    try:
        for P,b in zip(M.patterns,M.banks):
            Q=_Rows(R)
            try:
                for s,c in b:
                    L.charge()
                    for z,w in fn(P,s,c,R):Q.put(z,w)
                hold.add(sum(Q.cells(s,c)for s,c in Q.D.items()));A=Q.finish();banks.append(A)
            finally:Q.close()
        return Summary(M.spec,M.patterns,tuple(sorted(live)),tuple(banks),M.modulus)
    finally:hold.close()

def fresh(M,h,t):
    _uint(h);_uint(t);B=dict(M.live)
    if h in B:raise ValueError("actual fresh boundary handle")
    B[h]=t;return Summary(M.spec,M.patterns,tuple(sorted(B.items())),M.banks,M.modulus)

def append(M,route,ports,copies,L):
    T=M.spec.ports[index(route,len(M.spec.ports))];P0=tuple(ports);B=dict(M.live);_uint(copies)
    if len(T)!=len(P0)or any(type(h)is not int or B.get(h)!=t for h,t in zip(P0,T)):raise ValueError("actual live typed occurrence append")
    if not copies:return M
    def expand(P,s,c,R):
        H=0;A=s.map()
        for i,e in enumerate(P.edges):
            if e.route==route and not(s.edges>>i)&1:
                # Valid old open row already excludes any internal value
                # incident to an OUT edge. All new edge endpoints are live.
                H|=1<<i
        W={0:1};w0=_residue(R,copies)
        for J in _subs(H):
            R.L.charge(1+J.bit_count());n=J.bit_count()
            if n not in W:
                a=1
                for _ in range(n):a=R.mul(a,w0)
                W[n]=a
            E=s.edges|J;Q=tuple(P0 if(J>>i)&1 else A[i]for i in _bits(E))
            yield Sig(s.internal,E,Q),R.mul(c,W[n])
    return _update(M,L,M.live,expand)

def transport(M,mapping,L):
    """Complete arbitrary type-preserving boundary map, including merge.
    Physical occurrence multiplicities preserved, not set dedup."""
    B=dict(M.live);D=dict(mapping)
    if set(D)!=set(B)or any(type(x)is not int or x<0 for x in D.values()):raise ValueError("actual total boundary transport")
    C={}
    for h,t in B.items():
        x=D[h]
        if x in C and C[x]!=t:raise ValueError("actual typed boundary merge")
        C[x]=t
    def expand(P,s,c,R):
        R.L.charge(sum(map(len,s.profiles)));Q=tuple(tuple(D[v]if v>=0 else v for v in p)for p in s.profiles)
        yield Sig(s.internal,s.edges,Q),c
    return _update(M,L,C.items(),expand)

def seal(M,h,L):
    """Forget one live address, retaining its vertex/occurrences as
    sealed interior. All future boundary-only edits have no direct
    access. External occurrences touching h are forced to bind that
    value variable internally; isolated matching variables optional.
    """
    B=dict(M.live)
    if h not in B:raise ValueError("actual live handle")
    t=B.pop(h)
    def expand(P,s,c,R):
        A=s.map();I=s.internal;forced=0;optional=0;links=[[]for _ in P.types];outside=0
        R.L.charge(len(P.types)+sum(len(e.links)for e in P.edges))
        for j,e in enumerate(P.edges):
            if (s.edges>>j)&1:
                p=A[j]
                for k,v in e.links:links[v].append(p[k])
            else:
                for k,v in e.links:outside|=1<<v
        for v,w in enumerate(links):
            if (I>>v)&1:continue
            ok=P.types[v] is None or P.types[v]==t
            if h in w:
                if not ok or (outside>>v)&1 or any(x!=h for x in w):return
                forced|=1<<v
            elif not w and not(outside>>v)&1 and ok:optional|=1<<v
        Q=[]
        for p in s.profiles:
            # New interior alias distinct from all old interior endpoints.
            z=min((x for x in p if x<0),default=0)-1;Q.append(_canon(tuple(z if x==h else x for x in p)))
        Q=tuple(Q)
        for J in _subs(optional):
            R.L.charge();U=I|forced|J
            yield Sig(U,s.edges,Q),c
    return _update(M,L,B.items(),expand)

def drop(M,h,L):
    """Delete live vertex AND all actual owned occurrences touching it,
    even through physical ports unused in the observer pattern."""
    B=dict(M.live)
    if h not in B:raise ValueError("actual live handle")
    del B[h]
    def expand(P,s,c,R):
        R.L.charge(sum(map(len,s.profiles)))
        if not any(h in p for p in s.profiles):yield s,c
    return _update(M,L,B.items(),expand)

@dataclass(frozen=True)
class Test:
    port:int
    kind:int # 0 equals actual live handle, 1 interior, 2 any live, 3 aliases second port, 4 distinct second port
    value:int=0
    def __post_init__(self):
        _uint(self.port);_uint(self.value)
        if type(self.kind)is not int or self.kind not in range(5):raise ValueError("actual edge-profile predicate")
    def match(self,p):
        if self.port>=len(p):return False
        x=p[self.port]
        if self.kind==0:return x==self.value
        if self.kind==1:return x<0
        if self.kind==2:return x>=0
        if self.value>=len(p):return False
        return (x==p[self.value])==(self.kind==3)

@dataclass(frozen=True)
class Rule:
    route:object # actual edge type or None
    tests:tuple
    factor:int
    def __post_init__(self):
        if self.route is not None:_uint(self.route)
        if type(self.tests)is not tuple or any(not isinstance(t,Test)for t in self.tests):raise ValueError("actual profile tests")
        _uint(self.factor)
    def match(self,r,p):return(self.route is None or r==self.route)and all(t.match(p)for t in self.tests)

@dataclass(frozen=True)
class Edit:
    rules:tuple
    default:int=1
    def __post_init__(self):
        if type(self.rules)is not tuple or any(not isinstance(r,Rule)for r in self.rules):raise ValueError("actual ordered profile edit rules")
        _uint(self.default)
    def weight(self,r,p,L):
        for a in self.rules:
            L.charge(1+len(a.tests))
            if a.match(r,p):return a.factor
        return self.default

def edit(M,op,L):
    """Physical occurrence filter/copy depending only on complete visible
    boundary/interior equality profile and route. Edge variables hom map
    independently; scaling one occurrence by k gives k^r choices."""
    if not isinstance(op,Edit):raise ValueError("actual deterministic profile edit")
    def expand(P,s,c,R):
        z=c
        for j,p in zip(_bits(s.edges),s.profiles):
            z=R.mul(z,_residue(R,op.weight(P.edges[j].route,p,R.L)))
            if not z:return
        yield s,z
    return _update(M,L,M.live,expand)

def glue(A,B,L):
    """Disjoint interior/occurrence owners, same live boundary. This
    is graph union with multiplicity, NOT aliasing SAME sealed owner."""
    _check_compatible(A,B);R=Ring(L,A.modulus);banks=[];hold=Arena(L)
    try:
        for x,y in zip(A.banks,B.banks):
            Q=_Rows(R)
            try:
                for a,c in x:
                    U=a.map()
                    for b,d in y:
                        L.charge()
                        if a.internal&b.internal or a.edges&b.edges:continue
                        V=b.map();E=a.edges|b.edges;P=tuple(U[j]if j in U else V[j]for j in _bits(E))
                        Q.put(Sig(a.internal|b.internal,E,P),R.mul(c,d))
                hold.add(sum(Q.cells(s,c)for s,c in Q.D.items()));Z=Q.finish();banks.append(Z)
            finally:Q.close()
        return Summary(A.spec,A.patterns,A.live,tuple(banks),A.modulus)
    finally:hold.close()

def observe(M,which,L,bindings=None):
    """Diagonalize external value-variable incidences at the actual
    observer; all edge variables must be owned by current history.
    bindings maps actual pattern value variable to live handle, not raw
    interior address. Unbound variables sum over their allowed domain."""
    P=M.patterns[index(which,len(M.patterns))];R=Ring(L,M.modulus);B=dict(M.live);D={}if bindings is None else dict(bindings)
    if any(type(v)is not int or not 0<=v<len(P.types)or h not in B for v,h in D.items()):raise ValueError("actual live observer binding")
    E=_mask(len(P.edges));z=0
    for s,c in M.banks[which]:
        if s.edges!=E:continue
        L.charge(1+len(P.types)+sum(len(e.links)for e in P.edges))
        if any(e.alias is not None and _alias(p)!=e.alias for e,p in zip(P.edges,s.profiles)):continue
        V={};ok=True
        for e,p in zip(P.edges,s.profiles):
            for j,v in e.links:
                if(s.internal>>v)&1:continue
                h=p[j]
                if h<0 or(v in V and V[v]!=h):ok=False;break
                V[v]=h
            if not ok:break
        if not ok:continue
        w=c
        for v,t in enumerate(P.types):
            if(s.internal>>v)&1:
                if v in D:ok=False;break
                continue
            h=V.get(v,D.get(v))
            if h is not None:
                if(v in D and D[v]!=h)or(t is not None and B[h]!=t):ok=False;break
            else:w=R.mul(w,_residue(R,sum(1 for u,a in B.items()if t is None or a==t)))
        if ok:z=R.add(z,w)
    return z

def dimension_bound(S,P,b):
    """Dense profile-cell upper for fixed finite boundary cardinality b.
    Actual sparse rows often far fewer; this is not a physical RSS quote."""
    _uint(b);d=1<<len(P.types)
    for e in P.edges:
        a=len(S.ports[e.route]);d*=1+(b+a)**a
    return d

# Direct general weighted graph state (actual interior identities retained).
@dataclass(frozen=True)
class Graph:
    spec:Spec
    vertices:tuple # sorted (actual internal vertex ID, namespace)
    live:tuple # sorted public boundary handle -> actual vertex ID
    edges:tuple # ((route,ordered actual vertex IDs),multiplicity)
    next_id:int
    @classmethod
    def empty(cls,S):return cls(S,(),(),(),0)
    @property
    def live_types(self):
        D=dict(self.vertices);return tuple((h,D[v])for h,v in self.live)
    @property
    def cells(self):
        return 2*len(self.vertices)+2*len(self.live)+sum(2+len(p)+(c.bit_length()+7)//8 for (j,p),c in self.edges)
    def _new(self,V,B,E,n=None):
        return Graph(self.spec,tuple(sorted(V.items())),tuple(sorted(B.items())),tuple(sorted((k,c)for k,c in E.items()if c)),self.next_id if n is None else n)
    def fresh(self,h,t):
        _uint(h);_uint(t);V=dict(self.vertices);B=dict(self.live)
        if h in B:raise ValueError("actual fresh public address")
        v=self.next_id;V[v]=t;B[h]=v
        return self._new(V,B,dict(self.edges),v+1)
    def append(self,route,ports,copies,L):
        T=self.spec.ports[index(route,len(self.spec.ports))];P=tuple(ports);V=dict(self.vertices);B=dict(self.live);_uint(copies)
        if len(P)!=len(T)or any(h not in B or V[B[h]]!=t for h,t in zip(P,T)):raise ValueError("actual typed live edge append")
        E=dict(self.edges);k=route,tuple(B[h]for h in P);E[k]=Ring(L).add(E.get(k,0),copies)
        return self._new(V,B,E)
    def transport(self,mapping,L):
        V=dict(self.vertices);B=dict(self.live);D=dict(mapping)
        if set(D)!=set(B)or any(type(h)is not int or h<0 for h in D.values()):raise ValueError("actual complete boundary map")
        C={};F={}
        for h,v in B.items():
            k=D[h];w=C.get(k)
            if w is None:C[k]=v;w=v
            if V[w]!=V[v]:raise ValueError("actual typed merge")
            F[v]=w
        for v,w in F.items():
            if v!=w:del V[v]
        E={};R=Ring(L)
        for (r,p),c in self.edges:
            k=r,tuple(F.get(v,v)for v in p);E[k]=R.add(E.get(k,0),c)
        return self._new(V,C,E)
    def seal(self,h):
        B=dict(self.live)
        if h not in B:raise ValueError("actual live address")
        del B[h];return self._new(dict(self.vertices),B,dict(self.edges))
    def drop(self,h):
        B=dict(self.live);V=dict(self.vertices)
        if h not in B:raise ValueError("actual live address")
        v=B.pop(h);del V[v];E={k:c for k,c in self.edges if v not in k[1]}
        return self._new(V,B,E)
    def edit(self,op,L):
        if not isinstance(op,Edit):raise ValueError("actual occurrence edit")
        B=dict(self.live);D={v:h for h,v in B.items()};E={};R=Ring(L)
        for (r,p),c in self.edges:
            A={};q=tuple(D[v]if v in D else A.setdefault(v,-1-len(A))for v in p)
            z=R.mul(c,op.weight(r,q,L))
            if z:E[r,p]=z
        return self._new(dict(self.vertices),B,E)
    def observe(self,P,L,bindings=None,modulus=None):
        self.spec.check_pattern(P);R=Ring(L,modulus);V=dict(self.vertices);B=dict(self.live);D={}if bindings is None else dict(bindings)
        if any(type(v)is not int or not 0<=v<len(P.types)or h not in B for v,h in D.items()):raise ValueError("actual graph live binding")
        D={v:B[h]for v,h in D.items()};F=[];X=None;incident=set()
        try:
            for e in P.edges:
                S=tuple(sorted({v for j,v in e.links}));incident.update(S);Q=_factor(S,L);F.append(Q)
                for (r,p),c in self.edges:
                    L.charge(1+len(e.links))
                    if r!=e.route or(e.alias is not None and _alias(p)!=e.alias):continue
                    A={};ok=True
                    for j,v in e.links:
                        w=p[j];t=P.types[v]
                        if(v in D and D[v]!=w)or(t is not None and V[w]!=t)or(v in A and A[v]!=w):ok=False;break
                        A[v]=w
                    if ok:_insert(Q,tuple(A[v]for v in S),_residue(R,c),R)
            for i,t in enumerate(P.types):
                if i in incident:continue
                Q=_factor((i,),L);F.append(Q)
                for v,a in V.items():
                    L.charge()
                    if(t is None or a==t)and(i not in D or D[i]==v):_insert(Q,(v,),1,R)
            X=_join(F,(),R);return X.rows.get((),0)
        finally:
            if X is not None:X.close()
            for x in F:x.close()
    def compile(self,patterns,L,modulus=None):
        """Exact general migration: expose all actual vertices temporarily,
        append all weighted occurrences, then seal actual old interior and
        rename the surviving boundary. May refuse; original direct graph
        remains valid. Never claims a cheap compile for unbounded graph."""
        M=Summary.empty(self.spec,patterns,self.vertices,modulus)
        for (r,p),c in self.edges:M=append(M,r,p,c,L)
        D={v:h for h,v in self.live}
        for v,t in self.vertices:
            if v not in D:M=seal(M,v,L)
        return transport(M,D,L)

