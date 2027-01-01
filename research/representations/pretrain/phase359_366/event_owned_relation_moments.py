"""Exact event-owned positive relational occurrence moments.

Each observed completed event may have a finite latent lossless parse
path. A candidate actual edge occurrence carries ordered typed values
(identity keys and render donor ports are distinct actual ports) and a
finite set of event-local predicates required for that occurrence.

Independent OWNER event draws conditional on actual observed source
and fixed causal deterministic provider permit exact query moments:
group every selected edge occurrence by actual owner, take its joint
required-predicate probability, multiply only across distinct
independent owners. Repeated same occurrence indicator is idempotent;
physical occurrence multiplicity still multiplies for each edge var.

Normalized ratio of EXPECTED complete witness counts is a distinct
proper size-biased witness law, NOT E[hit/world-total] latent posterior.
No gold entity assumption, no independent marginals inside same event,
no source data or parser implementation.
"""
from dataclasses import dataclass
from collections import defaultdict
from itertools import product
from fractions import Fraction as F
from causal_native_package import index
from rooted_pattern_contract import Pattern
from persistent_incidence_memory import Spec
from latent_relation_memory import Pattern as JoinPattern,join
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

@dataclass(frozen=True)
class Value:
    sort:int
    key:object # actual opaque typed subspan identity or donor address
    def __post_init__(self):
        if type(self.sort)is not int or self.sort<0 or not(type(self.key)is bytes or type(self.key)is int and self.key>=0):raise ValueError("actual typed opaque relation port")
    @property
    def cells(self):return 1+(len(self.key)if type(self.key)is bytes else max(1,(self.key.bit_length()+63)//64))

@dataclass(frozen=True)
class Occurrence:
    owner:object # actual independent completed parse event/group, None deterministic
    route:int
    ports:tuple
    required:frozenset # actual owner-local predicates jointly required
    coefficient:object=1 # actual positive occurrence multiplicity/ticket
    def __post_init__(self):
        if type(self.route)is not int or self.route<0 or type(self.ports)is not tuple or any(not isinstance(v,Value)for v in self.ports)or type(self.required)is not frozenset or self.owner is None and self.required:raise ValueError("actual typed parse-owned occurrence")
        if type(self.coefficient)is not int and not isinstance(self.coefficient,F)or self.coefficient<=0:raise ValueError("actual positive occurrence coefficient")
        hash(self.owner)

def _alias(A):
    D={};return tuple(D.setdefault(v,len(D))for v in A)

class Graph:
    """Complete actual candidate prior relation occurrence support.
    Domain of values is explicitly deterministic (all declared public
    values). Parse-dependent membership, if needed, must be an
    explicit unary occurrence factor, not implicit isolated variable
    existence. Only actual observed completed events inserted.
    """
    def __init__(self,S,L,*,owner_certified=False,indexed=True):
        if not isinstance(S,Spec)or owner_certified is not True or type(indexed)is not bool:raise ValueError("actual complete owner independence and candidate graph contract")
        self.S=S;self.L=L;self.H=Arena(L);self.I=Arena(L);self.edges=[];self.routes=defaultdict(list);self.postings=defaultdict(list);self.values=set();self.domains=defaultdict(list);self.indexed=indexed;self.valid=True
    def add_value(self,v):
        if not isinstance(v,Value):raise ValueError("actual typed fixed public value domain")
        if v not in self.values:self.H.add(2+v.cells);self.values.add(v);self.domains[v.sort].append(v)
    def shed(self):
        self.postings.clear();self.I.close();self.indexed=False
    def add(self,e):
        if not self.valid or not isinstance(e,Occurrence)or tuple(v.sort for v in e.ports)!=self.S.ports[index(e.route,len(self.S.ports))]:raise ValueError("actual prior typed occurrence append")
        try:
            j=len(self.edges);self.H.add(3+len(e.ports)+len(e.required));self.edges.append(e);self.routes[e.route].append(j)
            for v in e.ports:self.add_value(v)
            if self.indexed:
                try:
                    for i,v in enumerate(e.ports):
                        k=e.route,i,v
                        if k not in self.postings:self.I.add(3)
                        self.I.add(1);self.postings[k].append(j)
                except Refused:self.shed()
        except BaseException:self.valid=False;raise
    def close(self):
        self.valid=False;self.edges.clear();self.routes.clear();self.postings.clear();self.values.clear();self.domains.clear();self.I.close();self.H.close()
    def candidates(self,e,B):
        Q=self.routes.get(e.route,())
        if self.indexed:
            for j,v in e.links:
                if v in B:
                    R=self.postings.get((e.route,j,B[v]),())
                    if len(R)<len(Q):Q=R
        return Q
    def match(self,P,e,j,B):
        x=self.edges[j]
        if e.alias is not None and _alias(x.ports)!=e.alias:return None
        D=dict(B)
        for i,v in e.links:
            z=x.ports[i];t=P.types[v]
            if t is not None and z.sort!=t or v in D and D[v]!=z:return None
            D[v]=z
        return D
    def isolated(self,P,incident,B):
        J=tuple(v for v in range(len(P.types))if v not in incident and v not in B)
        D=tuple(tuple(self.values)if P.types[v] is None else self.domains.get(P.types[v],())for v in J)
        if any(v in B and B[v]not in self.values for v in range(len(P.types))if v not in incident):return
        for X in product(*D):
            self.L.charge(1+len(X));Q=dict(B);Q.update(zip(J,X));yield Q

class Moments:
    """Actual per-owner exact or directed joint probability oracle.
    joint(owner, frozenset(required)) returns Fraction/int or
    nonnegative directed pair. Owner must not redraw repeated arc or
    mix across shared latent parameter draws without grouping them.
    Cache uses actual owner+predicate set, never source label guesses.
    """
    def __init__(self,A,joint):
        self.A=A;self.L=A.L;self.joint=joint;self.H=Arena(self.L);self.D={};self.cached=True
    def get(self,o,P):
        if not P:return self.A.one
        key=o,P;z=self.D.get(key)
        if z is not None:return z
        q=self.joint(o,P);z=self.A.bound(*q)if type(q)is tuple else self.A.number(q)
        if not 0<=z[0]<=z[1]<=1:raise ValueError("actual directed joint occurrence probability")
        if self.cached:
            try:self.H.add(3+len(P));self.D[key]=z
            except Refused:self.H.close();self.D.clear();self.cached=False
        return z
    def weight(self,C,D):
        A=self.A
        for o,P in D.items():
            C=A.mul(C,self.get(o,P))
            if not C[1]:break
        return C
    def close(self):self.D.clear();self.H.close()

def _bound(G,P,bindings):
    G.S.check_pattern(P)
    if isinstance(bindings,dict):B=dict(bindings)
    else:
        X=tuple(bindings);B=dict(X)
        if len(B)!=len(X):raise ValueError("actual unique pattern variable bindings")
    for v,w in B.items():
        t=P.types[index(v,len(P.types))]
        if not isinstance(w,Value)or t is not None and w.sort!=t:raise ValueError("actual typed prior binding")
    return B

def _monomials(G,P,edges,roots,B,A,M=None,*,isolated=False):
    """Actual complete symbolic monomial stream (roots, coefficient,
    owner-required predicate map). Optional fixed-law M prunes actual
    upper-zero moment support; M=None preserves all candidate rows for
    support-changing parameter proposals on the SAME declared graph.
    """
    L=G.L;E=tuple(edges);incident={v for i in E for j,v in P.edges[i].links};H=Arena(L)
    try:
        L.charge(sum(1+len(G.routes.get(P.edges[i].route,()))for i in E))
        extent=1+len(P.types)+sum(max((len(G.edges[j].required)for j in G.routes.get(P.edges[i].route,())),default=0)for i in E)
        H.add((len(E)+1)*extent)
        def expand(S):
            J,D,R,c=S
            i=min(J,key=lambda i:(len(G.candidates(P.edges[i],D)),i));Q=tuple(j for j in J if j!=i);e=P.edges[i]
            for j in G.candidates(e,D):
                L.charge(1+len(e.links));F0=G.match(P,e,j,D)
                if F0 is None:continue
                x=G.edges[j];K=R
                if x.required:
                    K=dict(R);u=K.get(x.owner,frozenset())|x.required;K[x.owner]=u
                    # Same-owner support conflict exact zero; optional
                    # cache may be shed without changing law.
                    if M is not None and not M.get(x.owner,u)[1]:continue
                yield Q,F0,K,A.mul(c,A.number(x.coefficient))
        S=[iter(((E,B,{},A.one),))]
        while S:
            try:J,D,R,c=next(S[-1])
            except StopIteration:S.pop();continue
            if J:S.append(expand((J,D,R,c)));continue
            if isolated:
                for Q in G.isolated(P,incident,D):yield tuple(Q[v]for v in roots),c,R
            else:yield tuple(D[v]for v in roots),c,R
    except RecursionError as e:raise Refused("actual direct joint moment query stack")from e
    finally:H.close()

def _direct(G,P,edges,roots,B,A,M,*,isolated=False):
    Q=_monomials(G,P,edges,roots,B,A,M,isolated=isolated)
    try:
        for X,c,R in Q:
            w=M.weight(c,R)
            if w[1]:yield X,w
    finally:Q.close()

def monomials(G,P,bindings,A):
    """Complete actual primitive owner dependency rows, no moment prune.
    Output coefficient directed interval, map owner->frozenset(required).
    Each yielded map is immutable by convention and remains unchanged.
    """
    if not G.valid or A.L is not G.L:raise ValueError("actual same weighted symbolic graph")
    B=_bound(G,P,bindings);Q=_monomials(G,P,tuple(range(len(P.edges))),P.roots,B,A,isolated=True)
    try:yield from Q
    finally:Q.close()

def _components(G,P,B):
    """Possible same-owner edge interactions. Overapproximation
    merges too much safely; never splits an actual shared owner.
    Deterministic requirements need no owner interaction.
    """
    n=len(P.edges);Q=list(range(n));D={};L=G.L;A=Arena(L)
    try:
        A.add(n)
        def find(i):
            while Q[i]!=i:Q[i]=Q[Q[i]];i=Q[i]
            return i
        def union(a,b):
            a,b=find(a),find(b)
            if a!=b:Q[max(a,b)]=min(a,b)
        for i,e in enumerate(P.edges):
            for j in G.candidates(e,B):
                L.charge()
                x=G.edges[j]
                if not x.required:continue
                k=D.get(x.owner)
                if k is None:A.add(2);D[x.owner]=i
                else:union(i,k)
        H=defaultdict(list)
        for i in range(n):H[find(i)].append(i)
        return tuple(tuple(x)for x in H.values())
    finally:A.close()

def _add(D,k,w,A,H):
    if not w[1]:return
    if k in D:D[k]=A.add(D[k],w)
    else:H.add(3+len(k));D[k]=w

def _factorized(G,P,C,B,A,M):
    # Independent owner components share actual value-variable
    # boundary assignments, not latent random draws.
    L=G.L;H=Arena(L);V=[{v for i in J for j,v in P.edges[i].links}for J in C];N=defaultdict(int);D=[];S=[]
    try:
        for u in V:
            for v in u:N[v]+=1
        for J,u in zip(C,V):
            R=tuple(sorted(v for v in u if N[v]>1 or v in P.roots));Q={};S.append(R)
            for k,w in _direct(G,P,J,R,B,A,M):_add(Q,k,w,A,H)
            D.append(Q)
        Q=tuple(JoinPattern(i,R)for i,R in enumerate(S));J=join(tuple(D),Q,L,initial=B)
        incident=set().union(*V)if V else set()
        try:
            for F0 in J:
                w=A.one
                for R,U in zip(S,D):w=A.mul(w,U[tuple(F0[v]for v in R)])
                if not w[1]:continue
                for F1 in G.isolated(P,incident,F0):yield tuple(F1[v]for v in P.roots),w
        finally:J.close()
    finally:H.close()

def rows(G,P,bindings,A,joint,*,mode="auto"):
    """Exact streamed positive root-weight contributions (duplicates
    ADD). Optional owner-component factorization; ordinary query uses
    actual support geometry and retained capacity, general direct
    fallback. On optional factorization failure AFTER published
    results, propagate refusal rather than duplicate contributions.
    """
    if not G.valid or A.L is not G.L or not isinstance(P,Pattern)or mode not in("auto","direct"):raise ValueError("actual same weighted relational query contract")
    B=_bound(G,P,bindings);M=Moments(A,joint);L=G.L;published=False
    try:
        C=()
        if mode=="auto":
            try:C=_components(G,P,B)
            except Refused:C=()
        if len(C)>1:
            cap=max(0,L.cells-L.live);quote=0;work=0;join_bound=1
            V=[{v for i in J for j,v in P.edges[i].links}for J in C];cnt=defaultdict(int)
            for u in V:
                for v in u:cnt[v]+=1
            # Saturate quotes at actual named/work budgets. This is
            # logical conservative geometry, not wall prediction.
            wcap=max(0,L.work-L.used)+1
            def mul(x,y,c):return 0 if not x or not y else c if x>c//y else x*y
            direct=1
            for e in P.edges:direct=mul(direct,len(G.candidates(e,B)),wcap)
            for J,u in zip(C,V):
                n=1
                for i in J:n=mul(n,len(G.candidates(P.edges[i],B)),wcap)
                R=tuple(v for v in u if cnt[v]>1 or v in P.roots);k=1
                for v in R:k=mul(k,1 if v in B else len(G.values)if P.types[v] is None else len(G.domains.get(P.types[v],())),cap+1)
                k=min(k,n);quote=min(cap+1,quote+k*(3+len(R)));work=min(wcap,work+n);join_bound=mul(join_bound,k,wcap)
            work=min(wcap,work+join_bound)
            if quote<=cap and work<=direct:
                Q=_factorized(G,P,C,B,A,M)
                try:
                    for x in Q:published=True;yield x
                    return
                except Refused:
                    if published:raise
                finally:Q.close()
        yield from _direct(G,P,tuple(range(len(P.edges))),P.roots,B,A,M,isolated=True)
    finally:M.close()

def tensor(G,P,bindings,A,joint,*,mode="auto"):
    D={};H=Arena(G.L);Q=rows(G,P,bindings,A,joint,mode=mode)
    try:
        for k,w in Q:_add(D,k,w,A,H)
        return D
    finally:Q.close();H.close()

@dataclass(frozen=True)
class Result:
    old:tuple # coefficient of actual proper old law
    hit:tuple # added literal target probability
    total:tuple # expected complete prior witness weight
    target_weight:tuple
    unique:object # actual unique identity tuple or None
    status:str # unique,ambiguous,absent,unresolved (absent also inactive at rate0)

def target(G,P,bindings,A,joint,word,renderer,render_ports,identity_ports,rate,*,allowed=None,mode="auto"):
    """Actual deterministic weighted witness law at known complete
    observation. The complete prior renderer and expected witness
    denominator formed without target filtering. Renderer takes
    ORDERED actual raw donor ports, identity query ports separate.
    Unique binding determined only by proven positive support; a
    directed unresolved support is never interpreted as ambiguity.
    """
    a=F(rate)
    if not 0<=a<1 or type(word)is not bytes:raise ValueError("actual strict old reserve mixture")
    if allowed is not None and not allowed(word):raise ValueError("actual observed supported stopped word")
    if not a:return Result(A.one,A.zero,A.zero,A.zero,None,"absent")
    O=tuple(index(i,len(P.roots))for i in render_ports);I=tuple(index(i,len(P.roots))for i in identity_ports);D=A.zero;H=A.zero;known=set();possible=set();Q=rows(G,P,bindings,A,joint,mode=mode);L=G.L;R=Arena(L)
    try:
        for X,w in Q:
            V=renderer(tuple(X[i]for i in O))
            if V is None:continue
            for y,q in V:
                if type(y)is not bytes or type(q)is not int and not isinstance(q,F)or q<=0:raise ValueError("actual finite prior renderer path")
                if allowed is not None and not allowed(y):continue
                z=A.mul(w,A.number(q));D=A.add(D,z)
                if y!=word:continue
                H=A.add(H,z);k=tuple(X[i]for i in I)
                if z[1] and k not in possible:R.add(1+len(k));possible.add(k)
                if z[0] and k not in known:R.add(1+len(k));known.add(k)
        if not D[1]:return Result(A.one,A.zero,D,H,None,"absent")
        if not D[0]:raise Refused("actual positive expected witness normalizer unresolved")
        h=A.mul(A.number(a),A.div(H,D));old=A.number(1-a);u=None
        if not possible:status="absent"
        elif len(known)>=2:status="ambiguous"
        elif len(possible)==1 and known:u=next(iter(known));status="unique"
        else:status="unresolved"
        return Result(old,h,D,H,u,status)
    finally:Q.close();R.close()

