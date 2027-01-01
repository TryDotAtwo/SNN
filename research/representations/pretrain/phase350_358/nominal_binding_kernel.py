"""Nominal relational binding instruments over actual PGM operations.

Public raw address anchors are fixed and disjoint from private entity
sorts. A physical operator receives arbitrary typed actual relational
witness arguments; finite row depends on their equality orbit and
declared finite semantic probes, never numeric internal atom IDs.
Fresh entity allocation is an alpha-bound action, not a probability
over infinitely many concrete names. Existing PGM graph effects and
arbitrary complete direct execution remain the semantic authority.

A launch selects one compatible live argument tuple with exact
normalized multiplicity/support weight, then a proper tied effect
row. No available witness is explicit identity. Optional deterministic
all-binding positive set insertion/closure uses same anonymous joins,
not a supplied ontology. A private atom may bind many distinct public
addresses, which are never erroneously merged.
"""
from dataclasses import dataclass
from itertools import product,permutations
from collections import defaultdict
from fractions import Fraction as F
from math import factorial
from causal_native_package import u,Reader as Code,index
from persistent_graph_program import Program
from persistent_incidence_memory import Graph,Spec
from rooted_pattern_contract import Ring
from latent_stack_language import Tickets
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

def uint(x):
    if type(x)is not int or x<0:raise ValueError("actual finite declared ID")
    return x

def alias(A):
    D={};return tuple(D.setdefault(x,len(D))for x in A)

@dataclass(frozen=True)
class World:
    graph:Graph
    anchors:tuple # sorted ((actual public namespace,raw bytes),live handle)
    @classmethod
    def empty(cls,P):return cls(Graph.empty(P.spec),())
    @property
    def cells(self):return self.graph.cells+sum(3+len(w)for (t,w),h in self.anchors)+1
    def ensure(self,keys,L):
        """Actual observed public names only. No hidden name guessed.
        Distinct keys never coalesce. Owner immutable state returned."""
        G=self.graph;D=dict(self.anchors);A=[];H=Arena(L)
        try:
            H.add(sum(3+len(w)for (t,w),h in self.anchors))
            for k in keys:
                t,w=k
                if type(t)is not int or t<0 or type(w)is not bytes:raise ValueError("actual observed typed public anchor")
                L.charge(1+len(w));h=D.get(k)
                if h is None:
                    H0=max((h for h,v in G.live),default=-1)+1;h=max(G.next_id,H0)
                    Q=G.fresh(h,t);H.add(Q.cells+3+len(w))
                    if G is not self.graph:H.drop(G.cells)
                    G=Q;D[k]=h
                A.append(h)
            return World(G,tuple(sorted(D.items()))),tuple(A)
        finally:H.close()

def check_public(P,sorts):
    """Static whole-operation protection. PGM merge/drop/seal never
    affects a raw anchor; only private entity names can be freshly
    allocated/rewritten as identities. Edges may attach arbitrary
    cross-sort bindings. PGM rewrite edits occurrences, not vertices."""
    if not isinstance(P,Program)or P.modulus is not None or type(sorts)is not tuple or sorts!=tuple(sorted(set(sorts)))or any(type(t)is not int or t<0 for t in sorts):raise ValueError("actual exact-count nominal graph schema")
    S=set(sorts)
    for T in P.templates:
        V=T.arg_types
        for s in T.steps:
            if s.tag==0 and s.args[0]in S or s.tag in(2,3,4)and any(V[j]in S for j in s.refs):raise ValueError("public address identity cannot be allocated/merged/retired by a private effect")
            V=s.check(P,V)
    return P

def canonical(W,L,records):
    """Exact private-name alpha quotient if admitted, full concrete
    graph fallback otherwise. Preserve actual fixed raw anchor labels,
    live/sealed status, typed ordered incidence and multiplicities.
    No future operation may observe a private numeric vertex/handle
    ordinal; actual chosen predicate/effect language meets this.
    """
    if type(records)is not int or records<0:raise ValueError("actual nominal canonicalization record cap")
    if not records:return W,"concrete"
    G=W.graph;H=Arena(L)
    try:
        V=dict(G.vertices);B=dict(G.live);K={B[h]:k for k,h in W.anchors};live=set(B.values());H.add(4*len(V)+sum(1+len(p)for (r,p),c in G.edges))
        # Canonical color labels based on perfectly invariant signatures.
        def colors(D):
            A={x:i for i,x in enumerate(sorted(set(D.values())))}
            return {v:A[x]for v,x in D.items()}
        C=colors({v:(t,int(v in live),int(v in K),K[v][0]if v in K else 0,K[v][1]if v in K else b"")for v,t in V.items()})
        while True:
            D={v:[]for v in V}
            for (r,p),n in G.edges:
                L.charge(1+len(p));x=(r,n,tuple(C[v]for v in p),alias(p))
                for j,v in enumerate(p):D[v].append((j,x))
            Q=colors({v:(C[v],tuple(sorted(D[v])))for v in V})
            if len(set(Q.values()))==len(set(C.values())):C=Q;break
            C=Q
        D=defaultdict(list)
        for v,c in C.items():D[c].append(v)
        A=tuple(tuple(sorted(D[c]))for c in sorted(D));q=1
        for a in A:
            # Compute admission without allocating factorial-size lists.
            for j in range(2,len(a)+1):
                if q>records//j:return W,"concrete"
                q*=j
        # Stream exact Cartesian product of within-color permutations.
        # itertools.product would retain all factorial alternatives.
        off=[];n=0
        for a in A:off.append(n);n+=len(a)
        M={};best=None;S=[]
        if A:S=[iter(permutations(A[0]))]
        def candidate():
            L.charge(1+len(V)+sum(1+len(p)for (r,p),c in G.edges))
            v=tuple(sorted((M[x],t)for x,t in G.vertices));b=tuple(sorted((M[x],M[x])for x in live))
            e=tuple(sorted(((r,tuple(M[x]for x in p)),c)for (r,p),c in G.edges));k=tuple((a,M[B[h]])for a,h in W.anchors)
            return v,b,e,k
        if not A:best=((),(),(),())
        while S:
            j=len(S)-1
            try:p=next(S[-1])
            except StopIteration:S.pop();continue
            for i,x in enumerate(p):M[x]=off[j]+i
            if j+1==len(A):
                z=candidate()
                if best is None or z<best:best=z
            else:S.append(iter(permutations(A[j+1])))
        v,b,e,k=best
        return World(Graph(G.spec,v,b,e,len(v)),k),"alpha"
    except Refused:return W,"concrete"
    finally:H.close()

@dataclass(frozen=True)
class Ref:
    kind:int # 0 external actual argument; 1 anonymous pattern variable
    index:int
    def __post_init__(self):
        if self.kind not in(0,1):raise ValueError("actual nominal witness output reference")
        uint(self.index)
    def wire(self):return u(2*self.index+self.kind)
    @classmethod
    def read(cls,R):
        z=R.uint();return cls(z&1,z>>1)

def _bindings(P,types,B):
    if type(B)is not tuple or tuple(sorted(set(B)))!=B:raise ValueError("actual canonical pattern binding pairs")
    D={}
    for v,j in B:
        t=P.types[index(v,len(P.types))];q=types[index(j,len(types))]
        if t is not None and t!=q or v in D and D[v]!=q:raise ValueError("actual typed alias binding")
        D[v]=q
    return D

def _bound(B,args):
    D={}
    for v,j in B:
        h=args[j]
        if v in D and D[v]!=h:return None
        D[v]=h
    return D

def _bw(B):return u(len(B))+b"".join(u(v)+u(j)for v,j in B)
def _br(R):return tuple((R.uint(),R.uint())for _ in range(R.uint()))

@dataclass(frozen=True)
class Selector:
    pattern:object # None direct; actual PGM pattern ID otherwise
    bindings:tuple
    outputs:tuple # ordered Ref, repeated variable is true alias
    multiplicity:bool=True
    def __post_init__(self):
        if self.pattern is not None:uint(self.pattern)
        if type(self.outputs)is not tuple or any(not isinstance(r,Ref)for r in self.outputs)or type(self.multiplicity)is not bool or type(self.bindings)is not tuple:raise ValueError("actual nominal selector")
        if self.pattern is None and(self.bindings or any(r.kind for r in self.outputs)):raise ValueError("actual direct nominal arguments")
    def check(self,P,external,output):
        if len(output)!=len(self.outputs):raise ValueError("actual selector typed effect arity")
        Q=None if self.pattern is None else P.patterns[index(self.pattern,len(P.patterns))]
        D={}if Q is None else _bindings(Q,external,self.bindings)
        for r,t in zip(self.outputs,output):
            if not r.kind:
                if external[index(r.index,len(external))]!=t:raise ValueError("actual external nominal argument type")
            else:
                x=Q.types[index(r.index,len(Q.types))]
                if(x is not None and x!=t)or(r.index in D and D[r.index]!=t):raise ValueError("actual output variable type")
                D[r.index]=t
    def wire(self):return u(0 if self.pattern is None else self.pattern+1)+_bw(self.bindings)+u(len(self.outputs))+b"".join(r.wire()for r in self.outputs)+bytes((int(self.multiplicity),))
    @classmethod
    def read(cls,R):
        p=R.uint();B=_br(R);O=tuple(Ref.read(R)for _ in range(R.uint()));m=R.raw(1)[0]
        if m not in(0,1):raise ValueError("actual selector weight mode")
        return cls(p-1 if p else None,B,O,bool(m))
    def witnesses(self,P,W,args,types,L):
        """General exact arbitrary-arity projection by actual live
        root assignments and complete owner homomorphism counts.
        Distinct root tuples, actual nuisance assignments summed, no
        injectivity beyond declared Pattern constraints. Optional
        efficient factorized selector may compute identical law.
        """
        if self.pattern is None:
            yield tuple(args[r.index]for r in self.outputs),1;return
        Q=P.patterns[self.pattern];B=_bound(self.bindings,args)
        if B is None:return
        values=dict(W.graph.live_types);T={r.index:t for r,t in zip(self.outputs,types)if r.kind};J=tuple(sorted(v for v in T if v not in B));D=defaultdict(list);H=Arena(L)
        try:
            for h,t in values.items():
                L.charge();D[t].append(h);H.add(1)
            if any(v in B and values.get(B[v])!=t for v,t in T.items()):return
            for X in product(*(D[T[v]]for v in J)):
                L.charge(1+len(X));C=dict(B);C.update(zip(J,X));n=P.observe(W.graph,self.pattern,L,C)
                if n:
                    A=tuple(C[r.index]if r.kind else args[r.index]for r in self.outputs)
                    yield A,n if self.multiplicity else 1
        finally:H.close()

@dataclass(frozen=True)
class Probe:
    pattern:int
    bindings:tuple
    mode:int # 0 saturation; 1 residue
    limit:int
    def __post_init__(self):
        uint(self.pattern);uint(self.limit)
        if self.mode not in(0,1)or self.limit<(2 if self.mode else 1):raise ValueError("actual finite semantic role probe")
    def check(self,P,types):_bindings(P.patterns[index(self.pattern,len(P.patterns))],types,self.bindings)
    @property
    def size(self):return self.limit if self.mode else self.limit+1
    def value(self,P,W,args,L):
        Q=_bound(self.bindings,args);n=0 if Q is None else P.observe(W.graph,self.pattern,L,Q)
        return n%self.limit if self.mode else min(n,self.limit)
    def wire(self):return u(self.pattern)+_bw(self.bindings)+bytes((self.mode,))+u(self.limit)
    @classmethod
    def read(cls,R):return cls(R.uint(),_br(R),R.raw(1)[0],R.uint())

@dataclass(frozen=True)
class Kernel:
    types:tuple
    templates:tuple # outcome0 identity, j+1 actual template ID
    probes:tuple
    default:Tickets
    rows:tuple=() # ((typed equality pattern, finite probes),Tickets)
    def __post_init__(self):
        if type(self.types)is not tuple or type(self.templates)is not tuple or type(self.probes)is not tuple or not isinstance(self.default,Tickets)or type(self.rows)is not tuple or any(not isinstance(q,Probe)for q in self.probes):raise ValueError("actual shared nominal operation")
        [uint(x)for x in self.types+self.templates];self.default.check(len(self.templates)+1)
        if tuple(sorted(k for k,r in self.rows))!=tuple(k for k,r in self.rows)or len({k for k,r in self.rows})!=len(self.rows):raise ValueError("actual unique orbit row bank")
        for (a,b),r in self.rows:
            if type(a)is not tuple or len(a)!=len(self.types)or alias(a)!=a or type(b)is not tuple or len(b)!=len(self.probes)or any(type(x)is not int or not 0<=x<q.size for x,q in zip(b,self.probes))or not isinstance(r,Tickets):raise ValueError("actual finite alias/semantic orbit row")
            if any(a[i]==a[j]and self.types[i]!=self.types[j]for i in range(len(a))for j in range(i)):raise ValueError("actual typed orbit cannot alias across sorts")
            r.check(len(self.templates)+1)
    def check(self,P):
        for j in self.templates:
            if P.templates[index(j,len(P.templates))].arg_types!=self.types:raise ValueError("actual same signature reusable effect alternative")
        for q in self.probes:q.check(P,self.types)
    def context(self,P,W,args,L):
        if len(args)!=len(self.types):raise ValueError("actual nominal operation argument extent")
        return alias(args),tuple(p.value(P,W,args,L)for p in self.probes)
    def selected(self,P,W,args,L):
        k=self.context(P,W,args,L)
        # Physical row ID -1 or original override index, not current
        # numeric equality. Equal ticket values may remain untied.
        L.charge(1+len(self.rows))
        for j,(x,r)in enumerate(self.rows):
            if x==k:return j,r
        return -1,self.default
    def wire(self):
        return u(len(self.types))+b"".join(map(u,self.types))+u(len(self.templates))+b"".join(map(u,self.templates))+u(len(self.probes))+b"".join(q.wire()for q in self.probes)+self.default.wire()+u(len(self.rows))+b"".join(b"".join(map(u,a+b))+r.wire()for (a,b),r in self.rows)
    @classmethod
    def read(cls,R):
        T=tuple(R.uint()for _ in range(R.uint()));O=tuple(R.uint()for _ in range(R.uint()));P=tuple(Probe.read(R)for _ in range(R.uint()));d=Tickets.read(R)
        A=tuple(((tuple(R.uint()for _ in T),tuple(R.uint()for _ in P)),Tickets.read(R))for _ in range(R.uint()))
        return cls(T,O,P,d,A)

@dataclass(frozen=True)
class Launch:
    selector:Selector
    kernel:int
    mode:int=0 # 0 proper one witness; 1 simultaneous set insert; 2 positive closure
    empty:object=None # optional proper external-argument kernel on no witness
    def __post_init__(self):
        if not isinstance(self.selector,Selector)or self.mode not in(0,1,2):raise ValueError("actual nominal launch")
        uint(self.kernel)
        if self.empty is not None:
            uint(self.empty)
            if self.mode:raise ValueError("actual all-match closure has no stochastic empty effect")
    def check(self,P,K,external):
        o=K[index(self.kernel,len(K))];self.selector.check(P,external,o.types)
        if self.empty is not None and K[index(self.empty,len(K))].types!=external:raise ValueError("actual same external fallback operation signature")
        if self.mode:
            if any(len(r.terms)!=1 for r in (o.default,*(r for k,r in o.rows)))or any(t.outputs or any(s.tag!=1 or s.guards or s.args[2]!=1 for s in t.steps)for t in (P.templates[j]for j in o.templates)):raise ValueError("all-match launch requires point insert-only SET effects")
            if self.mode==2 and o.probes:raise ValueError("positive closure excludes state-dependent nonmonotone probes")
    def wire(self):return u(self.kernel)+bytes((self.mode,))+u(0 if self.empty is None else self.empty+1)+self.selector.wire()
    @classmethod
    def read(cls,R):
        k,m,e=R.uint(),R.raw(1)[0],R.uint();return cls(Selector.read(R),k,m,e-1 if e else None)

def apply_template(P,W,t,args,L):
    T=P.templates[t];G=W.graph
    h=max(G.next_id,max((h for h,v in G.live),default=-1)+1)
    R=P.invoke(G,t,args,tuple(range(h,h+T.fresh_count)),L)
    D=dict(R.transport)
    if any(D.get(h)!=h for k,h in W.anchors):raise ArithmeticError("actual public anchor protection")
    return World(R.state,W.anchors)

def _all(P,W,o,S,args,L,witnesses):
    """All actual support bindings on PRE-state; no order-dependent
    effects. Existing count preserved, new derived atom set weight1.
    Alias/effect point row evaluated before any new insertion."""
    G=W.graph;B=dict(G.live);E=dict(G.edges);N=set();H=Arena(L)
    try:
        H.add(len(E)*2)
        for X,w in witnesses(S,P,W,args,o.types,L):
            j,r=o.selected(P,W,X,L);a=r.terms[0][0]
            if not a:continue
            for s in P.templates[o.templates[a-1]].steps:
                L.charge(1+len(s.refs));route,J,c=s.args;p=tuple(B[X[j]]for j in J);k=route,p
                if k not in E and k not in N:H.add(2+len(p));N.add(k)
        if not N:return W
        for k in N:E[k]=1
        return World(Graph(G.spec,G.vertices,G.live,tuple(sorted(E.items())),G.next_id),W.anchors)
    finally:H.close()

def kernel_branches(P,K,k,W,args,A,canon_records=0):
    """One actual tied proper operation row on given typed witnesses."""
    o=K[k];L=A.L;j,r=o.selected(P,W,args,L)
    for a,p in r.probs(A,("nominal_kernel",k,j)):
        Z=W if not a else apply_template(P,W,o.templates[a-1],args,L)
        yield canonical(Z,L,canon_records)[0],p

def branches(P,K,launch,W,args,A,*,witnesses=None,canon_records=0):
    """Actual positive finite successor rows. Shared marks for physical
    kernel rows, actual witness normalization known for each world.
    General two-pass streaming witness enumeration (no full joint
    table retained). Optional factorized selector is SAME LAW owner
    certificate, never target filtering."""
    o=K[launch.kernel];S=launch.selector;L=A.L
    Q=(lambda S,P,W,args,T,L:S.witnesses(P,W,args,T,L))if witnesses is None else witnesses
    if launch.mode:
        H=Arena(L);Z=W
        try:
            while True:
                X=_all(P,Z,o,S,args,L,Q)
                if X==Z:break
                H.add(X.cells)
                if Z is not W:H.drop(Z.cells)
                Z=X
                if launch.mode==1:break
            yield canonical(Z,L,canon_records)[0],A.one
        finally:H.close()
        return
    R=Ring(L);n=0
    for X,w in Q(S,P,W,args,o.types,L):n=R.add(n,w)
    if not n:
        if launch.empty is None:yield W,A.one
        else:yield from kernel_branches(P,K,launch.empty,W,args,A,canon_records)
        return
    for X,w in Q(S,P,W,args,o.types,L):
        q=A.number(F(w,n))
        for Z,p in kernel_branches(P,K,launch.kernel,W,X,A,canon_records):yield Z,A.mul(q,p)

