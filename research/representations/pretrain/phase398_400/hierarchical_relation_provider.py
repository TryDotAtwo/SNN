"""Causal nominal relation provider over actual learned nested role paths.

Physical content role paths are NOT raw entity names. Each paid route
projects an ordered tuple of actual parent/child mentions from ONE
completed observed root constructor, retaining genuine aliases and
occurrence multiplicity. Arbitrary finite arity/depth. Optional lower
lens failure means that projected route has no actual occurrence;
parent raw key remains available through the original root path.

Runtime anchors are latest ACTUAL complete prior route tuples, never
current target parse, and no raw key or corpus class ID is serialized.
Actual typed WRL definitions compose prior rows through shared opaque
namespace+raw identity. Positive integer complete witness counts feed
a proper local capture reserve: old law/(1+N)+count_y/(1+N).
No implicit target-compatible normalization or guessed semantic label.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from causal_native_package import Reader,u,finish,index
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from hierarchical_role_lens import RootProvider,Hierarchy,Forest

def nat(x):return type(x)is int and x>=0

@dataclass(frozen=True)
class RawValue:
    """Source-only typed raw key, exact same (sort,bytes) equality
    as the runtime Value. The deterministic runtime uses this exact key directly;
    acquisition needs no deep WRL dependency.
    """
    sort:int
    key:bytes
    def __post_init__(self):
        if not nat(self.sort)or type(self.key)is not bytes:raise ValueError("actual typed raw identity")
    @property
    def cells(self):return 1+len(self.key)

@dataclass(frozen=True)
class Path:
    root:int
    steps:tuple=() # actual (selected lens alternative ID, child port)
    def __post_init__(self):
        if not nat(self.root)or type(self.steps)is not tuple or any(type(x)is not tuple or len(x)!=2 or any(not nat(v)for v in x)for x in self.steps):raise ValueError("actual ordered hierarchical call path")
    def wire(self):return u(self.root)+u(len(self.steps))+b"".join(u(a)+u(p)for a,p in self.steps)
    @classmethod
    def read(cls,R):return cls(R.uint(),tuple((R.uint(),R.uint())for _ in range(R.uint())))
    def signature(self,P,H,t):
        s=P.schemas[index(t,len(P.schemas))][index(self.root,len(P.schemas[t]))]
        k=next((k for q,j,k in H.roots if(q,j)==(t,self.root)),-1)
        for a,p in self.steps:
            if k<0:raise ValueError("actual path descends a declared leaf")
            l=H.lenses[k];A=l.alternatives[index(a,len(l.alternatives))];p=index(p,A.template.arity);s=A.template.signatures[p];k=A.calls[p]
        return s
    def mention(self,T):
        i=T.top[index(self.root,len(T.top))]
        for a,p in self.steps:
            m=T.mentions[i]
            if m.alternative!=a:return None
            i=m.children[index(p,len(m.children))]
        return T.mentions[i]

@dataclass(frozen=True)
class Projection:
    template:int
    paths:tuple
    def __post_init__(self):
        if not nat(self.template)or type(self.paths)is not tuple or any(not isinstance(p,Path)for p in self.paths):raise ValueError("actual root constructor projection")
    def wire(self):return u(self.template)+u(len(self.paths))+b"".join(p.wire()for p in self.paths)
    @classmethod
    def read(cls,R):return cls(R.uint(),tuple(Path.read(R)for _ in range(R.uint())))
    def signatures(self,P,H):
        index(self.template,len(P.schemas));return tuple(p.signature(P,H,self.template)for p in self.paths)
    def resolve(self,T):
        if T.template!=self.template:return None
        Q=[]
        for p in self.paths:
            m=p.mention(T)
            if m is None:return None
            Q.append(RawValue(m.sig[0],T.value(m.ident)))
        return tuple(Q)

@dataclass(frozen=True)
class Schema:
    routes:tuple
    graph_frame:bool=True # actual graph lifetime reset per input pair
    anchor_frame:bool=True # latest actual route tuple reset per pair
    def __post_init__(self):
        if type(self.routes)is not tuple or any(not isinstance(p,Projection)for p in self.routes)or len(set(self.routes))!=len(self.routes)or type(self.graph_frame)is not bool or type(self.anchor_frame)is not bool:raise ValueError("actual physical hierarchical relation schema")
    def signature_rows(self,P,H):
        H.bind(P);return tuple(p.signatures(P,H)for p in self.routes)
    def types(self,P,H):return tuple(tuple(s[0]for s in Q)for Q in self.signature_rows(P,H))
    def spec(self,P,H):
        from deterministic_relation_program import Spec
        return Spec(self.types(P,H))
    def wire(self):return b"HRO1"+bytes((self.graph_frame,self.anchor_frame))+u(len(self.routes))+b"".join(p.wire()for p in self.routes)
    @classmethod
    def read(cls,w,P,H):
        R=Reader(w)
        if R.raw(4)!=b"HRO1":raise ValueError("actual contextual projection schema")
        g,a=R.raw(2)
        if g not in(0,1)or a not in(0,1):raise ValueError("actual relation/anchor lifetime")
        M=cls(tuple(Projection.read(R)for _ in range(R.uint())),bool(g),bool(a));M.signature_rows(P,H);finish(R,M.wire());return M

@dataclass(frozen=True)
class Read:
    operation:int # actual reusable WRL operation
    bindings:tuple # (formal output port, latest actual route, route port)
    output:int # actual formal projected identity port for capture
    def __post_init__(self):
        if not nat(self.operation)or type(self.bindings)is not tuple or tuple(sorted(self.bindings))!=self.bindings or any(type(x)is not tuple or len(x)!=3 or any(not nat(v)for v in x)for x in self.bindings)or len({i for i,j,k in self.bindings})!=len(self.bindings)or not nat(self.output):raise ValueError("actual typed causal relation read")
    def wire(self):return u(self.operation)+u(self.output)+u(len(self.bindings))+b"".join(u(i)+u(j)+u(k)for i,j,k in self.bindings)
    @classmethod
    def read(cls,R):
        i,o=R.uint(),R.uint();return cls(i,tuple((R.uint(),R.uint(),R.uint())for _ in range(R.uint())),o)
    def check(self,S,W,expected_sort=None):
        from deterministic_relation_program import Program
        if not isinstance(W,Program)or W.spec!=S:raise ValueError("actual same relation operation schema")
        T=W.operations[index(self.operation,len(W.operations))].signature;t=T[index(self.output,len(T))]
        if expected_sort is not None and t!=expected_sort:raise ValueError("actual capture output identity sort")
        for p,r,k in self.bindings:
            U=S.ports[index(r,len(S.ports))]
            if T[index(p,len(T))]!=U[index(k,len(U))]:raise ValueError("actual typed prior anchor binding")
        return t

class Row:
    """Complete exact integer output witness count bag. No normalization
    over matching observed output subset. Caller releases retained row."""
    def __init__(self,L):
        self.L=L;self.H=Arena(L);self.counts={};self.total=0;self.valid=True
    def add(self,w,n):
        if not self.valid or type(w)is not bytes or not nat(n):raise ValueError("actual positive raw identity witness row")
        if not n:return
        z=self.counts.get(w,0)+n;v=self.total+n
        if self.L.bits is not None and max(z.bit_length(),v.bit_length())>self.L.bits:raise Refused("actual integer witness row limb cap")
        if w not in self.counts:self.H.add(2+len(w))
        self.counts[w]=z;self.total=v
    def close(self):self.valid=False;self.counts.clear();self.total=0;self.H.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def matches(self,w,i):
        if not self.valid or type(w)is not bytes or not 0<=i<=len(w):raise ValueError("actual raw capture prefix")
        for b,c in self.counts.items():
            self.L.charge(1+len(b))
            if w.startswith(b,i):yield i+len(b),c
    def effective_total(self,T):
        if not self.valid or not nat(T)or not T:raise ValueError("actual old capture denominator")
        z=T*(1+self.total)
        if self.L.bits is not None and z.bit_length()>self.L.bits:raise Refused("actual proper combined capture denominator")
        return z

class Provider:
    """Actual prior completed block graph and causal physical anchors.
    Owner supplies true chronological field/pair cuts; only observe
    completed raw blocks AFTER emission. Counts are ordinary bag
    homomorphism/proof multiplicities, not existence or DISTINCT.
    """
    def __init__(self,P,H,S,L,*,owner_certified=False):
        if not isinstance(P,RootProvider)or not isinstance(H,Hierarchy)or not isinstance(S,Schema)or owner_certified is not True:raise ValueError("actual decoded hierarchical source owner")
        self.P=P;self.H=H;self.S=S;self.L=L;self.spec=S.spec(P,H);self.routes=defaultdict(list);self.B=Arena(L);self.G=None;self.latest={};self.live=Arena(L);self.valid=False;self.events=0;self.frames=0
        try:
            self.B.add(sum(3+sum(2+2*len(p.steps)for p in r.paths)for r in S.routes))
            for i,r in enumerate(S.routes):self.routes[r.template].append(i)
            from deterministic_relation_program import Graph
            self.G=Graph(self.spec,L,owner_certified=True);self.valid=True
        except BaseException:self.close();raise
    def close(self):
        self.valid=False
        if self.G is not None:self.G.close();self.G=None
        self.latest.clear();self.live.close();self.routes.clear();self.B.close()
    def frame(self):
        if not self.valid:raise ValueError("actual prior provider")
        try:
            if self.S.graph_frame:
                from deterministic_relation_program import Graph
                self.G.close();self.G=Graph(self.spec,self.L,owner_certified=True)
            if self.S.anchor_frame:self.latest.clear();self.live.close()
            self.frames+=1
        except BaseException:self.valid=False;raise
    def projections(self,T):
        """Source proposal can inspect current actual completed Forest
        before insertion. Runtime anchor/read sees only old graph."""
        if not self.valid or not T.valid or T.program!=self.H or T.root_token!=self.P.token:raise ValueError("actual same observed source hierarchy")
        for i in self.routes.get(T.template,()):
            self.L.charge();q=self.S.routes[i].resolve(T)
            if q is not None:
                if tuple(v.sort for v in q)!=self.spec.ports[i]:raise ArithmeticError("actual resolved typed projection")
                yield i,q
    def add(self,T):
        try:
            for i,q in self.projections(T):
                self.G.add(i,q)
                old=self.latest.get(i);n=2+sum(v.cells for v in q)
                self.live.add(n);self.latest[i]=q
                if old is not None:self.live.drop(2+sum(v.cells for v in old))
            self.events+=1
        except BaseException:self.valid=False;raise
    def observe(self,body):
        with Forest(self.P,self.H,body,self.L)as T:self.add(T)
    def read_exact(self,Q,W,A,*,expected_sort=None,detached=False):
        """Complete actual integer row, exact arithmetic owner A.
        Detached drops prior anchors (not same-marginal law);
        missing bound anchor => empty in linked control.
        """
        if not self.valid or not isinstance(Q,Read)or A.L is not self.L or type(detached)is not bool:raise ValueError("actual same exact prior relation query")
        Q.check(self.spec,W,expected_sort);B={}
        R=Row(self.L);it=None
        try:
            if not detached:
                for p,r,k in Q.bindings:
                    u0=self.latest.get(r)
                    if u0 is None:return R
                    B[p]=u0[k]
            it=W.rows(Q.operation,self.G,B,A,lambda *_:1)
            for X,w in it:
                v=X[Q.output];n=F(w[0])
                if w[0]!=w[1]or n.denominator!=1:raise Refused("actual exact integer relation witness weights required")
                R.add(v.key,int(n))
            return R
        except BaseException:R.close();raise
        finally:
            if it is not None:it.close()
    def receipt(self):
        if not self.valid:raise ValueError("actual prior relation state")
        return dict(events=self.events,frames=self.frames,live_edges=self.G.occurrences,values=len(self.G.values),latest=len(self.latest),scope="actual deterministic hierarchy projected occurrence graph, causal typed anchors; no semantic quality claim")

