"""Causal source-local typed incidence congruence for learned keys.

No global raw-name semantics or ontology. Nodes are actual raw value
aliases *within one prior source context* and declared namespaces.
Each actual canonical prior row is a typed variable-arity hyperedge
with ordered physical Ref ports; repeated node identity and duplicate
projected edge multiplicity retained. Source rows are NOT a chronology
unless actual caller supplies a different causal ordered provider.

The stable partition of the disjoint union is a congruence for any
number of synchronous shared deterministic local operations of this
form: initial node state from declared namespace; edge message uses
actual route, ordered incident node states and within-edge identity
pattern; node update uses old state and multiset of typed port messages.
Arbitrary finite alphabets/operations/multiset functions allowed. It
is not a universal graph reasoning or arbitrary nonlocal key theorem:
raw lexical identity, cross-edge entity identity tests, non-equivariant
scheduling, whole-graph queries may require a richer representation.
Stable IDs are source-only equality classes for ALL-RATE upper, never
portable learned key values or hidden labels. Actual graph-op codec
and decoded independent full score remain separate authority.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from types import MappingProxyType
from fractions import Fraction as F
from dynamic_clause_memory import Ref
from causal_join_emitter import ref_validate,refcode,refread,mul,add
from causal_native_package import u,Reader as Code,finish,index
from latent_join_keys import Panel as RawPanel,Frame,State,products
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused,ticks


@dataclass(frozen=True)
class Port:
    ref:Ref
    namespace:int=0
    def __post_init__(self):
        if not isinstance(self.ref,Ref)or type(self.namespace)is not int or self.namespace<0:raise ValueError('actual typed source incidence port')
    def wire(self):return u(self.namespace)+refcode(self.ref)
    @classmethod
    def read(cls,R):
        n=R.uint();return cls(refread(R),n)


@dataclass(frozen=True)
class Route:
    field:int
    template:int
    ports:tuple
    def __post_init__(self):
        if type(self.field)is not int or self.field<0 or type(self.template)is not int or self.template<0 or not self.ports or any(not isinstance(p,Port)for p in self.ports):raise ValueError('actual typed prior row incidence route')
        object.__setattr__(self,'ports',tuple(self.ports))
    @property
    def key(self):return self.field,self.template
    def wire(self):return u(self.field)+u(self.template)+u(len(self.ports))+b''.join(p.wire()for p in self.ports)
    @classmethod
    def read(cls,R):
        j,t,n=R.uint(),R.uint(),R.uint();return cls(j,t,tuple(Port.read(R)for _ in range(n)))


class Schema:
    """Actual finite declared typed graph operator input, not an all
    source grammar. Exact same learned public SpanBank and pre-field
    boundary. Physical schema body is available for portable decoder.
    """
    def __init__(self,G,bank,target_field,routes):
        self.G=G;self.bank=bank;self.target_field=target_field;R=tuple(sorted(routes,key=lambda r:r.key))
        if type(target_field)is not int or target_field<0 or bank.G.wire()!=G.wire()or not R or len({r.key for r in R})!=len(R):raise ValueError('actual complete declared incidence schema')
        for r in R:
            if r.field>=target_field:raise ValueError('actual strictly prior graph routes')
            index(r.template,len(G.templates))
            for p in r.ports:ref_validate(p.ref,r.field,bank)
        self.routes=R;self.D=MappingProxyType({r.key:r for r in R})
    def wire(self):return u(self.target_field)+u(len(self.routes))+b''.join(r.wire()for r in self.routes)
    @classmethod
    def read(cls,w,G,bank):
        R=Code(w);j,n=R.uint(),R.uint();S=cls(G,bank,j,tuple(Route.read(R)for _ in range(n)));finish(R,S.wire());return S
    def matches(self,V):return V.target_field==self.target_field and V.G.wire()==self.G.wire()and V.bank.wire()==self.bank.wire()
    def namespace(self,route,ref):
        P=self.D.get(route);C={p.namespace for p in P.ports if p.ref==ref}if P is not None else set()
        if len(C)!=1:raise ValueError('actual feature port lacks unique declared graph namespace')
        return next(iter(C))
    def verify_feature(self,route,ref,ns):
        P=self.D.get(route)
        if P is None or not any(p.ref==ref and p.namespace==ns for p in P.ports):raise ValueError('actual donor feature must be declared incidence node')


@dataclass(frozen=True)
class Edge:
    route:int
    nodes:tuple
    alias:tuple


@dataclass(frozen=True)
class Context:
    token:object
    fields:tuple # actual same immutable prior field values (references)
    nodes:object # (namespace,raw bytes) -> global graph node


@dataclass(frozen=True)
class Coloring:
    owner:object
    colors:tuple
    rounds:int
    stable:bool
    counts:tuple
    reason:object
    history:tuple=() # optional complete source-only round partitions
    def check(self,G):
        if self.owner is not G or not G.sealed or len(self.colors)!=len(G.node_types):raise ValueError('actual complete source incidence coloring')
    def lookup(self,G,i,namespace,raw):
        self.check(G);return self.colors[G.contexts[i].nodes[namespace,raw]]


class GraphSet:
    """Input-only disjoint union over actual immutable prior contexts.
    Actual context token binds same frame across graph and count replay.
    Nodes never merge across frames by raw lexical identity; only
    typed operation congruence later may equate their state.
    """
    def __init__(self,S,L,W,source_token):
        if not isinstance(S,Schema)or source_token is None:raise ValueError('actual same immutable source and graph schema')
        self.schema=S;self.L=L;self.W=W;self.source_token=source_token;self.A=Arena(L);self.contexts=[];self.node_types=[];self.incidence=[];self.edges=[];self.sealed=False
    def close(self):self.contexts.clear();self.node_types.clear();self.incidence.clear();self.edges.clear();self.A.close();self.sealed=False
    def add(self,V,token):
        if self.sealed or token is None or not self.schema.matches(V):raise ValueError('actual strictly prior same-schema context')
        L=self.L;W=self.W;A=Arena(L);D={};N=[];I=[];E=[];offset=len(self.node_types);e0=len(self.edges)
        try:
            for route,r in enumerate(self.schema.routes):
                for _,values in V.occurrence_rows(r.key,tuple(p.ref for p in r.ports)):
                    W.charge(1+len(values),kind='actual source causal incidence row');R=[]
                    if len(values)!=len(r.ports):raise AssertionError('actual port extent')
                    for p,w in zip(r.ports,values):
                        if type(w)is not bytes:raise ValueError('actual raw feature byte value')
                        k=p.namespace,w;v=D.get(k)
                        if v is None:
                            v=len(N);A.add(5+len(w));D[k]=v;N.append(p.namespace);I.append([])
                        R.append(v)
                    H={};alias=tuple(H.setdefault(v,len(H))for v in R);e=len(E)
                    A.add(3+4*len(R));E.append(Edge(route,tuple(offset+v for v in R),alias))
                    for j,v in enumerate(R):I[v].append((e0+e,j))
            A.add(1+len(V.fields));C=Context(token,tuple(V.fields),MappingProxyType({k:offset+v for k,v in D.items()}))
            # Transfer fully constructed named local graph to immutable
            # source owner only after successful complete context.
            self.A.n+=A.n;A.n=0;self.contexts.append(C);self.node_types.extend(N);self.incidence.extend(tuple(r)for r in I);self.edges.extend(E)
        except BaseException:self.close();raise
        finally:A.close()
    def seal(self,n):
        if self.sealed or not self.contexts or len(self.contexts)!=n:raise ValueError('actual full source graph extent')
        self.sealed=True;return self
    def refine(self,*,retain_history=False):
        """Stable actual source partition, no arbitrary iteration cap.
        Each complete nonstable pass strictly increases class count;
        <=N−initial classes such passes. Resource refusal returns last
        complete finite-round partition (NOT all-round certificate).
        """
        if not self.sealed:raise ValueError('actual sealed complete incidence source')
        L=self.L;W=self.W;A=Arena(L);H0=Arena(L);history=[];reason=None;stable=False;rounds=0
        D={v:i for i,v in enumerate(sorted(set(self.node_types)))};C=tuple(D[v]for v in self.node_types);counts=[len(D)]
        def keep(Q):
            nonlocal retain_history
            if retain_history:
                try:H0.add(len(Q)+1);history.append(Q)
                except (Refused,WorkRefused,MemoryError):H0.close();history.clear();retain_history=False
        try:
            A.add(len(C)+1);keep(C)
            while True:
                B=Arena(L)
                try:
                    # Intern actual typed signatures across the full
                    # disjoint union; IDs only for exact equality.
                    U={};H=[];B.add(len(self.edges))
                    for e in self.edges:
                        W.charge(1+len(e.nodes),kind='actual incidence edge refinement');k=(e.route,e.alias,tuple(C[v]for v in e.nodes));c=U.get(k)
                        if c is None:c=len(U);B.add(2+2*len(e.nodes));U[k]=c
                        H.append(c)
                    V={};T=[];B.add(len(C))
                    for i,R in enumerate(self.incidence):
                        W.charge(1+len(R),kind='actual typed incidence node refinement');P=Counter((self.edges[e].route,j,H[e])for e,j in R)
                        k=(C[i],tuple(sorted(P.items())));c=V.get(k)
                        if c is None:c=len(V);B.add(2+4*len(P));V[k]=c
                        T.append(c)
                    n=len(V);Q=tuple(T)
                    if n<counts[-1]:raise AssertionError('actual monotone refinement partition')
                finally:B.close()
                C=Q;rounds+=1;counts.append(n);keep(C)
                if n==counts[-2]:stable=True;break
        except (Refused,WorkRefused,MemoryError)as e:reason=str(e)
        finally:
            A.close()
            self.A.n+=H0.n;H0.n=0;H0.close()
        return Coloring(self,C,rounds,stable,tuple(counts),reason,tuple(history))
    def profile(self,v,previous):
        """Actual typed incidence count coordinates used by one refinement.
        Caller supplies actual preceding complete node colors; coordinates
        refer to previous source-only classes, NOT decoded feature IDs.
        """
        if len(previous)!=len(self.node_types)or not 0<=v<len(previous):raise ValueError('actual complete prior color vector')
        R=Counter()
        for e,j in self.incidence[v]:
            x=self.edges[e];self.W.charge(1+len(x.nodes),kind='actual refinement profile witness')
            R[x.route,j,x.alias,tuple(previous[u]for u in x.nodes)]+=1
        return R
    def distinguish(self,C,a,b):
        """First actual refinement difference between two distinct
        final source colors. Every returned coordinate is a typed
        variable-arity contraction of earlier *predicate operations*;
        recursively compile those predicates, never emit color IDs.
        """
        C.check(self)
        if not C.history or len(C.history)!=C.rounds+1 or a==b:raise ValueError('actual complete refinement provenance and distinct colors')
        x=C.colors.index(a);y=C.colors.index(b)
        t=next(i for i,R in enumerate(C.history)if R[x]!=R[y])
        if not t:return dict(round=0,namespaces=(self.node_types[x],self.node_types[y]))
        A=self.profile(x,C.history[t-1]);B=self.profile(y,C.history[t-1])
        D=tuple((k,A[k],B[k])for k in sorted(set(A)|set(B))if A[k]!=B[k])
        if not D:raise AssertionError('actual first refinement distinction lacks typed count witness')
        return dict(round=t,witnesses=D)
    def aggregate(self,C):
        C.check(self);m=Counter(C.colors);e=Counter(len(x.nodes)for x in self.edges)
        return dict(contexts=len(self.contexts),nodes=len(self.node_types),edges=len(self.edges),ports=sum(len(x.nodes)for x in self.edges),edge_arities=tuple(sorted(e.items())),namespaces=len(set(self.node_types)),rounds=C.rounds,stable=C.stable,color_counts=C.counts,largest_color=max(m.values(),default=0),reason=C.reason)


class ContextProblem:
    """Count-only wrapper of actual unchanged base donor/Ref program.
    Global source color labels are NOT raw portable feature values.
    Deliberate fail-closed materialization until a real context-op
    decoder supplies equivalent actual per-context key values.
    """
    def __init__(self,P,G,*,namespaces=None):
        self.raw=P;self.graph=G;self.G=P.G;self.bank=P.bank;self.base=P.base;self.features=P.features;self.groups=P.groups;self.target_field=P.target_field;self.arity=P.arity
        S=G.schema
        if S.G.wire()!=P.G.wire()or S.bank.wire()!=P.bank.wire()or S.target_field!=P.target_field:raise ValueError('actual same prior donor graph/schema')
        N=tuple(S.namespace(a.route,f.ref)for a,f in zip(P.base.atoms,P.features))if namespaces is None else tuple(namespaces)
        if len(N)!=self.arity:raise ValueError('actual donor context-node namespace extent')
        for a,f,n in zip(P.base.atoms,P.features,N):S.verify_feature(a.route,f.ref,n)
        self.namespaces=N
    def direct(self):return self.raw.direct()
    def materialize(self,*args,**kwargs):raise Refused('actual portable causal contextual key operation/codec required, never serialize source-only color IDs')


class ContextPanel(RawPanel):
    """Same exact variable-arity sufficient count law as latent_join_keys,
    with a causal context-dependent *analysis cell* instead of a global
    raw feature value. Raw feature remains part of distinct projection
    tuple, so many raw names mapping same contextual state DO NOT lose
    witness multiplicity. Runtime actual contextual operation must
    preserve the declared provider and same private variable scope.
    """
    def __init__(self,P,G,C,bits,old_token):
        C.check(G)
        if not isinstance(P,ContextProblem)or P.graph is not G:raise ValueError('actual same graph-aware donor')
        self.graph=G;self.color=C
        super().__init__(P,G.L,G.W,bits,G.source_token,old_token)
    def add(self,V,target,old,current,token,count=1):
        P=self.P;G=self.graph;C=self.color;fidx=len(self.frames)
        if self.sealed or not G.sealed or fidx>=len(G.contexts)or token!=G.contexts[fidx].token or tuple(V.fields)!=G.contexts[fidx].fields or not G.schema.matches(V)or type(count)is not int or count<1:
            raise ValueError('actual same complete chronological contextual source frame')
        o=tuple(map(F,old));p=tuple(map(F,current))
        if len(o)!=2 or len(p)!=2 or not 0<o[0]<=o[1]<=1 or not 0<p[0]<=p[1]<=1:raise ValueError('actual positive old and strongest query masses')
        X=[];A=[];H=Arena(self.L)
        try:
            for E in P.base.render.inverse(target,self.L):H.add(2+len(E)+sum(len(w)for w in E.values()));X.append(E)
            k=1+len(X)
            for j,(atom,feature,ns)in enumerate(zip(P.base.atoms,P.features,P.namespaces)):
                R=tuple(r for r,v in atom.columns)+(feature.ref,);S=tuple(v for r,v in atom.columns);D={}
                with V.projected(atom.route,R)as rows:
                    for row in rows:
                        E={};ok=True;self.W.charge(1+len(row)+k,kind='actual contextual graph key sufficient counts')
                        for v,w in zip(S,row):
                            if v in E and E[v]!=w:ok=False;break
                            E[v]=w
                        if not ok:continue
                        # Actual occurrence raw feature remains in row;
                        # contextual key lookup only classifies it.
                        node=G.contexts[fidx].nodes.get((ns,row[-1]))
                        if node is None:raise ValueError('actual complete graph missing declared donor occurrence')
                        cell=(feature.group,u(C.colors[node]));z=D.get(cell)
                        if z is None:self.A.add(3+len(cell[1])+k);z=[0]*k;D[cell]=z
                        z[0]+=1
                        for h,Q in enumerate(X,1):
                            if all(v not in Q or Q[v]==w for v,w in E.items()):z[h]+=1
                U={c:tuple(z)for c,z in D.items()}
                for c,z in U.items():self.A.add(3);self.post[c].append((fidx,j,z))
                A.append(MappingProxyType(U))
            self.A.add(5+len(A));self.frames.append(Frame(token,o,p,tuple(A),k,count))
        except BaseException:self.close();raise
        finally:H.close()
    def seal(self,n):
        if n!=len(self.graph.contexts):raise ValueError('actual full contextual source count extent')
        return super().seal(n)
    def all_class_upper(self,*,fallback='original',finite_round=False):
        if not self.color.stable and not finite_round:raise Refused('resource-partial color refinement does not certify arbitrary operation rounds')
        return super().all_class_upper(fallback=fallback)
    def all_round_upper(self,*,fallback='original'):
        return self.all_class_upper(fallback=fallback)


def detached_hit(rows,k,L):
    """Exact product of the COMPLETE JOINT donor-law marginals.
    Local distinct witness tuple of role r/class c has probability
    prod_{s!=r} N_sc / n under uniform common-class joint law. Detach
    roles independently after computing these actual marginals.
    Sum products of role-wise compatible inverse-map hits; no full
    Cartesian binding expansion. Returned n=0 means same old fallback.
    """
    C=set().union(*(set(D)for D in rows));m=len(rows);n=0;H=[[0]*(k-1)for _ in rows];A=Arena(L)
    try:
        A.add(m*(k+3))
        for c in C:
            V=tuple(D.get(c,(0,)*k)for D in rows);A0=[1]
            for v in V:A0.append(mul(A0[-1],v[0],L))
            n=add(n,A0[-1],L);tail=1
            for r in range(m-1,-1,-1):
                z=mul(A0[r],tail,L);v=V[r]
                for j in range(1,k):H[r][j-1]=add(H[r][j-1],mul(z,v[j],L),L)
                tail=mul(tail,v[0],L)
        if not n:return 0,F(0)
        z=0
        for j in range(k-1):
            a=1
            for r in range(m):a=mul(a,H[r][j],L)
            z=add(z,a,L)
        d=1
        for _ in range(m):d=mul(d,n,L)
        u0=F(z,d)
        if not 0<=u0<=1:raise ValueError('actual disjoint complete detached rendered inverse maps')
        return n,u0
    finally:A.close()


def detached_ratios(S,T=None):
    """Complete source old-relative query probability for exact same
    learned equality-map donor marginals drawn independently. The
    caller must serialize actual matched detached mode, not claim that
    this source-only control has free physical code.
    """
    D={}
    if T is not None:S.check(T);D={i:R for i,R,n,h,q in T.changed}
    for i,f in enumerate(S.P.frames):
        R=D.get(i,S.rows[i]);n,h=detached_hit(R,f.k,S.L)
        if not n:yield S.P.ratio(f,0,0,fallback=S.fallback)
        else:yield h/f.current[1],h/f.current[0]
