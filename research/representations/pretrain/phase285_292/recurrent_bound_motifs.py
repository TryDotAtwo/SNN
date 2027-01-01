"""Input-only causal query-bound connected witness compiler.

Graph is actual earlier source occurrences × typed raw-value identities;
query ports supply anchors, never gold answers or serialized raw IDs.
Recover direct incidence and shortest connecting paths, plus one
connected shortest-path tree per reachable query anchor. No arbitrary
connected subsets; this is a finite acquisition menu, not all PGM
programs or all possible connected motifs. All future occurrences of
compiled anonymous patterns contribute to the decoded observer law.
"""
from dataclasses import dataclass
from collections import defaultdict,deque
from itertools import product
from recurrent_answer_trace import Tape
from recurrent_answer_model import Bind,Readout
from recurrent_raw_context import materialize
from persistent_graph_program import _pat_wire
from persistent_incidence_memory import Spec
from rooted_pattern_contract import Pattern,Edge
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused


@dataclass(frozen=True)
class BoundOffer:
    pattern:Pattern
    bindings:tuple
    support:int
    occurrences:int
    payload_bytes:int


def from_query_pattern(S,P):
    """Exact anonymous source body/query edge bindings of an existing
    witnessed pattern, not equality to its original hom count (new
    bound law deduplicates complete assignments). Query-private
    variables are dropped, prior edges and their alias constraints
    retained. Input-only physical candidate.
    """
    A=tuple(e for e in P.edges if S.routes[e.route].field==0)
    Q=tuple(e for e in P.edges if S.routes[e.route].field==1)
    used={v for e in A for _,v in e.links};B=[]
    if not A or not Q:return None
    I={v:i for i,v in enumerate(sorted(used))}
    for e in Q:
        b=tuple((I[v],j)for j,v in e.links if v in used)
        if b:B.append(Bind(e.route,b))
    if not B:return None
    X=Pattern(tuple(P.types[v]for v in sorted(used)),tuple(Edge(e.route,tuple((j,I[v])for j,v in e.links),e.alias)for e in A),())
    # Bound types must be explicit actual namespaces; inherited P may
    # use wildcard for edge-linked variables.
    types=list(X.types)
    for e in X.edges:
        for j,v in e.links:
            t=S.routes[e.route].ports[j].namespace
            if types[v] is None:types[v]=t
            elif types[v]!=t:return None
    if any(types[v]!=S.routes[b.route].ports[j].namespace for b in B for v,j in b.links):return None
    return Pattern(tuple(types),X.edges,()),tuple(sorted(set(B)))


def _compile(S,rows,V,selected,ends,origins,alias):
    """Selected incidence links (edge -> typed raw identities);
    endpoint origins are actual query event+port coordinates. One
    binding group per observed query-event witness, preserving
    within-event argument identity.
    """
    J={};E=[]
    for e,C in sorted(selected.items()):
        vals=V[e];x={}
        aa=tuple(x.setdefault(v,len(x))for v in vals)if alias else None
        links=tuple((j,J.setdefault(v,len(J)))for j,v in enumerate(vals)if v in C)
        E.append(Edge(rows[e].route,links,aa))
    if not all(v in J for v in ends):raise AssertionError('actual rooted source witness')
    Q=defaultdict(set)
    for v,(e,j) in zip(ends,origins):Q[e].add((J[v],j))
    B=tuple(sorted(set(Bind(rows[e].route,tuple(sorted(a)))for e,a in Q.items())))
    # Identical Bind groups are redundant under natural join and
    # distinct assignment semantics, even with repeated query events.
    return Pattern(tuple(v[0]for v in J),tuple(E),()),B


def _paths(parent,root,target,W,L):
    # Every parent strictly decreases BFS distance. No recursion limit
    # or exponentially materialized list of all shortest witnesses.
    H=Arena(L);stack=[]
    try:
        H.add(2);stack.append((target,(target,)))
        while stack:
            v,path=stack.pop();W.charge(1+len(path),kind='actual shortest source incidence witness')
            try:
                if v==root:yield path[::-1];continue
                for u in reversed(parent[v]):
                    H.add(2+len(path));stack.append((u,path+(u,)))
            finally:H.drop(1+len(path))
    finally:H.close()


def _incidence(path,n,values,D):
    for a,b in zip(path,path[1:]):
        e,v=(a,b)if a<n else (b,a)
        if not e<n<=v:raise AssertionError('actual typed bipartite witness path')
        D[e].add(values[v-n])


def acquire(T,byte_cap,records,*,alias=False,seed_patterns=()):
    """Return (BoundOffer tuple,receipt). Source owner supplies sealed
    complete actual Tape. byte_cap limits the explicit single-pattern
    payload menu, NOT total-code or global-program exclusion.
    Resource refusal retains complete offers and marks partial.
    Exact all-use source scoring remains authoritative.
    """
    if not isinstance(T,Tape)or not T.sealed or type(byte_cap)is not int or byte_cap<0 or type(records)is not int or records<1:raise ValueError('actual complete prior tape and physical offer capacity')
    S,L,W=T.S,T.L,T.W;spec=Spec.from_schema(S);A=Arena(L);D={};reason=None;frames=0;paths=0;trees=0
    def put(P,B,i):
        if not B:return
        spec.check_pattern(P);b=len(_pat_wire(P,spec))+len(Readout(0,bindings=B).wire())
        if b>byte_cap:return
        k=(P,B);r=D.get(k)
        if r is None:
            if len(D)>=records:raise Refused('actual bound motif offer records')
            A.add(4+b);r=[0,0,-2,b];D[k]=r
        if i>=0:
            r[1]+=1
            if r[2]!=i:r[0]+=1;r[2]=i
    try:
        for P in seed_patterns:
            z=from_query_pattern(S,getattr(P,'pattern',P))
            if z is not None:put(*z,-1)
        for i,f in enumerate(T.frames):
            rows=f.events;n=f.prior_n;H=Arena(L)
            try:
                V=[];I={};values=[];post=defaultdict(list);Q=defaultdict(list)
                # All typed value occurrences are retained within
                # actual source context, no selected donor offset.
                for e,r in enumerate(rows):
                    R=tuple((p.namespace,w)for p,w in zip(S.routes[r.route].ports,r.values));H.add(2+2*len(R));V.append(R)
                    for j,v in enumerate(R):
                        W.charge(1,kind='actual source/query binding incidence')
                        if e<n:
                            if v not in I:H.add(3);I[v]=n+len(values);values.append(v)
                        elif v in I:H.add(2);Q[v].append((e,j))
                    if e<n:
                        for v in dict.fromkeys(R):H.add(1);post[v].append(e)
                if not Q:frames+=1;continue
                # Canonical ordering only for finite witness enumeration;
                # IDs never persist into deployed program.
                keys=tuple(sorted(Q,key=I.__getitem__))
                def offer(C,ends):
                    for B in product(*(Q[v]for v in ends)):
                        W.charge(1+len(C)+len(ends),kind='actual compatible query origin witness')
                        P,R=_compile(S,rows,V,C,ends,B,alias);put(P,R,i)
                # Single earlier occurrence, one bound address or all
                # actual distinct query addresses jointly present.
                for e in range(n):
                    X=tuple(v for v in dict.fromkeys(V[e])if v in Q)
                    for v in X:offer({e:{v}},(v,))
                    if len(X)>1:offer({e:set(X)},X)
                # One shared sparse BFS per distinct query address.
                # Include every shortest connecting path for each pair;
                # multiargument connected tree chooses one reproducible
                # shortest predecessor per target, not a globally optimal
                # Steiner tree or exhaustive high-order menu.
                for a,v in enumerate(keys):
                    root=I[v];parent={root:[]};dist={root:0};todo=deque((root,));B=Arena(L);B.add(3)
                    try:
                        while todo:
                            u=todo.popleft()
                            R=(I[w]for w in dict.fromkeys(V[u]))if u<n else iter(post[values[u-n]])
                            for z in R:
                                W.charge(1,kind='actual shortest incidence BFS')
                                d=dist[u]+1
                                if z not in dist:
                                    B.add(4);dist[z]=d;parent[z]=[u];todo.append(z)
                                elif dist[z]==d:B.add(1);parent[z].append(u)
                        reached=tuple(w for w in keys if I[w]in dist);C=defaultdict(set)
                        for w in keys[a+1:]:
                            z=I[w]
                            if z not in dist:continue
                            # Every path edge contributes at least one
                            # typed link and 3 mandatory Edge bytes;
                            # >byte_cap/5 distinct source edges cannot
                            # fit this explicit pattern payload.
                            if dist[z]//2*5>byte_cap:continue
                            for P in _paths(parent,root,z,W,L):
                                E=defaultdict(set);_incidence(P,n,values,E);offer(E,(v,w));paths+=1
                        if len(reached)>2:
                            for w in reached:
                                z=I[w]
                                while z!=root:
                                    u=parent[z][0];_incidence((z,u),n,values,C);z=u
                            if 5*len(C)<=byte_cap:offer(C,reached);trees+=1
                    finally:B.close()
                frames+=1
            finally:H.close()
    except (Refused,WorkRefused,MemoryError,RecursionError)as e:reason=str(e)or type(e).__name__
    finally:A.close()
    R=tuple(sorted((BoundOffer(P,B,a,b,c)for (P,B),(a,b,last,c)in D.items()),key=lambda r:(r.payload_bytes,-r.support,-r.occurrences,_pat_wire(r.pattern,spec),tuple(b.wire()for b in r.bindings))))
    return R,dict(frames=frames,complete=reason is None,reason=reason,patterns=len(R),pair_paths=paths,trees=trees,scope='actual single-source incidence and shortest connected query anchors only')


def materialized(S,offers,*,unbound=(),modulus=None,offer=None):
    """One shared actual pattern bank and explicit readout list;
    root can use fit_structure(...,reads=A) and full JRA2 fee.
    """
    P=[];A=[]
    for p in unbound:
        p=getattr(p,'pattern',p)
        if p not in P:P.append(p)
        A.append(Readout(P.index(p)))
    for r in offers:
        p=r.pattern
        if p not in P:P.append(p)
        A.append(Readout(P.index(p),bindings=r.bindings))
    return materialize(S,tuple(P),(),offer=offer,modulus=modulus),tuple(dict.fromkeys(A))
