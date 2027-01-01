"""Exact final-graph congruence upper for append-only typed raw memory.

Source-only adapter for the owner's sealed chronological Tape. No data
loader and no evaluator of gold-dependent memory. Every selected event
births its typed raw addresses and appends ONE complete weighted edge,
without other structural edits. All static equivariant readouts over
the final typed graph, including all actual nonnegative count/Boolean
patterns and arbitrary functions of them, have equal output on EXACT
colored incidence isomorphic graphs. Query anchor labels additionally
preserve all actual observed query route/port bindings. These labels
may over-refine, never merge incompatible laws. No raw lexical guard,
unrepresented positional data, arbitrary source addresses or recurrence
is covered. All-readout free old-relative proper answer head per proved
class is a relaxation; unknown/unvisited mass gets perfect target one.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import ceil
from causal_native_package import index
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused,ticks
from latent_rule_provenance import Arena
from pst_exposure_upper import Stats,mixture_upper
from typed_relational_iso import fingerprint,exact_iso

def _cells(x):
    if type(x) is int:return 1+(abs(x).bit_length()+7)//8
    if type(x) is tuple:return 1+sum(map(_cells,x))
    raise ValueError('actual anonymous graph color')
def _graph_cells(G):
    C,A=G
    return 2+sum(2+_cells(c)+sum(1+(j.bit_length()+7)//8 for j in r) for c,r in zip(C,A))

def incidence(S,f,L,*,prior_only=False,bind_query=False):
    """Final append graph from actual immutable typed event sequence.
    Value nodes carry namespaces, occurrence-row nodes carry actual
    route and positive multiplicity, per-port incidence nodes preserve
    ordered ports and all repeated aliases. Active value vertices are
    exactly the observed argument births. Query markers are only actual
    completed query event ordinal/route/port; no raw values in graph.
    If prior graph plus external observed-query binding is requested,
    absent anchor identities have separate non-graph color tag3.
    Returned Arena covers temporary/returned graph until caller closes.
    """
    A=Arena(L);I={};rows=Counter();qmark=defaultdict(list);types=[]
    try:
        def key(ns,w):
            k=ns,w;i=I.get(k)
            if i is None:
                i=len(types);A.add(3+len(w));I[k]=i;types.append(ns)
            return i
        def ids(e):
            r=S.routes[index(e.route,len(S.routes))]
            if len(e.values)!=len(r.ports) or any(type(w) is not bytes for w in e.values):
                raise ValueError('actual typed raw event')
            L.charge(1+len(r.ports))
            return tuple(key(p.namespace,w) for p,w in zip(r.ports,e.values))
        E=f.events[:f.prior_n] if prior_only else f.events
        for e in E:
            v=ids(e);z=e.route,v
            if z not in rows:A.add(4+len(v))
            rows[z]+=1
        active=len(types)
        if bind_query:
            for j,e in enumerate(f.events[f.prior_n:]):
                if S.routes[e.route].field!=1:raise ValueError('actual completed query event chronology')
                for p,i in enumerate(ids(e)):
                    a=j,e.route,p;A.add(2+_cells(a));qmark[i].append(a)
        C=[];V=[]
        def node(c):
            i=len(C);A.add(3+_cells(c));C.append(c);V.append([]);return i
        def edge(i,j):
            A.add(2);V[i].append(j);V[j].append(i)
        for i,t in enumerate(types):
            node((0 if i<active else 3,t,tuple(qmark.get(i,()))))
        for (r,v),n in rows.items():
            L.charge(1+len(v));a=node((1,r,n))
            for j,b in enumerate(v):
                p=node((2,r,j));edge(a,p);edge(p,b)
        # Temporary raw map disappears; actual graph retains only colors
        # and anonymous incidence IDs. Named copy preadmitted.
        A.add(_graph_cells((C,V)));G=tuple(C),tuple(tuple(sorted(r)) for r in V)
        return G,A
    except BaseException:A.close();raise

class Classes:
    """Exact iso only. WL fingerprint is bucket/prune, NEVER equivalence."""
    def __init__(self,L,source_identity):
        self.L=L;self.source=source_identity;self.A=Arena(L);self.buckets={};self.next=0;self.tests=0;self.merged=0
    def close(self):self.buckets.clear();self.A.close()
    def key(self,G,source_identity):
        if source_identity is not self.source:raise ValueError('actual same source/classification contract')
        k=fingerprint(G,self.L)
        for i,H in self.buckets.get(k,()):
            self.tests+=1
            if exact_iso(G,H,self.L):
                self.merged+=1;return i
        self.A.add(_graph_cells(G)+_cells(k)+3)
        i=self.next;self.next+=1;self.buckets.setdefault(k,[]).append((i,G))
        return i

def upper(T,answers,Y,By,bits,*,prior_only=False,bind_query=False,fee_floor=0,required=0):
    """Full source upper, also safe on refused optional classifications.

    Caller certifies actual complete sealed same-provider Tape, matched
    fixed old target By and finite common literal dictionary. Any desired
    observer can use the complete final append graph (all route labels,
    multiplicities, typed vertices, ordered ports), opaque identity and
    optionally only the actual query bindings preserved by markers.
    Head coefficients are arbitrary function of this static object;
    old reserve may itself vary with raw input as in actual By.
    fee_floor is independently proved minimum incremental CP ticks
    for the declared model family (not inferred from iso).
    """
    if not T.sealed or bits<2 or type(fee_floor) is not int or fee_floor<0 or type(required) is not int:
        raise ValueError('actual complete static graph comparison contract')
    S=1<<bits;A0=tuple(answers);I={y:i for i,y in enumerate(A0)}
    Y=tuple(Y);By=tuple(tuple(map(F,p)) for p in By);N=len(Y)
    if len(I)!=len(A0) or not N or N!=len(T.frames) or len(By)!=N or any(y not in I for y in Y) or any(len(p)!=2 or not 0<p[0]<=p[1]<=1 for p in By):
        raise ValueError('actual same-frame old target mass')
    # Mandatory directed perfect-target envelope. Optional graph work
    # below may be refused; never discard a remaining event's ceiling.
    cap=tuple(ticks(1/p[0],bits)[1] for p in By);ceiling=sum(cap);unknown=ceiling
    L=T.L;W=T.W;H=Arena(L);contract=object();C=Classes(L,contract);D={};done=0;reason=None
    try:
        for j,(f,y,p) in enumerate(zip(T.frames,Y,By)):
            G=None;B=None
            try:
                W.charge(1+len(f.events),kind='actual append graph congruence')
                G,B=incidence(T.S,f,L,prior_only=prior_only,bind_query=bind_query)
                k=C.key(G,contract)
                a=I[y];h=D.get(k)
                if h is None:
                    H.add(4);h=Stats(S)
                    # Publish class only after directed moment prepared.
                    inv=ceil(F(S,p[0]));h.add(a,1,inv);D[k]=h
                else:
                    inv=ceil(F(S,p[0]))
                    if a not in h.D:H.add(2)
                    h.add(a,1,inv)
                unknown-=cap[j];done+=1
            except (Refused,WorkRefused,MemoryError,RecursionError) as e:
                reason=str(e);break
            finally:
                if B is not None:B.close()
        # Any optional proof refusal leaves remaining frames individually
        # perfect in the upper. Exact class Jensen maxima computed only
        # over the completed prefix, never treated as final model score.
        U=unknown
        for h in D.values():
            U+=mixture_upper(h,bits)[0]
        U=min(ceiling,U)
        return dict(upper=U,paid_upper=U-fee_floor,excluded=U-fee_floor<=required,
            frames=N,classified=done,unknown_frames=N-done,complete=done==N,
            proved_classes=len(D),mixed_classes=sum(len(h.D)>1 for h in D.values()),
            largest_class=max((h.n for h in D.values()),default=0),
            exact_iso_tests=C.tests,proved_merges=C.merged,reason=reason,
            prior_only=prior_only,query_binding_markers=bind_query,
            scope='all static opaque equivariant final append graph observers, fixed actual typed provider and weighted incidence; explicit query marker contract; not structural recurrence or arbitrary lexical observers')
    finally:C.close();H.close()

