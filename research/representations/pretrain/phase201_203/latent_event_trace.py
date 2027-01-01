"""Reusable exact raw event-sequence parse forest.

Input grammar and RoleProvider are independent of semantic memory. A
single positive measure DAG represents all actual observed-input parse
event words: raw start/complete end, actual atom origin and raw bytes
via one immutable field reference, not copied substrings. No pending/
write/answer state during input parsing. Replay a proper actual
semantic carrier on the same input law without another parse.

Streaming field construction consumes actual mutable provider snapshots
immediately (source -> caller's actual update -> query), no stored provider.
Pure grammar conditional semantic shadow supported explicitly; actual
JML local input likelihood is external and not replaced by shadow mass.
"""
from dataclasses import dataclass
from collections import Counter
from latent_fact_forest import Arena,ForestCarrier,UNIT,SCALE,SUM,INSERT,pair_cells,scalar_cells,insert_only
from latent_relation_memory import Program,Carrier,classifier,KEY,CLASS,POSITION
from joint_latent_parse import DFA,Refused,lift_field,canonical_baseline,RoleProvider,CaptureProvider

EVENT=INSERT # same algebra tag, payload is an event, NOT a database delta

def event_cells(e,include_raw=True):
    if e is None:return 1
    if type(e)is bytes:return 1+(len(e)if include_raw else 0)
    if type(e)is str:return 1+len(e)
    if type(e)is int:return scalar_cells(e)
    if type(e)is tuple:return 1+sum(event_cells(x,include_raw)for x in e)
    raise ValueError("actual raw event payload type")

class EventArena(Arena):
    """Arena's positive unit/scale/sum nodes reused; payload list is
    actual immutable raw event words, not an interpreted effect."""
    def append_event(self,a,e):
        self.L.charge(event_cells(e));i=self.delta_ids.get(e)
        if i is None:
            def canon(x):
                if type(x)is bytes:return self._word(x)
                if type(x)is tuple:return tuple(canon(v)for v in x)
                return x
            z=event_cells(e,False);self.take(z);v=canon(e)
            i=len(self.deltas);self.index(2);self.deltas.append(v);self.delta_ids[v]=i
        k=(EVENT,a,i);j=self.node_ids.get(k)
        return self._node(k,self.masses[a])if j is None else j
    def seal_trace(self,roots,field_ids,raw_fields,grammar,source_token,pure,build_receipt,compact=True):
        L=self.L;self.node_ids.clear();self.delta_ids.clear();self.words.clear();self.release(self.index_cells);self.index_cells=0
        n=len(self.nodes);nd=len(self.deltas);self.take(4*n+len(roots))
        try:
            seen=bytearray(n);todo=list(roots)
            while todo:
                i=todo.pop();L.charge()
                if seen[i]:continue
                seen[i]=1;tag,a,b=self.nodes[i]
                if tag in(SCALE,EVENT):todo.append(a)
                elif tag==SUM:todo.extend((a,b))
            active=tuple(i for i,x in enumerate(seen)if x)
        finally:self.release(4*n+len(roots))
        k=len(active);self.take(2*k);ids=tuple(sorted({self.nodes[i][2]for i in active if self.nodes[i][0]==EVENT}))
        remap=5*k+3*len(ids)+len(roots)
        if compact and(k<n or len(ids)<nd)and self.used+remap<=self.cap:
            self.take(remap)
            try:
                I={v:i for i,v in enumerate(active)};J={v:i for i,v in enumerate(ids)}
                def node(i):
                    tag,a,b=self.nodes[i]
                    if tag==UNIT:return tag,0,0
                    if tag==SCALE:return tag,I[a],b
                    if tag==SUM:return tag,I[a],I[b]
                    if tag==EVENT:return tag,I[a],J[b]
                    raise AssertionError("actual trace node")
                L.charge(k+len(ids));N=tuple(node(i)for i in active);M=tuple(self.masses[i]for i in active)
                E=tuple(self.deltas[i]for i in ids);R=tuple(I[v]for v in roots);active=tuple(range(k))
            finally:self.release(remap)
        else:
            z=2*n+nd+len(roots);self.take(z)
            try:N=tuple(self.nodes);M=tuple(self.masses);E=tuple(self.deltas);R=tuple(roots)
            finally:self.release(z)
        # Unique actual raw words shared across immutable event payloads.
        raw=set();hold=sum(event_cells(e,False)for e in E);self.take(hold)
        def walk(x):
            if type(x)is bytes:raw.add(x)
            elif type(x)is tuple:
                for v in x:walk(v)
        try:
            for e in E:walk(e)
            raw_bytes=sum(map(len,raw));raw_cells=raw_bytes+len(raw)
        finally:self.release(hold)
        cells=len(grammar)+4+len(active)+4*len(R)+raw_cells+sum(len(w)+1 for w in raw_fields)+sum(event_cells(e,False)for e in E)
        cells+=sum(4+pair_cells(p)+(pair_cells(b)if tag==SCALE else 0)for(tag,a,b),p in zip(N,M))
        if cells>self.cap:raise Refused("complete retained input trace geometry")
        self.nodes.clear();self.masses.clear();self.deltas.clear();L.charge(len(N)+len(E)+len(grammar))
        L.release(self.owned-cells);self.owned=0
        receipt=dict(**build_receipt,allocated_nodes=n,terminal_reachable_nodes=k,retained_nodes=len(N),
                     retained_events=len(E),unique_event_raw_byte_payload=raw_bytes,borrowed_raw_field_bytes=sum(map(len,raw_fields)),arena_peak_named_cells=self.peak,
                     retained_named_cells=cells,field_count=len(R),pure_grammar_shadow=pure)
        try:return Trace(N,M,E,R,active,tuple(field_ids),tuple(raw_fields),grammar,source_token,pure,self.A,cells,receipt)
        except BaseException:L.release(cells);raise

class TraceCarrier:
    """One positive event-word measure root at each parser frontier.
    No semantic-state Cartesian products or shared choice history."""
    def __init__(self,R):
        self.R=R;self.field_index=0;self.event_uses=0;self.merges=0;self.scales=0;self.raw=None;self.verify_atoms=False
    def zero(self):return None
    def alive(self,v):return v is not None
    def cells(self,v):return 1 if v is not None else 0
    def merge(self,v,w):
        if v is None:return w
        if w is None:return v
        self.merges+=1;return self.R.sum(v,w)
    def scale(self,v,p):
        if v is None or not p[1]:return None
        self.scales+=1;return self.R.scale(v,p)
    def step(self,v,e):
        if v is None:return None
        self.event_uses+=1
        # Actual atom bytes reconstruct from matching raw span. Capture
        # labels deliberately constant; raw starts retained in event
        # WORD then recovered on semantic replay, not latent parser keys.
        if e[0]=="atom":
            # Default actual providers already certify every atom is
            # a raw match. Unknown provider must prove reconstruction.
            if self.verify_atoms:
                i,q=e[-1];word=e[4];self.R.L.charge(len(word)+1)
                if type(word)is not bytes or q-i!=len(word)or not self.raw.startswith(word,i):raise ValueError("actual atom/span identity")
            e=e[:4]+(None,)+e[5:]
        return self.R.append_event(v,(self.field_index,e))
    def receipt(self):return dict(event_uses=self.event_uses,trace_merges=self.merges,trace_scales=self.scales)

class TraceBuilder:
    """One actual field at a time. No field snapshot, old-prefix array or
    provider retained after .field() returns. One immutable raw field
    reference is retained (logical payload conservatively charged).
    Caller binds actual causal generator update order and source token.
    """
    def __init__(self,A,G,*,dag_cells,source_token,pure_grammar=True):
        if source_token is None or type(pure_grammar)is not bool:raise ValueError("actual input trace provenance")
        self.A=A;self.G=G;self.grammar=G.wire();self.source_token=source_token;self.pure=pure_grammar
        self.R=EventArena(A,dag_cells);self.closed=False
        try:
            self.R.take(len(self.grammar)+4);A.L.charge(len(self.grammar));self.C=TraceCarrier(self.R);self.roots=[];self.ids=[];self.raw_fields=[]
        except BaseException:self.close();raise
    def _check(self):
        if self.closed:raise RuntimeError("closed or failed input trace builder")
    def field(self,spec):
        """Consume actual frozen-at-this-cut RoleProvider synchronously.
        Pure grammar shadow ignores no mixture silently: supplied gate
        must be exactly 1 (or absent); JML Q(w) scored separately.
        Returns actual G(w)/old-byte-law mass interval for this field.
        """
        self._check();A=self.A;G=self.G
        try:
            if any(k in spec for k in ("A","K","initial","carrier","classifier","positions","baseline_events","span_required","baseline_classifier")):raise ValueError("actual fixed raw trace carrier binding")
            M=spec["M"];j=spec["j"];w=spec["w"];ids=G.source_delims if j==0 else G.query_delims
            if type(w)is not bytes or M.templates!=tuple(tuple(t.anchors)for t in G.templates)or M.delimiters!=tuple(G.tok.words[k]for k in ids):raise ValueError("actual same raw grammar field")
            if "capture_provider"in spec and hasattr(spec["capture_provider"],"field")and spec["capture_provider"].field!=M:raise ValueError("actual same RoleProvider geometry")
            if self.pure and spec.get("gate",1)!=1:raise ValueError("pure grammar semantic shadow must not use JML mixture gate")
            # Raw starts become distinct EVENT words before the
            # automaton's one-state merge; capture finish records end.
            # Exact constituent bytes reconstructed only on semantic
            # replay. No enumeration of all complete raw substrings.
            unit=DFA((None,),((0,{}),));D=lambda j,t,s:unit
            old=None if self.pure else canonical_baseline(G,D,positions=True)
            self.C.field_index=len(self.roots);self.C.raw=w
            self.C.verify_atoms=spec.get("capture_provider")is not None and type(spec["capture_provider"])not in(RoleProvider,CaptureProvider)
            # Each field has its own local unit and denominator. Provider
            # may mutate only AFTER this call returns; no retained object.
            try:v=lift_field(A,K=None,initial=0,carrier=self.C,classifier=D,positions=True,span_required=lambda *args:False,baseline_events=old,**spec)
            finally:self.C.raw=None
            if v is None or self.R.masses[v][0]<=0:raise Refused("actual positive grammar shadow mass unresolved")
            self.R.take(5+len(w));self.roots.append(v);self.ids.append(j);self.raw_fields.append(w)
            return self.R.masses[v]
        except BaseException:self.close();raise
    def finish(self,compact=True):
        self._check()
        if not self.roots:raise ValueError("actual complete nonempty input trace")
        try:
            T=self.R.seal_trace(tuple(self.roots),self.ids,self.raw_fields,self.grammar,self.source_token,self.pure,self.C.receipt(),compact)
            self.closed=True;self.roots.clear();self.ids.clear();self.raw_fields.clear();return T
        except BaseException:self.close();raise
    def close(self):
        if not self.closed:
            self.closed=True
            for k in ("roots","ids","raw_fields"):
                v=getattr(self,k,None)
                if v is not None:v.clear()
            self.R.close()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()

class Trace:
    """Immutable local field event measures on one actual input law.
    Their true product with proper semantic kernels is the joint raw
    parse/effect law, and conditional normalization has exact mass1.
    """
    def __init__(self,N,M,E,R,active,field_ids,raw_fields,grammar,token,pure,A,cells,receipt):
        self.nodes=N;self.masses=M;self.events=E;self.roots=R;self.active=active
        self.field_ids=field_ids;self.raw_fields=raw_fields;self.lengths=tuple(map(len,raw_fields));self.grammar_wire=grammar;self.source_token=token;self.pure=pure
        self.A=A;self.cells=cells;self.receipt=receipt;self.field_masses=tuple(M[r]for r in R);self.closed=False
    def _check(self):
        if self.closed:raise RuntimeError("closed actual input trace")
    def bind(self,G,source_token):
        self._check()
        if source_token is not self.source_token or G.wire()!=self.grammar_wire:raise ValueError("actual same input trace law/geometry/provenance")
        return self
    def close(self):
        if not self.closed:
            self.closed=True;self.A.L.release(self.cells);self.nodes=();self.masses=();self.events=();self.roots=();self.active=()
            self.field_masses=();self.grammar_wire=b"";self.source_token=None;self.raw_fields=();self.cells=0
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def _p(self,A,p):return p if A is self.A else A.bound(*p)
    def _order(self,root,L):
        # Active IDs can be sparse in an uncompact trace. Named scratch
        # admitted before actual reachability, independent of raw paths.
        n=4*len(self.active);L.take(n)
        try:
            S=set();todo=[root]
            while todo:
                i=todo.pop();L.charge()
                if i in S:continue
                S.add(i);tag,a,b=self.nodes[i]
                if tag in(SCALE,EVENT):todo.append(a)
                elif tag==SUM:todo.extend((a,b))
            return tuple(sorted(S))
        finally:L.release(n)
    def replay(self,A,carrier,initial,adapt,*,normalize_fields=True,boundary=None):
        """Exact generic event-kernel replay in input order. Local
        UNIT maps to actual entering semantic vector, not a reset.
        Distinct fields share parse node storage but never reuse semantic
        values across different entering states. Carrier is the actual
        proper effect law; adapt(raw_event,L) actual causal event ABI.
        If normalize_fields, multiply at each completed field by its
        actual pure input marginal reciprocal (semantic posterior K_w).
        No JML input loss charged here.
        """
        self._check()
        if type(normalize_fields)is not bool:raise ValueError("actual conditional trace policy")
        L=A.L;borrow=0 if A.L is self.A.L else self.cells;L.take(borrow)
        V=initial;prev=0;work=0;peak=0
        try:
            # On a fresh Limits, trace physical payload borrowed; initial
            # semantic vector and each live node value counted separately.
            n=carrier.cells(V);L.take(n);prev=n
            for f,root in enumerate(self.roots):
                order=self._order(root,L);hold=4*len(order);L.take(hold);live=0
                try:
                    D={};refs=Counter()
                    for i in order:
                        tag,a,b=self.nodes[i]
                        if tag in(SCALE,EVENT):refs[a]+=1
                        elif tag==SUM:refs[a]+=1;refs[b]+=1
                    refs[root]+=1
                    for i in order:
                        tag,a,b=self.nodes[i];L.charge();work+=1
                        if tag==UNIT:q=V;children=()
                        elif tag==SCALE:q=carrier.scale(D[a][0],self._p(A,b));children=(a,)
                        elif tag==SUM:q=carrier.merge(D[a][0],D[b][0]);children=(a,b)
                        elif tag==EVENT:
                            j,e=self.events[b]
                            if j!=f:raise ValueError("actual local field event chronology")
                            q=carrier.step(D[a][0],adapt(f,e,L));children=(a,)
                        else:raise ValueError("actual trace node")
                        m=carrier.cells(q);L.take(m);live+=m;D[i]=(q,m);peak=max(peak,live)
                        for c in children:
                            refs[c]-=1
                            if not refs[c]:
                                v,z=D.pop(c);L.release(z);live-=z
                    q,m=D[root]
                    if len(D)!=1:raise AssertionError("actual local trace last-use")
                    if not carrier.alive(q):raise Refused("actual positive semantic replay absent")
                    if normalize_fields:q=carrier.scale(q,A.div(A.one,self._p(A,self.field_masses[f])))
                    if boundary is not None:q=boundary(q,f)
                    z=carrier.cells(q);L.take(z);L.release(prev);V=q;prev=z
                finally:L.release(live+hold)
            return V,dict(replayed_nodes=work,replay_peak_live_named_cells=peak,conditional_fields=normalize_fields)
        finally:L.release(prev+borrow)
    def replay_program(self,A,P,carrier,initial,*,transform=None,lexical=None,finite=None,normalize_fields=True,boundary=None):
        """Actual lazy raw bindings for arbitrary Program. Full trace
        stores raw-start/end events, not quadratic complete labels."""
        R=RawResolver(self,P,transform,lexical,finite);C=LazyCarrier(A,carrier,R)
        V,stats=self.replay(A,C,C.wrap(initial),lambda f,e,L:(f,e),normalize_fields=normalize_fields,
                            boundary=None if boundary is None else lambda v,i:C.boundary(v,i,boundary))
        return C.done(V),{**stats,**C.receipt()}
    def to_forest(self,A,P,*,source_token,fact_token,dag_cells,transform=None,lexical=None,finite=None,normalize_fields=True,compact=True):
        """Same input trace, arbitrary candidate insert-only write bank.
        Separate fact_token binds actual chosen key transform/classifier
        plus source law. Exact shared outcomes, no input reparse."""
        self.bind(P.G,source_token)
        if fact_token is None:raise ValueError("actual chosen fact/transform provenance")
        if not insert_only(P):raise Refused("actual nonmonotone trace kernel uses direct semantic replay")
        if dag_cells+(0 if A.L is self.A.L else self.cells)>A.L.cells-A.L.live:raise Refused("actual combined trace/semantic forest admission")
        R=Arena(A,dag_cells);F=None
        try:
            w=P.fact_wire();g=P.G.wire();R.take(len(w)+len(g)+4);A.L.charge(len(w)+len(g))
            C=ForestCarrier(A,P,R,tuple({"j":j}for j in self.field_ids));V,stats=self.replay_program(A,P,C,C.initial(),transform=transform,lexical=lexical,finite=finite,normalize_fields=normalize_fields,boundary=C.boundary)
            root=C.finish(V);F=R.seal(root,P,fact_token,w,g,{**C.receipt(),**stats},compact=compact)
            if normalize_fields:
                if not F.mass[0]<=1<=F.mass[1]:raise ArithmeticError("actual proper conditional semantic shadow mass")
                # Exact terminal denominator certificate, not changing
                # cached per-node enclosing intervals.
                F.mass=A.one;F.receipt["input_shadow_mass_certified_one"]=True
            return F
        except BaseException:
            if F is not None:F.close()
            R.close();raise
    def to_direct(self,A,P,*,source_token,transform=None,lexical=None,finite=None,head=None,return_facts=False,observe=True,normalize_fields=True):
        """General exact semantic replay incl delete/replace/readout.
        No forest fact approximation. No repeated input parse."""
        self.bind(P.G,source_token);C=Carrier(A,P)
        V,stats=self.replay_program(A,P,C,C.initial(),transform=transform,lexical=lexical,finite=finite,normalize_fields=normalize_fields)
        if not normalize_fields:
            r=C.conditional(V,head)if observe else {}
            if return_facts or not observe:r.update(C.fact_posterior(V))
        else:
            # Pure conditional K_w has exact total one; directed
            # arithmetic may have wider raw mass, intersect proof.
            r={"input_relative":A.one}
            def checked(Z):
                z=A.sum(x for k,x in Z)
                if not z[0]<=1<=z[1]:raise ArithmeticError("actual normalized semantic shadow")
                return tuple((k,(x[0],min(x[1],A.one[1])))for k,x in Z)
            if observe:
                Z=C.observer_mass(V);r.update(observer_weights=Z,posterior=checked(Z))
                if head is not None:
                    def term(k,x):
                        p=head(k)
                        if not 0<=p[0]<=p[1]<=1:raise ValueError("actual proper semantic head")
                        return A.mul(x,p)
                    q=A.sum(term(k,x)for k,x in Z);r.update(joint_answer_relative=q,conditional_answer=(q[0],min(q[1],A.one[1])))
            if return_facts or not observe:
                Z=C.fact_mass(V);r.update(fact_weights=Z,fact_posterior=checked(Z))
        r["trace_replay"]=stats;return r

class RawResolver:
    """Per-path binding of a capture's actual raw start and end. This
    state exists only in semantic replay, not input parse forest.
    Unknown/custom semantic kernel keeps all starts and raw bytes.
    Actual Program can certify truly unused raw/position demands."""
    def __init__(self,T,P=None,transform=None,lexical=None,finite=None):
        self.T=T;self.P=P;self.actual=type(P)is Program
        self.D=None if P is None else classifier(P,transform,lexical,finite)
    def demand(self,j,t,s):
        if not self.actual:return frozenset((KEY,CLASS,*POSITION))
        P=self.P;d=P.demand.get((j,t))
        return frozenset()if d is None else d[0][s]
    def event(self,f,e,k,L):
        tag,j=e[:2];span=e[-1];P=self.P;w=self.T.raw_fields[f]
        if tag in("raw","atom"):
            if k is not None:raise ValueError("actual sequential raw capture starts")
            t,s=e[2:4];d=self.demand(j,t,s);i,q=span
            if type(i)is not int or not 0<=i<=len(w):raise ValueError("actual raw capture begin")
            k=(f,j,t,s,i)if d.intersection((KEY,CLASS,*POSITION))else None
            if tag=="atom":
                if type(q)is not int or not i<=q<=len(w):raise ValueError("actual atom extent")
                # Actual Program's atom event only observes origin.
                word=b""if self.actual else w[i:q]
                if not self.actual:L.charge(q-i+1)
                e=e[:4]+(word,)+e[5:]
        elif tag=="capture":
            t,s=e[2:4];d=self.demand(j,t,s);i,q=span
            if type(q)is not int or not 0<=q<=len(w):raise ValueError("actual capture end")
            need=bool(d.intersection((KEY,CLASS,*POSITION)))
            if need:
                if k is None or k[:4]!=(f,j,t,s):raise ValueError("actual capture start association")
                if i is not None and i!=k[4]:raise ValueError("actual complete capture span")
                i=k[4]
                if not i<=q:raise ValueError("actual capture ordered span")
            elif k is not None:raise ValueError("actual inactive capture binding")
            raw=b""
            if d.intersection((KEY,CLASS)):
                L.charge(q-i+1);raw=w[i:q]
            v=raw if self.D is None else self.D(j,t,s).classify(raw,L)
            e=e[:4]+(v,(i,q));k=None
        elif k is not None:raise ValueError("actual unfinished raw capture before other event")
        return k,e if P is None or P.positions else e[:-1]

@dataclass(frozen=True)
class LazyMass:
    rows:tuple # actual pending start or None -> proper inner carrier value
    cells:int

class LazyCarrier:
    """Exact direct fallback for all lazy raw bindings. Group only
    identical actual capture start associations; inner carrier then
    independently applies its own certified semantic congruence."""
    def __init__(self,A,C,R):self.A=A;self.L=A.L;self.C=C;self.R=R;self.max_pending=0;self.bound_rows=0
    def zero(self):return LazyMass((),0)
    def alive(self,V):return bool(V.rows)
    def cells(self,V):return V.cells
    def _collect(self,rows,inputs=0):
        L=self.L;D={};n=0;L.take(inputs)
        try:
            for k,x in rows:
                if not self.C.alive(x):continue
                L.charge();self.bound_rows+=1
                if k in D:
                    old=D[k];v=self.C.merge(old,x)
                    if v is not old:
                        m=self.C.cells(v);L.take(m);n+=m;D[k]=v
                        z=self.C.cells(old);L.release(z);n-=z
                else:
                    m=self.C.cells(x)+2+(0 if k is None else len(k));L.take(m);n+=m;D[k]=x
            self.max_pending=max(self.max_pending,len(D));return LazyMass(tuple(D.items()),n)
        finally:
            if callable(getattr(rows,"close",None)):rows.close()
            L.release(n+inputs)
    def wrap(self,x):return self._collect(((None,x),))
    def merge(self,V,W):
        from itertools import chain
        if not V.rows:return W
        if not W.rows:return V
        return self._collect(chain(V.rows,W.rows),V.cells+W.cells)
    def scale(self,V,p):return self._collect(((k,self.C.scale(x,p))for k,x in V.rows),V.cells)
    def step(self,V,event):
        f,e=event
        def rows():
            for k,x in V.rows:
                j,a=self.R.event(f,e,k,self.L);yield j,self.C.step(x,a)
        return self._collect(rows(),V.cells)
    def done(self,V):
        if len(V.rows)!=1 or V.rows[0][0]is not None:raise ValueError("actual terminal completed raw bindings")
        return V.rows[0][1]
    def boundary(self,V,i,f):return self.wrap(f(self.done(V),i))
    def receipt(self):return dict(lazy_binding_rows=self.bound_rows,max_pending_starts_per_vector=self.max_pending)

