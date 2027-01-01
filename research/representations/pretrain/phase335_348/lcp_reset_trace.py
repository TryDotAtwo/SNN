"""Exact reset-streamed correlated effect learning on actual LCP source.

The actual public content-selected physical operation schedule is prepared
once from owner-bound LKS1 + chronological observed y. No observed target
probability is used to select a route; no second old probability observer.
All later numeric passes use the same immutable packed route/old packet.
Each TRUE reset yields one complete positive effect factor; past parameter
likelihoods multiply across roots, log gradients sum. Alias/correlation
inside a reset chunk is retained exactly, not detached or averaged.

Peak source graph/cache follows the largest actual reset chunk (plus packed
route and sparse row evidence); full work includes preparation and every
chunk replay. No automatic speed guarantee or arbitrary partial exclusion.
Generic full Trace remains identical-semantics fallback when permitted.
"""
import sys
from contextlib import closing
from array import array
from hashlib import sha256
from dataclasses import replace
from collections import Counter
from joint_latent_parse import Limits,Arithmetic,Refused
from latent_rule_provenance import Arena
from raw_graph_language import Clock,STOP
from latent_content_schedule import check,Dispatch
from sparse_relative_heads import PackedSource
import latent_stack_effect_circuit as FX
import lsp_row_exposure as EX
import lsp_insertion_shadow as SH
from lsp_support_birth import marks as one_marks,Marks

class Tape:
    """Actual complete source, packed physical selected op IDs. A
    new public content/structural law requires a new preparation.
    Numerical heads/prior/ops can vary under same typed public signature."""
    def __init__(self,M,L,neutral_cp,packet,Q,*,owner_certified=False,old_law_rebound=False):
        if owner_certified is not True or not isinstance(Q,PackedSource)or not Q.valid or Q.L is not L or M.mode or not M.reset or sys.byteorder!="little" or type(Q.y_packet)is not bytes or type(Q.inv_packet)is not bytes or type(Q.source_token)is not bytes or type(Q.old_token)is not bytes:raise ValueError("actual complete immutable reset source")
        check(M,neutral_cp,packet,Q.source_token,owner_certified=True,old_law_rebound=old_law_rebound,old_token=Q.old_token)
        if packet.events!=Q.N or sha256(M.old).digest()!=Q.old_token:raise ValueError("actual same source/old/proper reset law")
        self.M=M;self.contract=M.structural();self.L=L;self.Q=Q;self._columns=(Q.y_packet,Q.inv_packet,Q.y,Q.inv);self.source_token=Q.source_token;self.old_token=Q.old_token;self.H=Arena(L);self.valid=False;self.closed=False;self.events=0;self.fields=0;self.peak_depth=1;self.max_events=0
        w=max(0,len(M.ops)-1).bit_length();code=next((c for c,n in (("B",8),("H",16),("I",32),("Q",64))if w<=n),None)
        if code is None:raise Refused("actual physical op ID packed width")
        self.ops=array(code);self.offsets=array("Q");self.ends=array("Q")
        if self.ops.itemsize*8<w or self.offsets.itemsize!=8 or self.ends.itemsize!=8:raise Refused("actual packed route ABI")
        D=C=None
        try:
            D=Dispatch(M,packet,L);C=Clock(D,L);T=(M.initial,)
            self.H.add(1);self.offsets.append(0)
            for i,y0 in enumerate(Q.y):
                y=int(y0);V=C.features();P=D.dispatch(T,V,y,L);N=M.shape(T,P)
                if N is None:raise ValueError("actual typed routed operation schedule")
                L.charge(1+len(P));self.H.add(1+len(P))
                self.ops.extend(P);self.offsets.append(len(self.ops))
                self.peak_depth=max(self.peak_depth,len(N));r=C.commit(y);T=(M.initial,)if r else N
                if r:
                    self.max_events=max(self.max_events,i+1-(self.ends[-1]if self.ends else 0));self.H.add(1);self.ends.append(i+1)
                self.events+=1
            D.complete();self.fields=C.fields
            if self.events!=Q.N or not self.ends or self.ends[-1]!=self.events or C.fields!=D.fields or C.fields%M.reset or T!=(M.initial,):raise ValueError("actual complete true reset source boundary")
            h=sha256(b"reset-physical-route-v1");h.update(Q.source_token);h.update(Q.old_token);h.update(M.wire())
            for name in ("offsets","ops","ends"):
                A=getattr(self,name);h.update(memoryview(A).cast("B"));n=len(A)
                # Freeze actual immutable bytes; array and bytes may
                # coexist temporarily, charge both record extents.
                self.H.add(n);setattr(self,name,memoryview(A.tobytes()).cast(A.typecode));del A;self.H.drop(n)
            self.receipt=dict(events=self.events,fields=self.fields,resets=len(self.ends),op_calls=len(self.ops),peak_post_event_depth=self.peak_depth,max_segment_events=self.max_events,route_sha256=h.hexdigest(),packed_bytes=sum(len(A)*A.itemsize for A in (self.offsets,self.ops,self.ends)),named=self.H.n)
            self.valid=True
        except BaseException:self.close();raise
        finally:
            if C is not None:C.close()
            if D is not None:D.close()
    def check(self,M):
        if not self.valid or self.closed or M.structural()!=self.contract or not self.Q.valid or self.Q.N!=self.events or self.Q.source_token!=self.source_token or self.Q.old_token!=self.old_token or any(a is not b for a,b in zip(self._columns,(self.Q.y_packet,self.Q.inv_packet,self.Q.y,self.Q.inv))):raise ValueError("actual same complete immutable reset route/old law")
    def close(self):
        if not self.closed:
            self.valid=False;self.closed=True;self.ops=self.offsets=self.ends=();self.H.close();self.Q=None;self._columns=()
    def quote(self):
        self.check(self.M);return dict(self.receipt,segments=len(self.ends),scope="packed actual physical route, true reset epochs")
    def chunks(self,M):
        """Yield only sealed true reset Trace, one live at a time.
        Fresh internal clock is safe: content extraction already bound,
        no features read; each actual chunk has exactly M.reset STOPs.
        Caller must consume all chunks before whole-source claims."""
        self.check(M);i=0
        for e in self.ends:
            e=int(e);P=Replay(self,M,i,e);T=FX.Trace(P,self.L,self.source_token)
            try:
                for j in range(i,e):
                    self.L.charge();y,b=self.Q.row(j);T.add(y,b)
                if P.i!=e or T.segment_events or sum(T.roots.values())!=1 or T.clock.fields!=M.reset:raise ValueError("actual single complete true reset factor")
                T.seal(e-i);yield T
            finally:T.close()
            i=e
        if i!=self.events:raise ValueError("actual complete route replay extent")

class Replay:
    """Only the already verified public physical program, not a
    latent/path-specific trace. Same observed symbols and structural law."""
    features=()
    def __init__(self,T,M,start,end):self.T=T;self.M=M;self.i=start;self.end=end
    def __getattr__(self,n):return getattr(self.M,n)
    def dispatch(self,S,V,y,L):
        i=self.i;T=self.T
        if V or i>=self.end or int(T.Q.y[i])!=y:raise ValueError("actual same complete source symbol chronology")
        a,b=T.offsets[i:i+2];L.charge(1+b-a);P=tuple(T.ops[a:b])
        if self.M.shape(S,P)is None:raise ValueError("actual same typed physical route")
        self.i+=1;return P

def _merge(E,J):
    """Already normalized log cotangents: add complete observed-root
    occurrence contributions; no division or assumed independent rows."""
    A=E.A;E.L.charge(len(J.rows))
    for k,(t,R)in J.rows.items():
        D=E.row(k);D[0]=A.add(D[0],t)
        for z,p in R.items():
            E.L.charge()
            if z in D[1]:D[1][z]=A.add(D[1][z],p)
            else:E.H.add(3);D[1][z]=p
    E.path_visits+=J.path_visits;E.break_visits+=J.break_visits

def _scope(M,ops,scope):
    K=tuple(range(len(M.ops)))if ops is None else tuple(ops)
    if not K or len(set(K))!=len(K)or any(type(i)is not int or not 0<=i<len(M.ops)for i in K)or scope not in("input","physical","auto","both")or scope=="physical"and any(M.ops[i].default is None for i in K):raise ValueError("actual complete physical row exposure menu")
    return K

def expose(T,M,A,*,ops=None,scope="input",owner_certified=False,activation=None):
    """Whole actual source E or one-insertion Shadow. Both exact
    positive complete row AD and source-unused absence only after
    ALL true reset factors. No partial absence inference."""
    if owner_certified is not True or not isinstance(A,Arithmetic)or A.L is not T.L:raise ValueError("actual owner complete reset source exposure")
    T.check(M);K=_scope(M,ops,scope);L=A.L
    if activation is not None:activation.check(M)
    E=EX.Evidence(M,T,A,scope)if activation is None else SH.Shadow(M,T,A,scope,activation);E.offered_ops=frozenset(K)
    srcn=nodes=epochs=maxnodes=0
    try:
        with closing(T.chunks(M)) as chunks:
          for C in chunks:
            J=None
            try:
                if activation is None:J=EX.expose(C,M,A,ops=K,scope=scope,owner_certified=True)
                else:J=SH.expose_shadow(C,M,activation,A,ops=K,scope=scope,owner_certified=True)
                _merge(E,J)
                if activation is not None:E.shadow=A.add(E.shadow,J.shadow)
                n=len(C.nodes);nodes+=n;maxnodes=max(maxnodes,n);srcn+=C.events;epochs+=1
            finally:
                if J is not None:J.close()
        if srcn!=T.events or epochs!=len(T.ends):raise ValueError("actual complete source cotangent coverage")
        E.complete=True;E.receipt=dict(mode="true-reset-stream",events=srcn,epochs=epochs,nodes_rebuilt=nodes,max_chunk_nodes=maxnodes,named=L.receipt());return E
    except BaseException:E.close();raise

def marks(T,M,D,A,*,mixed=False,owner_certified=False):
    """Same original positive count markers across exact independent
    reset factors. Numeric bank/kernel parameters still globally tied.
    Root IDs are chronological global ordinal (not ephemeral node ID)."""
    if owner_certified is not True or A.L is not T.L:raise ValueError("actual whole-source reset mark owner")
    T.check(M);D.check(M);L=A.L;H=Arena(L);Q=[];N=events=nodes=maxnodes=0
    try:
        with closing(T.chunks(M)) as chunks:
          for C in chunks:
            S=one_marks(C,M,D,A,mixed=mixed)
            if len(S.roots)!=1 or S.roots[0].count!=1:raise ValueError("actual complete one-reset root")
            H.add(12);Q.append(replace(S.roots[0],node=N));N+=1;events+=C.events;n=len(C.nodes);nodes+=n;maxnodes=max(maxnodes,n)
        if N!=len(T.ends)or events!=T.events:raise ValueError("actual complete same reset count marker")
        return Marks(T.source_token,T,D,tuple(Q),mixed,dict(mode="true-reset-stream",epochs=N,events=events,nodes_rebuilt=nodes,max_chunk_nodes=maxnodes,named=L.receipt()))
    finally:H.close()

def score(T,M,A,*,owner_certified=False):
    """Actual decoded complete source point, chronological roots align
    with marks. Does not store whole corpus effect matrices."""
    if owner_certified is not True or A.L is not T.L:raise ValueError("actual whole-source reset score owner")
    T.check(M);L=A.L;H=Arena(L);Q=[];events=nodes=maxnodes=0
    try:
        with closing(T.chunks(M)) as chunks:
          for C in chunks:
            R=FX.stream(C,M,A)
            if len(R.segments)!=1 or R.segments[0][1]!=1:raise ValueError("actual complete single reset source point")
            H.add(3);Q.append(R.segments[0]);events+=C.events;n=len(C.nodes);nodes+=n;maxnodes=max(maxnodes,n)
        if len(Q)!=len(T.ends)or events!=T.events:raise ValueError("actual complete same reset source point")
        return FX.Result(T.source_token,tuple(Q),"true-reset-stream",dict(events=events,epochs=len(Q),nodes_rebuilt=nodes,max_chunk_nodes=maxnodes,named=L.receipt()))
    finally:H.close()

