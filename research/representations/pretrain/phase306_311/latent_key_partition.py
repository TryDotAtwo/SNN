"""Exact packed source equality partitions for dynamic public key memory.

One actual causal Feature Clock pass. Each reset epoch stores only
canonical first-occurrence equality IDs, with missing=0; raw Feature
values discarded at reset. Conjunction is partition meet by actual
pair IDs, no lexical ontology. Identical source partitions imply
identical key lifetimes. For the actual single-route unit skeleton
(root push, node push, binary node reduce, no other public operation),
identical encoded operation schedules imply identical source likelihood
for ANY common typed latent kernel/head parameters, not future histories.

Adaptive: singleton partitions first; only explicit changed refinements
admitted by owner. Unvisited partitions are deferred, not excluded.
No data access or execution in this library.
"""
from dataclasses import dataclass
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
from causal_native_package import u,index
from raw_graph_language import Clock,STOP
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from latent_stack_keyed import Route

@dataclass(frozen=True)
class Chunk:
    n:int
    width:int
    data:bytes
    def __iter__(self):
        if not self.width:
            yield from (0 for _ in range(self.n));return
        z=k=i=0;mask=(1<<self.width)-1
        for _ in range(self.n):
            while k<self.width:z|=self.data[i]<<k;i+=1;k+=8
            yield z&mask;z>>=self.width;k-=self.width
        if z:raise ArithmeticError("actual canonical packed key padding")
    @property
    def cells(self):return 3+len(self.data)

def pack(A,L):
    w=max(A,default=0).bit_length();n=len(A);L.charge(n)
    if not w:return Chunk(n,0,b"")
    z=k=0;Q=bytearray()
    for x in A:
        z|=x<<k;k+=w
        while k>=8:Q.append(z&255);z>>=8;k-=8
    if k:Q.append(z)
    return Chunk(n,w,bytes(Q))

@dataclass(frozen=True)
class Column:
    chunks:tuple
    @property
    def cells(self):return 1+sum(c.cells for c in self.chunks)

class Tape:
    """Actual complete owner-origin natural raw chronology receipt.
    Caller feeds byte/STOP, no old probability or answer. Declared
    reset semantics are exactly same as decoded candidate's Clock."""
    def __init__(self,M,L,source_token,*,include_symbol=True):
        if source_token is None:raise ValueError("actual source token")
        self.M=M;self.L=L;self.source_token=source_token;self.refs=tuple(range(-int(include_symbol),len(M.features)));self.C=Clock(M,L);self.H=Arena(L);self.S=Arena(L);self.maps=[{}for _ in self.refs];self.rows=[[]for _ in self.refs];self.out=[[]for _ in self.refs];self.epochs=[];self.events=0;self.n=0;self.sealed=False;self.valid=True
        try:self.H.add(3*len(self.refs))
        except BaseException:self.close();raise
    def _end(self,reset):
        if not self.n:return
        for Q,A in zip(self.out,self.rows):
            n=len(A);w=max(A,default=0).bit_length();self.H.add(3+(n*w+7)//8);Q.append(pack(A,self.L));A.clear()
        self.H.add(2);self.epochs.append((self.n,bool(reset)));self.n=0
        for D in self.maps:D.clear()
        self.S.close()
    def add(self,y):
        if not self.valid or self.sealed or type(y)is not int or not 0<=y<=STOP:raise ValueError("actual raw input event")
        try:
            V=self.C.features();L=self.L
            for i,D,A in zip(self.refs,self.maps,self.rows):
                w=u(y)if i<0 else V[i];L.charge()
                if w is None:z=0
                else:
                    z=D.get(w)
                    if z is None:
                        self.S.add(2+len(w));z=len(D)+1;D[w]=z
                self.S.add(1);A.append(z)
            self.events+=1;self.n+=1
            if self.C.commit(y):self._end(True)
        except BaseException:self.valid=False;raise
    def seal(self,expected_events):
        if not self.valid or self.sealed or self.events!=expected_events or self.events<1:raise ValueError("actual complete input extent")
        try:
            self._end(False);self.columns=tuple(Column(tuple(Q))for Q in self.out);self.out.clear();self.C.close();self.epochs=tuple(self.epochs);self.sealed=True;return self
        except BaseException:self.close();raise
    def column(self,ref):
        if not self.valid or not self.sealed:raise ValueError("actual sealed source equality tape")
        return self.columns[self.refs.index(ref)]
    def close(self):
        self.valid=False;self.C.close();self.H.close();self.S.close();self.maps.clear();self.rows.clear();self.out.clear()
        if hasattr(self,"columns"):self.columns=()
    def receipt(self):return dict(events=self.events,epochs=len(self.epochs),columns=len(self.refs),cells=self.H.n)

def refine(A,B,L,H):
    """Exact complete conjunction of canonical equality columns.
    H owner scratch is held until returned Column is admitted; no
    partial key equality state interpreted as missing."""
    if len(A.chunks)!=len(B.chunks):raise ValueError("actual same reset-epoch source")
    if A==B:return A
    Q=[]
    for a,b in zip(A.chunks,B.chunks):
        if a.n!=b.n:raise ValueError("actual same source epoch")
        D={};R=[];S=Arena(L)
        try:
            for x,y in zip(a,b):
                L.charge();z=0
                if x and y:
                    k=x,y;z=D.get(k)
                    if z is None:S.add(3);z=len(D)+1;D[k]=z
                S.add(1);R.append(z)
            w=max(R,default=0).bit_length();H.add(3+(len(R)*w+7)//8);Q.append(pack(R,L))
        finally:S.close()
    return Column(tuple(Q))

@dataclass(frozen=True)
class Schedule:
    digest:bytes
    ordinal:int # actual source-local exact equality class, not CP
    @property
    def cells(self):return 34

def _ops(c,L):
    A=Arena(L);D={};T=[]
    try:
        for k in c:
            L.charge()
            if not k:yield 0;continue
            j=D.get(k)
            if j is None:
                z=2 if T else 1;A.add(2);D[k]=len(T);T.append(k);yield z
            else:
                d=len(T)-j-1
                for v in T[j+1:]:L.charge();del D[v];A.drop(2)
                del T[j+1:];yield 2+d if d else 0
    finally:A.close()

def same_schedule(A,B,L):
    """Exact streaming comparison of actual operation words. Digest
    is only a bucket hint: every equality candidate verified, even
    under arbitrary hash collision. Same source epoch extent required."""
    if len(A.chunks)!=len(B.chunks):return False
    for a,b in zip(A.chunks,B.chunks):
        if a.n!=b.n:return False
        X,Y=_ops(a,L),_ops(b,L)
        try:
            if any(x!=y for x,y in zip_longest(X,Y,fillvalue=-1)):return False
        finally:X.close();Y.close()
    return True

def geometry(C,L,H):
    """Exact source structural receipt for actual generated unit
    single-key model. 0=identity(no op,missing or top match), 1=root
    push, 2=node push, 2+d=d applications of shared node reducer.
    Hash only indexes likely equal schedules, never proves equality.
    Do not retain O(number of raw events) duplicate schedule bytes."""
    N=Counter();J=Counter();Z=sha256();H.add(34)
    for c in C.chunks:
        A=Arena(L);D={};T=[];B=[];last=None;run=0;Z.update(u(c.n))
        def emit(k):
            nonlocal last,run
            if k==last:run+=1;return
            if run:Z.update(u(last)+u(run))
            last=k;run=1
        try:
            for p,k in enumerate(c):
                L.charge();N["node_read"if T else"root_read"]+=1;N["sum_prebyte_depth"]+=len(T)
                if not k:N["inactive"]+=1;emit(0);continue
                j=D.get(k)
                if j is None:
                    emit(2 if T else 1);A.add(3);D[k]=len(T);T.append(k);B.append(p);N["pushes"]+=1;N["peak_keys"]=max(N["peak_keys"],len(T))
                else:
                    d=len(T)-j-1;emit(2+d if d else 0);J[d+1]+=1;N["returns"]+=1;N["nonlocal_returns"]+=int(d>0);N["retired"]+=d
                    N["max_return_arity"]=max(N["max_return_arity"],d+1);N["same_key_elapsed_sum"]+=p-B[j];N["max_same_key_elapsed"]=max(N["max_same_key_elapsed"],p-B[j])
                    for k,b in zip(T[j+1:],B[j+1:]):
                        L.charge();del D[k];A.drop(3);N["retired_lifetime_sum"]+=p-b
                    del T[j+1:];del B[j+1:]
            if run:Z.update(u(last)+u(run))
            N["epoch_end_open"]+=len(T);N["epoch_end_lifetime_sum"]+=sum(c.n-b for b in B)
        finally:A.close()
    return Z.digest(),dict(N,return_arity=tuple(sorted(J.items())))

@dataclass(frozen=True)
class Candidate:
    id:int
    refs:tuple
    route:Route
    price:int
    partition:Column
    schedule:Schedule
    geometry:dict

class Catalog:
    """Canonical SOURCE partition and latent schedule quotient. Each
    class retains the cheapest actual offered route price; not a claim
    of globally minimal physical expression over all unvisited ref sets.
    branch refines only explicitly admitted class/feature pair.
    Same partition unchanged by extra feature is a true absorbing fact
    for every later conjunction on this source, not future histories."""
    def __init__(self,T,*,record_cap,price=None,physical_cap=None):
        if not T.valid or not T.sealed or type(record_cap)is not int or record_cap<1 or physical_cap is not None and(type(physical_cap)is not int or physical_cap<0):raise ValueError("actual sealed partition/source bounds")
        self.T=T;self.L=T.L;self.A=Arena(T.L);self.cap=record_cap;self.price=price;self.physical_cap=physical_cap;self.P={};self.S={};self.buckets={};self.items=[];self.tried=set();self.stats=Counter();self.reason=None
    def _offer(self,refs,C,*,borrowed=False):
        r=Route(0,refs);p=len(r.wire())if self.price is None else self.price(r)
        if type(p)is not int or p<0:raise ValueError("actual candidate physical code price")
        if self.physical_cap is not None and p>self.physical_cap:
            self.stats["over_price"]+=1;return None
        j=self.P.get(C)
        if j is not None:
            self.stats["same_partition"]+=1;a=self.items[j]
            if (p,r.wire())<(a.price,a.route.wire()):
                self.items[j]=Candidate(j,refs,r,p,a.partition,a.schedule,a.geometry)
                self._schedule(self.items[j])
            return self.items[j]
        if len(self.items)>=self.cap:raise Refused("actual source partition class records")
        H=Arena(self.L)
        try:
            digest,g=geometry(C,self.L,H);Z=None
            for K in self.buckets.get(digest,()):
                if same_schedule(self.items[K].partition,C,self.L):
                    Z=self.items[K].schedule;self.stats["same_schedule"]+=1;break
            j=len(self.items);new=Z is None
            if new:Z=Schedule(digest,j)
            self.A.add(4+len(refs)+(0 if borrowed else C.cells)+(Z.cells if new else 0))
            if new:self.buckets.setdefault(digest,[]).append(j)
            a=Candidate(j,refs,r,p,C,Z,g);self.P[C]=j;self.items.append(a);self._schedule(a);self.stats["new_partition"]+=1;return a
        finally:H.close()
    def _schedule(self,a):
        j=self.S.get(a.schedule)
        if j is None or(a.price,a.route.wire())<(self.items[j].price,self.items[j].route.wire()):self.S[a.schedule]=a.id
    def singletons(self):
        try:
            for i,C in zip(self.T.refs,self.T.columns):
                self._offer((i,),C,borrowed=True);self.stats["singleton_attempted"]+=1
        except Refused as e:self.reason=str(e)
        return self
    def branch(self,j,ref):
        a=self.items[index(j,len(self.items))]
        if ref not in self.T.refs:raise ValueError("actual declared key feature")
        if ref in a.refs:return a
        k=a.id,a.refs,ref
        if k in self.tried:return None
        H=Arena(self.L)
        try:
            C=refine(a.partition,self.T.column(ref),self.L,H)
            if C==a.partition:
                self.stats["unchanged_refinement"]+=1;z=a
            else:z=self._offer(tuple(sorted(a.refs+(ref,))),C)
            self.A.add(2+len(a.refs));self.tried.add(k);return z
        except Refused as e:self.reason=str(e);return None
        finally:H.close()
    def offers(self,*,distinct_schedule=True):
        if not self.T.valid:raise ValueError("actual borrowed equality tape lifetime")
        A=(self.items[j]for j in self.S.values())if distinct_schedule else iter(self.items)
        return tuple(sorted(A,key=lambda a:(a.price,a.route.wire())))
    def receipt(self):
        return dict(self.stats,source=self.T.receipt(),partitions=len(self.P),schedules=len(self.S),explicit_branches=len(self.tried),reason=self.reason,
                    singleton_complete=self.stats["singleton_attempted"]==len(self.T.refs),retained_catalog_cells=self.A.n,
                    complete_scope="actual admitted singletons+explicit changed refinements; other subsets deferred")
    def close(self):self.P.clear();self.S.clear();self.buckets.clear();self.items.clear();self.tried.clear();self.A.close()

def compact_features(M,route):
    """All-history exact dead feature/SpanBank dependency removal for
    one neutral keyed route. Only explicit Feature tag7 consumes the
    pure SpanBank; implicit capture transformation routes are not
    consulted by this actual Clock. Earlier-call DAG retained,
    physical references recoded. No source-based semantic assumption."""
    from raw_graph_language import Feature
    from learned_span_operations import Expr,Operation,SpanBank
    F=set(i for i in route.refs if i>=0)|{i for i,w in route.tests};P=set()
    def calls(e):
        if e.kind==6:
            j=e.args[0]
            if j not in P:P.add(j);calls(M.bank.ops[j].expr)
        for x in e.args:
            if isinstance(x,Expr):calls(x)
    Q=list(F)
    while Q:
        i=Q.pop();f=M.features[i]
        if f.tag==7:
            op,A=f.args
            if op not in P:P.add(op);calls(M.bank.ops[op].expr)
            for j in A:
                if j not in F:F.add(j);Q.append(j)
    O=tuple(sorted(P));J={j:i for i,j in enumerate(O)}
    def ren(e):
        A=tuple(ren(x)if isinstance(x,Expr)else x for x in e.args)
        if e.kind==6:A=(J[A[0]],)+A[1:]
        return Expr(e.kind,A)
    B=SpanBank(M.G,tuple(Operation(M.bank.ops[j].arity,ren(M.bank.ops[j].expr))for j in O),())
    W=tuple(sorted(F));I={j:i for i,j in enumerate(W)};A=[]
    for j in W:
        f=M.features[j]
        if f.tag==7:
            o,V=f.args;f=Feature(f.namespace,7,(J[o],tuple(I[i]for i in V)))
        A.append(f)
    r=Route(route.namespace,tuple(i if i<0 else I[i]for i in route.refs),route.symbol,tuple((I[i],w)for i,w in route.tests))
    return B,tuple(A),r

def materialize(M,route):
    """Actual physically minimized dependency bank neutral candidate.
    Same single-route key/latent operation schedule, even off-source.
    No raw law gain (neutral), exact complete CP pays its full bytes."""
    from latent_stack_keyed import neutral_model
    B,F,R=compact_features(M,route)
    return neutral_model(M.old,B,F,R,reset=M.reset,segment_limit=M.segment_limit)

def _program(code):
    return ()if code==0 else (0,)if code==1 else (1,)if code==2 else (2,)*(code-2)

def programs(T,a):
    """Exact actual selected source operation IDs and reset after event.
    No Feature replay. Valid for generated unit skeleton and arbitrary
    lifted numerical row/type-axis candidates with same public policy
    and operation input/output TYPE IDs. No source schedule IDs are
    included in the deployed model."""
    if not T.valid or not T.sealed or len(a.partition.chunks)!=len(T.epochs):raise ValueError("actual complete same-source partition")
    for c,(n,reset)in zip(a.partition.chunks,T.epochs):
        if c.n!=n:raise ValueError("actual same epoch extent")
        for j,code in enumerate(_ops(c,T.L)):yield _program(code),bool(reset and j+1==n)

@dataclass(frozen=True)
class Packet:
    """Private source-only reusable operation schedule receipt. Bind
    actual source token and exact neutral CP digest independently.
    Payload RLE actual code, run length, positive full event extent.
    No raw source bytes, target labels or future inference lookup."""
    source:bytes
    neutral:bytes
    epochs:tuple # (event count,reset after last,canonical RLE)
    @property
    def events(self):return sum(n for n,r,w in self.epochs)
    def wire(self):
        from causal_native_package import blob
        return b"LKS1"+blob(self.source)+blob(self.neutral)+u(len(self.epochs))+b"".join(u(n)+bytes((int(r),))+blob(w)for n,r,w in self.epochs)
    @classmethod
    def read(cls,w,source,neutral_cp,*,expected_events=None):
        from causal_native_package import Reader,finish
        R=Reader(w)
        if R.raw(4)!=b"LKS1":raise ValueError("actual private schedule receipt")
        a,b=R.blob(),R.blob();Q=[]
        if a!=source or b!=sha256(neutral_cp).digest():raise ValueError("actual same immutable source and neutral CP")
        m=R.uint()
        if not m:raise ValueError("actual nonempty private schedule")
        for i in range(m):
            n,r,z=R.uint(),R.raw(1)[0],R.blob()
            if not n or r>1 or not r and i+1!=m:raise ValueError("actual source epoch extent")
            C=Reader(z);q=0;last=None;depth=0;V=[]
            while C.i<len(C.z):
                k,l=C.uint(),C.uint()
                if not l or k==last:raise ValueError("actual canonical operation-word run")
                if k==1:
                    if depth or l!=1:raise ValueError("actual root push")
                    depth=1
                elif k==2:
                    if not depth:raise ValueError("actual node push")
                    depth+=l
                elif k>2:
                    d=(k-2)*l
                    if depth<=d:raise ValueError("actual retained matching ancestor")
                    depth-=d
                q+=l;last=k;V.append(u(k)+u(l))
            if q!=n or b"".join(V)!=z:raise ValueError("actual complete canonical schedule epoch")
            Q.append((n,bool(r),z))
        P=cls(a,b,tuple(Q));finish(R,P.wire())
        if expected_events is not None and P.events!=expected_events:raise ValueError("actual complete declared source event extent")
        return P
    def programs(self):
        from causal_native_package import Reader
        for n,r,w in self.epochs:
            C=Reader(w);j=0
            while C.i<len(C.z):
                k,l=C.uint(),C.uint();P=_program(k)
                for _ in range(l):
                    j+=1;yield P,bool(r and j==n)

def packet(T,a,source,neutral_cp):
    """Owner-certified actual selected Candidate from Catalog; source
    immutable token bytes must match T.source_token. Full decoded
    neutral CP independently produced by materialize(T.M,a.route)."""
    if not T.valid or not T.sealed or len(T.epochs)!=len(a.partition.chunks)or any(c.n!=n for c,(n,r)in zip(a.partition.chunks,T.epochs))or type(source)is not bytes or source!=T.source_token or neutral_cp!=materialize(T.M,a.route).wire():raise ValueError("actual same source and paid neutral structure")
    A=Arena(T.L);Q=[]
    try:
        for c,(n,r)in zip(a.partition.chunks,T.epochs):
            z=bytearray();last=None;run=0
            for k in _ops(c,T.L):
                if k==last:run+=1;continue
                if run:
                    w=u(last)+u(run);A.add(len(w));z.extend(w)
                last=k;run=1
            if run:
                w=u(last)+u(run);A.add(len(w));z.extend(w)
            A.add(3);Q.append((n,r,bytes(z)))
        return Packet(source,sha256(neutral_cp).digest(),tuple(Q))
    finally:A.close()

def full_feature_base(old,bank,features,*,reset,segment_limit):
    """Actual neutral feature Clock source for geometry ONLY. Every
    candidate is priced by materialize on its complete compact typed
    operation model, not this shared acquisition feature bank."""
    import latent_stack_language as LSP
    return LSP.Model(old,bank,features,reset,segment_limit,(LSP.Type(()),),0,LSP.Tickets(((0,1),)),(LSP.Head(LSP.Emission(1)),),(),(),())

