"""Directed exact persistent BPM1 source factor runtime.

Actual portable decoded Program/Provider gates, optional same-source
strong BOP nested old group-mass view. No old observer, raw loader,
training optimizer or future-aware online policy. Source-only offline
barren/last-use pruning; exact direct dense/sparse components, then
optional existing native arithmetic-circuit compiler on refusal.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from time import perf_counter
from persistent_broad_roles import Model,source_gates
from broad_categorical_roles import tuple_index
from predictive_state_operations import Refused,ticks

ZERO=(F(0),F(0));ONE=(F(1),F(1))
def deadline(end):
    if perf_counter()>=end:raise Refused("actual persistent factor deadline")
def add(a,b,L):return L.add(a[0],b[0]),L.add(a[1],b[1])
def mul(a,b,L):return L.mul(a[0],b[0]),L.mul(a[1],b[1])
def scale(a,r,L):return L.mul(a[0],r),L.mul(a[1],r)
def total(A,L):
    z=ZERO
    for a in A:z=add(z,a,L)
    return z
def count_cap(D,cap):
    z=1
    for d in D:
        if not d:return 0
        if d>cap//z:return cap+1
        z*=d
    return z
def coordinates(i,D):
    r=[0]*len(D)
    for j in range(len(D)-1,-1,-1):i,r[j]=divmod(i,D[j])
    if i:raise ValueError("actual dense mixed radix")
    return tuple(r)

def neutral_target(M,r):
    return r.role is not None and r.gate.op is None and tuple(r.gate.prior)==tuple(M.channels[M.roles[r.role].channel].prior)

class Unaries:
    """Exact actual nested source/group mass binding. Default binary
    same-mask fair channel only (actual Source.group_mass corrects
    accepted BOP odds monotonically). Other carriers supply an actual
    independently bound positive relative unary callback."""
    def __init__(self,M,S,L,other=None,records=None):
        if M.old!=S.old_cp:raise ValueError("actual same nested old source")
        self.M=M;self.S=S;self.L=L;self.other=other;self.cache={};self.calls=0;self.cap=records;self.named=0
    def reset(self):self.cache.clear();self.named=0
    def get(self,r):
        i=r.gate.id
        if i in self.cache:return self.cache[i]
        if r.role is None:raise ValueError("unobserved gate has no old emitted mass")
        C=self.M.channels[self.M.roles[r.role].channel];L=self.L
        if self.other is not None:w=self.other(r,C)
        elif C.binary_set:
            q=self.S.group_mass(r.pos,C.groups[0]);a,b=C.set_mean(r.byte,q)
            w=((L.add(1,a),L.add(1,b)),(L.add(1,-b),L.add(1,-a)))
        else:raise Refused("actual other channel needs its complete directed grouped transport")
        w=tuple(tuple(map(L.checked,v))for v in w)
        if len(w)!=C.K or any(not 0<=a<=b<=L.div(1,p)for (a,b),p in zip(w,C.prior)):
            raise ValueError("actual proper directed carrier unary")
        q=total((scale(v,p,L)for v,p in zip(w,C.prior)),L)
        if not q[0]<=1<=q[1]:raise ValueError("actual neutral prior/channel mass enclosure")
        z=1+2*len(w)
        if self.cap is None or self.named+z<=self.cap:self.cache[i]=w;self.named+=z
        self.calls+=1;L.work(1,self.named,"actual cached source carrier unary")
        return w

class GraphCollector:
    """Causal lifetime + exact normalized barren source graph collector.
    Keep ancestors of currently live latent objects and all actual
    nonneutral scored targets. On actual dead leaf, decrement parent
    references recursively. At external reset all live roots release;
    remaining graph is the coupled likelihood-root ancestry (also
    covers both control-mode state/score ancestries). No future labels.
    """
    def __init__(self,M,L,cap,end):
        self.M=M;self.L=L;self.cap=cap;self.end=end;self.D={};self.refs={};self.live=set();self.roots=set();self.named=0;self.peak=0
    def add(self,r):
        V=r.gate;P=V.parents();n=8+len(P)+sum(len(a.ids)+1 for a in V.args)+len(r.drop)
        if V.id in self.D or any(v not in self.live for v in P):raise ValueError("actual live persistent parent")
        if self.named+n>self.cap:raise Refused("actual retained causal ancestry graph cap")
        self.D[V.id]=(r,P,n);self.refs[V.id]=0;self.live.add(V.id);self.named+=n
        for v in P:self.refs[v]+=1
        if r.role is not None and not neutral_target(self.M,r):self.roots.add(V.id)
        self.peak=max(self.peak,self.named);self.L.work(n,self.named,"actual sparse retained gate ancestry")
    def prune(self,Q):
        while Q:
            deadline(self.end);v=Q.pop()
            if v in self.live or v in self.roots or self.refs.get(v,0):continue
            if v not in self.D:continue
            r,P,n=self.D.pop(v);del self.refs[v];self.named-=n
            for x in P:
                self.refs[x]-=1
                if self.refs[x]<0:raise AssertionError("actual gate dependency reference conservation")
                if not self.refs[x]and x not in self.live and x not in self.roots:Q.append(x)
            self.L.work(1+len(P),self.named,"actual barren gate retirement")
    def drop(self,ids):
        Q=[]
        for v in ids:
            if v not in self.live:raise ValueError("actual latent atomic alias retirement")
            self.live.remove(v);Q.append(v)
        self.prune(Q)
    def finish(self):
        self.drop(tuple(self.live))
        A=tuple(self.D[v][0]for v in sorted(self.D))
        self.D.clear();self.refs.clear();self.roots.clear();self.named=0
        return A

def doc_packets(M,S,L,gate_cap,ref_cap,records_cap,end,producer=None,telemetry=None):
    """Complete decoded public source stream, retained only actual
    score-root ancestry plus currently possible live ancestors.
    Default owner's exact source_gates does not replay old probabilities.
    Alternate producer must explicitly bind decoded model/source and
    certify complete stream at exhaustion (trusted source generator,
    not arbitrary user-provided incomplete factor rows).
    """
    if type(records_cap)is not int or records_cap<1:raise ValueError("actual graph record cap")
    if producer is None:rows=source_gates(M,S,L,gate_cap,ref_cap)
    else:
        if not callable(getattr(producer,"bind",None))or not callable(getattr(producer,"require_complete",None)):
            raise ValueError("actual independently bound complete gate producer required")
        producer.bind(M.wire(),S.old_cp,S.tape.raw,tuple(S.O))
        rows=producer(M,S,L,gate_cap,ref_cap)
    tele=defaultdict(int)if telemetry is None else telemetry
    d0=-1;G=None;next_id=0;pos=-1;target=0;committed=True
    for r in rows:
        deadline(end)
        if type(r.doc)is not int or not 0<=r.doc<len(S.raw)or not S.O[r.doc]<=r.pos<S.O[r.doc+1]:raise ValueError("actual gate source document position")
        if r.doc!=d0:
            if r.doc<=d0 or not committed:raise ValueError("actual complete source invocation at document reset")
            if G is not None:
                A=G.finish();tele["graph_peak_records"]=max(tele["graph_peak_records"],G.peak)
                if A:yield d0,A
            d0=r.doc;G=GraphCollector(M,L,records_cap,end);next_id=0;pos=-1;target=0;committed=True;tele["gate_documents"]+=1
        if r.pos!=pos:
            if not committed or not pos<r.pos:raise ValueError("actual chronological persistent invocation")
            pos=r.pos;target=0;committed=False
        V=r.gate
        if V is None:
            if committed or target!=1 or r.role is not None:raise ValueError("actual complete atomic handle commit")
            committed=True
        else:
            if committed or V.id!=next_id or any(v not in G.live for v in V.parents()):raise ValueError("actual fresh causal gate and live parents")
            next_id+=1;tele["gates"]+=1
            if r.role is not None:
                if not 0<=r.role<len(M.roles)or r.byte!=S.raw[r.doc][r.pos-S.O[r.doc]] or V.dim!=M.channels[M.roles[r.role].channel].K:
                    raise ValueError("actual emitted gate/channel/source byte")
                target+=1;tele["targets"]+=1
                if target!=1:raise ValueError("actual single target emission per invocation")
            elif r.byte is not None:raise ValueError("internal gate is unobserved")
            G.add(r)
        G.drop(r.drop)
    if not committed:raise ValueError("actual incomplete final persistent invocation")
    if G is not None:
        A=G.finish();tele["graph_peak_records"]=max(tele["graph_peak_records"],G.peak)
        if A:yield d0,A
    if producer is not None:producer.require_complete()

def retained(M,A,mode,L):
    """Eliminate barren normalized factors before any mass queries.
    Coupled: ancestor closure of actual potentially nonneutral
    emitted factors. Controls: each earlier target's stored state is
    an independent replacement prior, NOT its scored conditional.
    Internal pre/post gates remain actual correlated state transitions.
    """
    D={r.gate.id:r for r in A};roots={i for i,r in D.items()if r.role is not None and not neutral_target(M,r)}
    keep=set(roots);q=list(roots);done=set()
    while q:
        i=q.pop()
        if i in done:continue
        done.add(i);r=D[i]
        P=r.gate.parents()if not mode or r.role is None or i in roots else()
        for v in P:
            if v not in D or v>=i:raise ValueError("actual complete causal factor ancestry")
            keep.add(v);q.append(v)
        L.work(1+len(P),len(done)+len(keep),"actual normalized barren factor ancestry")
    B=tuple(r for r in A if r.gate.id in keep)
    return B,roots

def uses(B,roots,mode):
    D={r.gate.id:j for j,r in enumerate(B)}
    for j,r in enumerate(B):
        P=r.gate.parents()if not mode or r.role is None or r.gate.id in roots else ()
        for v in P:
            if v not in D:raise ValueError("actual retained factor ancestor")
            D[v]=j
    R=defaultdict(list)
    for v,j in D.items():R[j].append(v)
    return R

def tighten(B,L):
    """Marginal extrema of normalized simplex box (all actual states
    represented, omitted sparse states proven zero upper). No new law."""
    z=total(B,L)
    if not z[0]<=1<=z[1]:raise ValueError("actual normalized component enclosure")
    return tuple((max(a,L.add(1,-L.add(z[1],-b))),min(b,L.add(1,-L.add(z[0],-a))))for a,b in B)

@dataclass
class Component:
    ids:tuple
    dims:tuple
    data:object   # dense list or sparse dict assignment->box, private
    dense:bool
    unit:bool     # actual summed mass is identically 1 by semantics
    support:int
    @property
    def named(self):
        return 2*len(self.ids)+(2*len(self.data)if self.dense else (2+len(self.ids))*len(self.data))
    def items(self):
        if self.dense:
            for j,b in enumerate(self.data):
                if b[1]:yield coordinates(j,self.dims),b
        else:yield from self.data.items()
    def boxes(self):
        return self.data if self.dense else self.data.values()

class Build:
    def __init__(self,E,ids,dims,bound,scratch=0):
        self.E=E;self.ids=ids;self.dims=dims;self.meta=2*len(ids);self.scratch=scratch;room=E.cap-E.named-self.meta-scratch
        if room<0:raise Refused("actual persistent component metadata")
        n=count_cap(dims,room//2);densebytes=2*n
        sparsebytes=(2+len(ids))*bound
        self.dense=n<=room//2 and densebytes<=sparsebytes
        self.data=[ZERO]*n if self.dense else {}
        E.check(self.named+self.scratch)
    @property
    def named(self):return self.meta+(2*len(self.data)if self.dense else (2+len(self.ids))*len(self.data))
    def add(self,x,b):
        if not b[1]:return
        if self.dense:
            j=tuple_index(x,self.dims);self.data[j]=add(self.data[j],b,self.E.L)
        else:
            a=self.data.get(x)
            if a is None:self.E.check(self.named+self.scratch+2+len(self.ids));self.data[x]=b
            else:self.data[x]=add(a,b,self.E.L)
    def finish(self,unit):
        if unit:
            # Compute all exact complement bounds against original
            # endpoint totals; update in place to avoid duplicate table.
            E=self.E;L=E.L;z=total(self.data if self.dense else self.data.values(),L)
            if not z[0]<=1<=z[1]:raise ValueError("actual proper component box")
            def f(v):
                a,b=v;return max(a,L.add(1,-L.add(z[1],-b))),min(b,L.add(1,-L.add(z[0],-a)))
            if self.dense:
                for j,v in enumerate(self.data):self.data[j]=f(v)
            else:
                dead=[]
                for j,v in self.data.items():
                    b=f(v);self.data[j]=b
                    if not b[1]:
                        E.check(self.named+self.scratch+len(dead)+1);dead.append(j)
                for j in dead:del self.data[j]
        n=sum(bool(v[1])for v in self.data)if self.dense else len(self.data)
        self.E.L.work(len(self.data),self.E.named+self.named,"actual complete component support count")
        C=Component(self.ids,self.dims,self.data,self.dense,unit,n)
        self.E.check(C.named);self.E.stats["dense_builds"if self.dense else"sparse_builds"]+=1
        return C

class Engine:
    """Generic exact mathematical component factor runtime, using
    checked rational interval arithmetic. No mean-field factorization:
    distinct components are ACTUALLY independent in decoded graph.
    Sparse omission only exact zero upper. Actual full vs support-derived
    packed cells choose representation, physical hard AS external.
    """
    def __init__(self,L,bits,records,end,mode):
        if type(records)is not int or records<1:raise ValueError("actual component capacity")
        self.L=L;self.bits=bits;self.cap=records;self.end=end;self.mode=mode
        self.C={};self.owner={};self.named=0;self.lo=0;self.hi=0;self.stats=defaultdict(int)
    def check(self,extra=0):
        deadline(self.end)
        if self.named+extra>self.cap:raise Refused("actual simultaneous persistent component payload")
        self.stats["peak_records"]=max(self.stats["peak_records"],self.named+extra)
    def install(self,C):
        self.check(C.named)
        if any(x in self.owner for x in C.ids):raise ValueError("actual disjoint finite components")
        k=C.ids[0];self.C[k]=C;self.named+=C.named
        for x in C.ids:self.owner[x]=k
    def remove(self,k):
        C=self.C.pop(k);self.named-=C.named
        for x in C.ids:del self.owner[x]
        return C
    def scope(self,V):
        K=tuple(sorted({self.owner[v]for v in V.parents()}));D={i:d for k in K for i,d in zip(self.C[k].ids,self.C[k].dims)}
        A=tuple(sorted(D));return K,A,tuple(D[i]for i in A),{i:j for j,i in enumerate(A)}
    def assignments(self,K,A,I):
        x=[0]*len(A);C=tuple((self.C[k],tuple(I[v]for v in self.C[k].ids))for k in K);L=self.L
        def go(j,p):
            if j==len(C):
                self.check();L.work(len(A)+len(K)+1,self.named,"actual touched persistent support assignment")
                self.stats["assignments"]+=1;yield tuple(x),p;return
            S,T=C[j]
            for a,b in S.items():
                for i,v in zip(T,a):x[i]=v
                q=mul(p,b,L)
                if q[1]:yield from go(j+1,q)
        yield from go(0,ONE)
    def row(self,V,x,I):
        p=tuple(map(self.L.checked,V.law(lambda v:x[I[v]],self.L)))
        if len(p)!=V.dim or min(p)<0 or total(((q,q)for q in p),self.L)!=ONE:raise ValueError("actual proper conditional factor row")
        return p
    def append(self,V,w,unit):
        K,A,D,I=self.scope(V);L=self.L
        if V.id in self.owner or A and A[-1]>=V.id or len(w)!=V.dim:raise ValueError("actual fresh categorical factor")
        if V.dim>self.cap:raise Refused("actual conditional row width")
        bound=count_cap(tuple(self.C[k].support for k in K)+(sum(bool(z[1])for z in w),),self.cap)
        B=Build(self,A+(V.id,),D+(V.dim,),bound,V.dim+2*len(A)+len(K))
        for x,p in self.assignments(K,A,I):
            for j,r in enumerate(self.row(V,x,I)):
                if r and w[j][1]:B.add(x+(j,),mul(scale(p,r,L),w[j],L))
        C=B.finish(unit and all(self.C[k].unit for k in K))
        for k in K:self.remove(k)
        self.install(C)
    def replacement(self,V,p):
        # Independent actual neutral/hard target posterior.
        B=Build(self,(V.id,),(V.dim,),sum(bool(z[1])for z in p))
        for j,z in enumerate(p):B.add((j,),z)
        self.install(B.finish(True))
    def prediction(self,V,w,prior,neutral=False):
        if neutral:return ONE
        K,A,D,I=self.scope(V);L=self.L
        if any(not self.C[k].unit for k in K):raise AssertionError("actual detached normalized current state")
        self.check(4*V.dim+2*len(A)+len(K))
        P=[ZERO]*V.dim;lo=hi=None
        for x,p in self.assignments(K,A,I):
            for j,r in enumerate(self.row(V,x,I)):
                P[j]=add(P[j],scale(p,r,L),L);q=L.div(r,prior[j])
                lo=q if lo is None else min(lo,q);hi=q if hi is None else max(hi,q)
        if lo is None:raise ValueError("actual detached positive carrier state")
        P=tighten(P,L);z=total((mul(a,b,L)for a,b in zip(P,w)),L)
        # For every conditional row, exact neutral channel identity
        # gives min_j T_j/pi_j <= relative likelihood <= max_j.
        a,b=max(z[0],lo),min(z[1],hi)
        if a>b:raise ValueError("actual directed detached prediction")
        return a,b
    def record(self,z):
        a,b=z
        if z==ONE:return
        if b<=0:raise ValueError("actual proper source positive ratio")
        if self.lo is not None:
            if a:self.lo+=ticks(a,self.bits)[0]
            else:self.lo=None
        self.hi+=ticks(b,self.bits)[1];self.L.work(1,self.named,"actual directed component relative log")
    def drop(self,ids):
        D=defaultdict(set)
        for i in ids:
            if i in self.owner:D[self.owner[i]].add(i)
        for k,Z in D.items():
            C=self.C[k];P=tuple(j for j,x in enumerate(C.ids)if x not in Z)
            if not P:
                if not C.unit:self.record(total(C.boxes(),self.L))
                self.remove(k);continue
            A=tuple(C.ids[j]for j in P);dims=tuple(C.dims[j]for j in P);B=Build(self,A,dims,C.support,len(C.ids)+len(A))
            for x,p in C.items():B.add(tuple(x[j]for j in P),p);self.L.work(1,self.named+B.named,"actual sparse/dense categorical marginal")
            R=B.finish(C.unit);self.remove(k);self.install(R)

def replacement(M,r,w,L,mode):
    C=M.channels[M.roles[r.role].channel];p=tighten(tuple(scale(x,y,L)for x,y in zip(w,C.prior)),L)
    if mode==1:return p
    if C.binary_set:
        # Strictly positive old proper set/complement imply matching
        # group is exact neutral MAP, independent of directed width.
        z=C.label[r.byte];return tuple(ONE if j==z else ZERO for j in range(C.K))
    possible=[]
    for j,(a,b)in enumerate(p):
        if not any(i<j and x>=b or i>j and x>b for i,(x,y)in enumerate(p)if i!=j):possible.append(j)
    if not possible:raise ValueError("actual finite hard-MAP support")
    if len(possible)==1:return tuple(ONE if j==possible[0]else ZERO for j in range(C.K))
    return tuple((F(0),F(1))if j in possible else ZERO for j in range(C.K))

def direct_doc(M,B,roots,unary,L,bits,records,end,mode):
    E=Engine(L,bits,records,end,mode);last=uses(B,roots,mode)
    for j,r in enumerate(B):
        deadline(end);V=r.gate
        if r.role is None:E.append(V,(ONE,)*V.dim,True)
        else:
            w=unary.get(r);neutral=neutral_target(M,r);C=M.channels[M.roles[r.role].channel]
            if not mode:E.append(V,w,neutral)
            else:
                if V.id in roots:E.record(E.prediction(V,w,C.prior,neutral))
                E.replacement(V,replacement(M,r,w,L,mode))
        E.drop(last[j])
    if E.C or E.owner:raise AssertionError("actual complete retained source last use")
    return (E.lo,E.hi),dict(E.stats)


@dataclass(frozen=True)
class CompileResources:
    """Actual declared packed compiler/runtime limits. Existing native
    reusable_factor_graph library optional; exact rational same DAG
    fallback, no additional old probability traversal."""
    named_cap:int
    external_named:int
    scratch_cap:int
    runtime_cap:int
    lib:object=None

def ancestry(D,root):
    """One detached/hard scored target marginal. Earlier targets are
    independent state priors; only internal gates retain dependencies."""
    keep={root};q=list(D[root].gate.parents())
    while q:
        i=q.pop()
        if i in keep:continue
        if i not in D or i>=root:raise ValueError("actual control ancestor")
        keep.add(i);r=D[i]
        if r.role is None:q.extend(r.gate.parents())
    return tuple(D[i]for i in sorted(keep))

def compiled_doc(M,B,roots,unary,L,bits,end,mode,R):
    """Actual finite factor tables → reusable exact positive arithmetic
    DAG. Mode0 contracts full retained joint observed partition. Modes
    1/2 contract EACH target score against its replacement-state
    ancestor graph, not product-of-observation conditioning. Sharing
    subcircuits safe under actual fixed leaf identities.
    """
    from array import array
    from portable_predictive_instrument import Limits as PL
    from reusable_factor_graph import Compiler,Table,Native,reference,root_ticks
    CL=PL(L.bits,R.named_cap,R.scratch_cap,bits,L.W)
    C=Compiler(CL,named_cap=R.named_cap,external_named=R.external_named,end=end);fixed={};allroots=[]
    def leaf(k,v):
        a,b=v
        if a==b==0:return 0
        if a==b==1:return 1
        # Exact constant actual CP values may share by value.
        key=("constant",a)if a==b else k
        q=C.leaf(key);j=C.slot(key)
        if j in fixed and fixed[j]!=v:raise ValueError("actual immutable compiled leaf function")
        fixed[j]=v;return q
    def query(A,root):
        D={r.gate.id:r for r in A};forced={};U={};state={}
        for i,r in D.items():
            if r.role is not None:
                w=unary.get(r)
                if mode and i!=root:
                    v=replacement(M,r,w,L,mode);state[i]=v
                else:v=w;U[i]=v
                P=[j for j,b in enumerate(v)if b[1]]
                if len(P)==1:forced[i]=P[0]
            elif r.gate.op is None:
                P=[j for j,p in enumerate(r.gate.prior)if p]
                if len(P)==1:forced[i]=P[0]
        dims={i:r.gate.dim for i,r in D.items()if i not in forced};tables=[];tb=0
        limit=(R.named_cap-R.external_named)//8
        def table(scope,values):
            nonlocal tb
            scope=tuple(scope);n=count_cap(tuple(dims[i]for i in scope),limit)
            if n>limit:raise Refused("actual local compiled conditional table extent")
            z=16+24*len(scope)+8*n;C.temp=tb+z;C.guard()
            A=array('Q')
            for j,v in enumerate(values):
                deadline(end);A.append(v)
                if j>=n:raise ValueError("actual complete compiled factor table")
            if len(A)!=n:raise ValueError("actual complete compiled factor table")
            tables.append(Table(scope,A));tb+=z;C.temp=tb
        for i,r in D.items():
            deadline(end);V=r.gate
            if i in state:
                p=state[i]
                if i in forced:table((),(leaf(("replacement",mode,i,forced[i]),p[forced[i]]),))
                else:table((i,),(leaf(("replacement",mode,i,j),v)for j,v in enumerate(p)))
                continue
            P=tuple(v for v in V.parents()if v not in forced);DS=tuple(dims[v]for v in P);n=count_cap(DS,limit)
            if n>limit:raise Refused("actual local conditional parent extent")
            scope=P+(()if i in forced else(i,))
            def rows():
                for j in range(n):
                    x=coordinates(j,DS);I=dict(zip(P,x))
                    def get(v):return forced[v]if v in forced else I[v]
                    q=tuple(map(L.checked,V.law(get,L)))
                    if len(q)!=V.dim or min(q)<0 or sum(q)!=1:raise ValueError("actual compiled proper local row")
                    for y in ((forced[i],)if i in forced else range(V.dim)):
                        p=q[y];yield leaf(("conditional",i,j,y),(p,p))
            table(scope,rows())
            if i in U:
                p=U[i]
                if i in forced:table((),(leaf(("observed",i,forced[i]),p[forced[i]]),))
                else:table((i,),(leaf(("observed",i,j),v)for j,v in enumerate(p)))
        C.temp=0
        allroots.extend(C.contract(dims,tuple(tables)))
    if not mode:query(B,None)
    else:
        D={r.gate.id:r for r in B}
        for root in sorted(roots):query(ancestry(D,root),root)
    P=C.finish();Q=P.request(tuple(allroots),CL,scratch_cap=R.scratch_cap,end=end)
    native=None;fallback=None
    if R.lib is not None:
        try:
            with Native(R.lib,P,CL,fixed=fixed,memory=R.runtime_cap,end=end,index=False)as X:
                z=X.evaluate(Q,{});native=dict(z.receipt,full_setup_seconds=X.prepare_wall)
        except (Refused,MemoryError):
            deadline(end);fallback="native arithmetic circuit capacity/refusal"
            z=reference(P,Q,{},CL,fixed=fixed,named_cap=R.runtime_cap,end=end)
    else:z=reference(P,Q,{},CL,fixed=fixed,named_cap=R.runtime_cap,end=end)
    lo,hi=root_ticks(z,CL)
    if hi is None:raise Refused("actual positive persistent source upper unavailable")
    return (lo,hi),dict(route="compiled positive circuit",nodes=P.n,slots=P.k,root_records=len(Q.roots),
        compile_peak=P.compile_peak,packet_bytes=P.packet_bytes,native=native,fallback=fallback,result=z.receipt)

def score_document(M,A,unaries,L,bits,records,end,mode,compiled=None,route="auto"):
    """Actual one complete decoded document gate packet (without pure
    lifetime records; source doc_packets validated those). Direct
    support-adaptive components default. Alternate contraction only
    if explicitly requested or direct actual resource refusal.
    """
    B,roots=retained(M,A,mode,L)
    if not roots:return (0,0),dict(route="exact barren normalized",gates=len(A),retained=0,roots=0)
    if route not in("auto","direct","compiled"):raise ValueError("actual persistent runtime route")
    failure=None
    if route!="compiled":
        try:
            q,s=direct_doc(M,B,roots,unaries,L,bits,records,end,mode)
            return q,dict(route="actual adaptive direct component",gates=len(A),retained=len(B),roots=len(roots),**s)
        except (Refused,MemoryError,RecursionError)as e:
            if route=="direct"or compiled is None:raise
            deadline(end);failure=str(e)or type(e).__name__
    if compiled is None:raise Refused("actual compiled graph route not admitted")
    q,s=compiled_doc(M,B,roots,unaries,L,bits,end,mode,compiled)
    return q,dict(gates=len(A),retained=len(B),roots=len(roots),direct_refusal=failure,**s)

def score_modes(cps,S,L,*,bits,seconds,gate_cap,ref_cap,graph_records,component_records,
                producer=None,unary=None,compiled=None,route="auto"):
    """Actual matched BPM1 mode CPs share exactly one decoded causal
    public schedule; only latent inference controls differ. Default
    owner full public source_gates, independently bound producer
    optional. No old DGR replay. Full code fee against actual embedded
    strongest BOP CP. Incomplete comparator explicit.
    """
    start=perf_counter();end=start+seconds;cps=tuple(cps)
    if not cps or any(type(cp)is not bytes for cp in cps)or type(bits)is not int or bits<2 or seconds<=0:raise ValueError("actual BPM source scoring resources")
    M=tuple(Model.read(cp)for cp in cps);base=M[0].with_mode(0).wire()
    if any(X.old!=S.old_cp or X.with_mode(0).wire()!=base for X in M):raise ValueError("actual same matched decoded persistent program/effect/clock")
    modes=tuple(X.mode for X in M)
    if len(set(modes))!=len(modes):raise ValueError("actual distinct matched inference modes")
    X=M[0].with_mode(0);U=Unaries(X,S,L,unary,graph_records);results={m:[0,0]for m in modes};fail={};counts=defaultdict(int);stats={m:defaultdict(int)for m in modes}
    complete=False;source_failure=None;docs=0
    try:
        for d,A in doc_packets(X,S,L,gate_cap,ref_cap,graph_records,end,producer,counts):
            deadline(end);U.reset();docs+=1;counts["retained_gate_records"]+=len(A)
            for m in modes:
                if m in fail:continue
                try:
                    q,z=score_document(X,A,U,L,bits,component_records,end,m,compiled,route)
                    a,b=results[m]
                    results[m]=[None if a is None or q[0]is None else a+q[0],b+q[1]]
                    stats[m]["documents"]+=1;stats[m]["retained"]+=z["retained"];stats[m]["roots"]+=z["roots"]
                    stats[m]["route:"+z["route"]]+=1
                    for k in ("assignments","dense_builds","sparse_builds"):
                        stats[m][k]+=z.get(k,0)
                    stats[m]["peak_records"]=max(stats[m]["peak_records"],z.get("peak_records",0))
                except (Refused,MemoryError,RecursionError)as e:fail[m]=str(e)or type(e).__name__
            if len(fail)==len(modes):raise Refused("all persistent source modes refused")
        deadline(end);complete=True
    except (Refused,MemoryError,RecursionError)as e:source_failure=str(e)or type(e).__name__
    A=[]
    for cp,m in zip(cps,modes):
        ok=complete and m not in fail;lo,hi=results[m];fee=8*(len(cp)-len(S.old_cp))*(1<<bits)
        A.append(dict(mode=m,complete=ok,raw_lo=lo if ok else None,raw_hi=hi if ok else None,fee=fee,cp_bytes=len(cp),
            paid_lo=None if not ok or lo is None else lo-fee,paid_hi=hi-fee if ok else None,
            failure=fail.get(m)or source_failure,stats=dict(stats[m])))
    return dict(complete=complete and not fail,source_complete=complete,source_failure=source_failure,results=tuple(A),
        nonempty_gate_documents=docs,source_documents=len(S.raw),unary_queries=U.calls,gate_counts=dict(counts),
        seconds=perf_counter()-start,old_observer_replays=0,bits=bits,
        scope="actual directed portable BPM1 matched inference modes, same nested old source, complete public schedule")

