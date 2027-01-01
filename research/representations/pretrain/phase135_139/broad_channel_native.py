"""Native directed broad neutral channel scoring on an existing old mass packet.

Actual BRC1 decoded constant/latest or FNG-suffix-dispatched chronological
chain admission, all other graphs retain the general factor/reference route.
Generic finite stochastic transition bank also exposed (caller supplies
actual proper carrier, emission packet and causal route proof). No raw loader,
file query, optimizer, or old DGR traversal.
"""
from array import array
from contextlib import ExitStack,contextmanager
from dataclasses import dataclass
from fractions import Fraction as F
from math import isfinite
from time import perf_counter
import ctypes as C,resource,sys
from pathlib import Path
from broad_role_transport import BroadBinary
from role_operator_library import LibraryPosterior,GateVariable,Plan,compile_call,SuffixPolicy
from pst_structured_memory_model import INVALID
from predictive_state_operations import Refused
from semantic_shared_renewal_io import Unresolved
from dgr_target_ledger import _hard_cap,_head,_frames,_remain
from sqa_native import borrowed

U=C.c_uint64;I=C.c_int64;Z=C.c_void_p;UI=C.c_uint32;D=C.c_double
NIL=(1<<64)-1
class R32(C.Structure):
    _fields_=[("ml",U),("el",I),("mh",U),("eh",I)]
    def pair(self):return (int(self.ml),int(self.el)),(int(self.mh),int(self.eh))
class Input(C.Structure):
    _fields_=[("raw",Z),("N",U),("off",Z),("docs",U),("skip",U),("mass",Z),("left",Z),("prior",Z),("cuts",Z),("K",U),("mask",Z),("route",Z),("routes",U),("emission",U),("route_map",Z),("route_map_n",U)]
class Cell(C.Structure):_fields_=[("src",U),("dst",U),("slot",U)]
class Edge(C.Structure):_fields_=[("src",U),("dst",U),("slot",U),("p",R32)]
class Tick(C.Structure):
    _fields_=[("lo",U),("hi",U),("negative",U)]
    def value(self):
        if self.negative not in(0,1):raise ArithmeticError("actual signed native score")
        z=int(self.lo)+(int(self.hi)<<64);return -z if self.negative else z
class Score(C.Structure):
    _fields_=[("lo",Tick),("hi",Tick),("finite_lo",U),("finite_hi",U)]
    def box(self):
        if self.finite_lo not in(0,1)or self.finite_hi not in(0,1)or self.finite_lo and not self.finite_hi:raise ArithmeticError("actual native score enclosure flags")
        a=self.lo.value()if self.finite_lo else None;b=self.hi.value()if self.finite_hi else None
        if a is not None and b is not None and a>b:raise ArithmeticError("actual directed score order")
        return a,b
class Stats(C.Structure):
    _fields_=[(k,U)for k in ("requested","events","transitions","docs","complete","reason","named","emission_evals","matrix_edges","count_updates","models","states","slots","count_complete","reward_updates","forced_events","max_unforced")]+[(k,D)for k in ("prepare_seconds","scan_seconds","seconds")]
    def dict(self):return {k:getattr(self,k)for k,t in self._fields_}
assert [C.sizeof(x)for x in(Input,Cell,Edge,Tick,Score,Stats,R32)]==[128,24,56,24,64,160,32]

def n64(x):
    if type(x)is not int or not 0<=x<=NIL:raise ValueError("actual uint64 extent")
    return x
def endpoint(v,up,L):
    v=L.checked(v)
    if v<0:raise ValueError("actual nonnegative rational endpoint")
    if not v:return 0,0
    n,d=v.numerator,v.denominator;g=n.bit_length()-d.bit_length()
    if (n<d<<g if g>=0 else n<<-g<d):g-=1
    e=g-63
    if max(n.bit_length()+max(0,-e),d.bit_length()+max(0,e))>L.bits:
        raise Refused("actual native directed rational conversion limb bound")
    a,b=(n,d<<e)if e>=0 else(n<<-e,d)
    m,r=divmod(a,b)
    if up and r:m+=1
    if m==1<<64:m>>=1;e+=1
    if not 1<<63<=m<=NIL or not -(1<<61)<e<(1<<61):raise Refused("actual native directed exponent")
    return m,e
def r32(v,L):
    a,b=v if isinstance(v,tuple)else(v,v);a,b=L.checked(a),L.checked(b)
    if not 0<=a<=b:raise ValueError("actual positive interval")
    return R32(*endpoint(a,False,L),*endpoint(b,True,L))
def frac(z,L):
    m,e=map(int,z)
    if not m:return F(0)
    if m.bit_length()+max(e,0)>L.bits or 1+max(-e,0)>L.bits:raise Refused("actual native rational export limb cap")
    return L.checked(F(m<<e)if e>=0 else F(m,1<<-e))
def box(q,L):return tuple(frac(z,L)for z in q.pair())
def qsum(A,L):
    z=F(0)
    for x in A:z=L.add(z,x)
    return z

def libbind(lib):
    a=C.CDLL(str(lib))if isinstance(lib,(str,bytes,Path))else lib;P=C.POINTER
    a.broad_score.argtypes=[P(Input),P(U),P(Edge),U,Z,U,P(Score),U,P(R32),U,U,C.c_uint,D,P(Stats)]
    a.broad_score.restype=C.c_int
    a.broad_neutral.argtypes=[P(Input),P(U),P(Cell),U,P(R32),P(R32),U,U,D,P(Stats)]
    a.broad_neutral.restype=C.c_int
    return a

@dataclass(frozen=True)
class Layout:
    prior:tuple
    emission:int=0
    left:object=None # same-source group cumulative packet for emission1
    route:object=None # actual immutable prebyte uint32 route/leaf packet
    route_map:object=None # actual compact leaf->joint route uint32 map
    routes:int=1
    skip:int=1

def _packet(packet):
    packet.require_complete();raw=packet.raw;O=_frames(raw,packet.O if hasattr(packet,"O")else packet.offsets)
    if type(raw)is not bytes or packet.N!=len(raw):raise ValueError("actual immutable old mass source")
    packet.bind(packet.cp,raw,O)
    return raw,O

@contextmanager
def prepared_input(packet,layout,L,stack):
    raw,O=_packet(packet);N=len(raw);P=tuple(map(L.checked,layout.prior));K=len(P)
    if not K or min(P)<=0 or qsum(P,L)!=1 or layout.emission not in(0,1,2)or type(layout.routes)is not int or not 1<=layout.routes<1<<32 or type(layout.skip)is not int or layout.skip<0:
        raise ValueError("actual proper finite carrier/source geometry")
    V=memoryview(packet.masses).cast("B");stack.callback(V.release)
    need=32*N*(K if layout.emission==2 else 1)
    if len(V)!=need or not V.readonly:raise ValueError("actual immutable R32 mass/unary packet")
    B=(R32*K)(*(r32(p,L)for p in P));off=(U*len(O))(*O);mask=None;cuts=None;left=None;route=None;route_map=None
    rp=mp=lp=ap=None;external=N+len(V)
    if layout.emission==0:
        if P!=(F(1,2),F(1,2))or type(packet.mask)is not int or not 0<packet.mask<(1<<256)-1:
            raise ValueError("actual fair binary source subset")
        mask=(U*4)(*((packet.mask>>(64*j))&NIL for j in range(4)))
        mp=C.cast(mask,Z)
    elif layout.emission==1:
        if layout.left is None:raise ValueError("actual group CDF packet")
        left=memoryview(layout.left).cast("B");stack.callback(left.release)
        if len(left)!=32*N or not left.readonly:raise ValueError("actual immutable same-source cumulative packet")
        lp=stack.enter_context(borrowed(left,len(left)));external+=len(left)
        cuts=(R32*(K+1))();z=F(0);cuts[0]=r32(z,L)
        for j,p in enumerate(P):z=L.add(z,p);cuts[j+1]=r32(z,L)
    if layout.route is not None:
        route=memoryview(layout.route).cast("B");stack.callback(route.release)
        if len(route)!=4*N or not route.readonly:raise ValueError("actual immutable uint32 causal route packet")
        rp=stack.enter_context(borrowed(route,len(route)));external+=len(route)
    elif layout.routes!=1:raise ValueError("actual route packet missing")
    if layout.route_map is not None:
        if route is None:raise ValueError("actual leaf map needs prebyte input")
        route_map=memoryview(layout.route_map).cast("B");stack.callback(route_map.release)
        if not len(route_map)or len(route_map)%4:raise ValueError("actual packed route map extent")
        ap=stack.enter_context(borrowed(route_map,len(route_map)));external+=len(route_map)
    a=Input(stack.enter_context(borrowed(raw,N)),N,C.cast(off,Z),len(O)-1,n64(layout.skip),
        stack.enter_context(borrowed(V,len(V))),lp,C.cast(B,Z),None if cuts is None else C.cast(cuts,Z),K,mp,rp,layout.routes,layout.emission,ap,0 if route_map is None else len(route_map)//4)
    # The owning local objects remain live through the entire yielded
    # synchronous native call. Input numeric pointers never escape.
    owned=C.sizeof(B)+C.sizeof(off)+C.sizeof(a)+(0 if mask is None else C.sizeof(mask))+(0 if cuts is None else C.sizeof(cuts))
    yield a,external,owned,O

def matrix_rows(rows,K,L):
    if len(rows)!=K:raise ValueError("actual stochastic transition state extent")
    for src,row in enumerate(rows):
        A=tuple(sorted(row.items()))if isinstance(row,dict)else tuple(enumerate(row))
        if not isinstance(row,dict)and len(A)!=K:raise ValueError("actual stochastic transition row extent")
        z=F(0)
        for dst,p in A:
            if type(dst)is not int or not 0<=dst<K:raise ValueError("actual stochastic transition destination")
            p=L.checked(p)
            if p<0:raise ValueError("actual nonnegative transition")
            z=L.add(z,p)
            if p:yield src,dst,p
        if z!=1:raise ValueError("actual proper decoded transition row")

def score_bank(lib,packet,layout,matrices,modes,L,*,memory,other_named_bytes,seconds,bits=35,
               physical_limit=None,physical=None,count_lane=None,count_groups=None):
    """Generic actual finite stochastic chain. matrices[m][route] is
    exact transition row bank; same causal route/neutral channel shared.
    Neutral first emitted state, non-emitted leading bytes unchanged.
    Mode0 jointly correlated, mode1 detached neutral posterior, mode2
    binary hard public group. Generic CP/source-law binding is caller
    contract; score_brc() checks actual decoded BRC1 chain equivalence.
    count_groups maps (route,src,dst)->actual tied cell slot, optional
    complete expectation-semiring posterior of one coupled lane.
    memory total named; other_named_bytes excludes this raw/mass/route
    packet and compiled ABI buffers, includes other live old ledgers.
    """
    start=perf_counter();end=start+seconds
    if any(type(x)is not int or x<0 for x in(memory,other_named_bytes))or memory<=other_named_bytes or not isfinite(seconds)or seconds<=0 or type(bits)is not int or not 2<=bits<=55 or sys.byteorder!="little":
        raise ValueError("actual broad native resource contract")
    M=len(matrices);K=len(layout.prior);R=layout.routes
    if M<1 or len(modes)!=M or any(type(x)is not int or x not in(0,1,2)for x in modes):raise ValueError("actual candidate bank")
    cap=_hard_cap(physical_limit,physical);_,as0=_head(cap,physical)
    G={}if count_groups is None else dict(count_groups)
    if G and (type(count_lane)is not int or not 0<=count_lane<M or modes[count_lane]!=0):raise ValueError("actual optional coupled posterior")
    if any(type(s)is not int or s<0 or type(a)is not tuple or len(a)!=3 or any(type(x)is not int or x<0 for x in a)or a[0]>=R or a[1]>=K or a[2]>=K for a,s in G.items()):raise ValueError("actual count grouping")
    slots=0 if not G else 1+max(G.values());n64(slots)
    if G and set(G.values())!=set(range(slots)):raise ValueError("actual compact posterior count slots")
    status=Stats();native=None;failure=None;out=None;as1=None;external=owned=packbytes=0;called=False
    try:
        with ExitStack()as S:
            x,external,owned,O=S.enter_context(prepared_input(packet,layout,L,S))
            # First enumerate only actual positive transition support.
            # This is candidate-local preparation, not a raw scan.
            A=[];off=[0]
            for m,bank in enumerate(matrices):
                if len(bank)!=R:raise ValueError("actual shared causal matrix routes")
                for r,rows in enumerate(bank):
                    for src,dst,p in matrix_rows(rows,K,L):
                        if external+owned+other_named_bytes+56*(len(A)+1)+8*(len(off)+1)>memory:
                            raise Refused("actual compiled transition packet cap")
                        _remain(end);L.work(1,len(A),"actual decoded positive transition support")
                        A.append((src,dst,G.get((r,src,dst),NIL)if m==count_lane else NIL,p))
                    off.append(len(A))
            packbytes=56*len(A)+8*len(off)+M+64*M+32*slots+C.sizeof(Stats)
            if external+owned+other_named_bytes+packbytes>=memory:raise Refused("actual combined broad named packet")
            _head(cap,physical,packbytes);E=(Edge*len(A))()
            for j,(a,b,s,p)in enumerate(A):
                _remain(end);E[j]=Edge(a,b,s,r32(p,L))
            F0=(U*len(off))(*off);m0=(C.c_uint8*M)(*modes);Y=(Score*M)();C0=(R32*slots)()
            del A,off
            head,_=_head(cap,physical);native_cap=min(memory-external-owned-other_named_bytes-packbytes,head)
            if native_cap<=0:raise Refused("actual native broad working headroom")
            a=libbind(lib);called=True;rc=a.broad_score(C.byref(x),F0,E,len(E),C.cast(m0,Z),M,Y,NIL if count_lane is None else count_lane,C0,slots,native_cap,bits,_remain(end),C.byref(status))
            native=status.dict()
            if rc or not status.complete:raise Refused(("actual broad native partial",native))
            roles=sum(max(0,b-a-layout.skip)for a,b in zip(O,O[1:]));calls=sum(max(0,b-a-layout.skip-1)for a,b in zip(O,O[1:]))
            if (status.requested,status.events,status.transitions,status.docs,status.models,status.states,status.slots)!=(packet.N,roles,calls,len(O)-1,M,K,slots)or status.named>native_cap:
                raise ArithmeticError("actual complete native broad source receipt")
            _remain(end);_,as1=_head(cap,physical)
            out=[dict(raw_lo=z.box()[0],raw_hi=z.box()[1])for z in Y]
            counts=tuple(z.pair()for z in C0)if slots and status.count_complete else None
    except (Refused,Unresolved,MemoryError,OSError,AttributeError)as e:
        failure=str(e)or type(e).__name__;out=None;counts=None
    wall=perf_counter()-start
    if wall>seconds:failure=failure or "actual broad complete wall deadline";out=None;counts=None
    return dict(complete=failure is None,scores=out,posterior_counts=counts,failure=failure,native=native,called=called,
        packet_bytes=packbytes,borrowed_named_bytes=external,owned_input_bytes=owned,other_named_bytes=other_named_bytes,
        actual_as_start=as0,actual_as_end=as1,physical_as_limit=cap,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        seconds=wall,old_observer_replays=0,bits=bits,scope="actual directed complete finite chain; proper local channel/route producer, hard AS separate")

def _constant_key(k):return not k.content and not k.fields

def binding_matrix(M,b,L):
    """Compile any actual New/Scan program on the same single latest
    prior emitted role into its full two-row stochastic matrix. All
    internal draws are marginalized, repeated selectors alias the
    SAME parent; no arbitrary mean-field approximation."""
    if b is None:return ((F(1,2),F(1,2)),)*2
    P=M.programs[b.program]
    if not b.selectors:raise Refused("actual first emitted role may have nonneutral initial conditional")
    args=tuple((0,)for q in b.selectors)
    # With each bundle exactly one old handle, every Scan emits at
    # most one new gate; actual maximum live refs follows program.
    gcap=len(P.body);rcap=len(args)+max((len(a.args)if hasattr(a,"args")else 2 for a in P.body),default=0)+gcap+1
    B=[]
    for s in(1,-1):
        Q=LibraryPosterior(L)
        if Q.step(GateVariable(0,None,()),(F(2),F(0))if s>0 else(F(0),F(2)))!=1:raise AssertionError("actual fixed predecessor carrier")
        V=None
        for g in compile_call(M,Plan(0,INVALID,b,args),{0:0},1,L,gcap,rcap):
            if g.target:V=g.V;break
            if Q.step(g.V,(F(1),F(1)))!=1:raise AssertionError("actual proper unobserved local draw")
            Q.drop(g.drop_after)
        if V is None:raise AssertionError("actual emitted target")
        f=Q.mean(V)
        if not -1<f<1:raise ValueError("actual proper fresh conditional reserve")
        B.append((L.div(L.add(1,f),2),L.div(L.add(1,-f),2)))
    return tuple(B)

def compile_brc(cps,packet,L,public_tape=None):
    """Prove exact BRC1 chronological previous-role chain, optionally
    heterogeneous decoded suffix policy. Native arbitrary matrices
    beyond this specialization still use the generic score_bank ABI;
    other actual RLL/BRC graphs use existing exact factor scorer.
    """
    M=tuple(BroadBinary.read(cp)for cp in cps)
    if not M:raise ValueError("actual nonempty BRC CP menu")
    raw,O=_packet(packet);tables=[];policies=[];all_constant=True
    for cp,X in zip(cps,M):
        if X.old!=packet.cp or X.wire()!=cp or len(X.roles)!=1 or X.roles[0].guard is not None:
            raise Refused("actual decoded contiguous broad role clock not proved")
        r=X.roles[0];ch=X.channels[r.channel]
        if not ch.binary_set or ch.groups[0]!=packet.mask:raise ValueError("actual mass packet channel mismatch")
        p=X.policies[0];B=p.bindings()
        if B:
            w=r.writer
            if w is None or not _constant_key(w.key)or w.previous or w.retain_all:
                raise Refused("actual single latest chronological writer not proved")
            for b in B:
                if not b.selectors or any(q.namespace!=0 or q.key!=w.key or q.all_handles for q in b.selectors):
                    raise Refused("actual all selected inputs not same latest prior handle")
        if any(b!=p.default for a,b in p.rules):
            if not isinstance(p,SuffixPolicy):raise Refused("actual arbitrary public dispatch needs verified route schedule")
            all_constant=False
        D={None:binding_matrix(X,None,L)}
        for b in B:
            if b not in D:D[b]=binding_matrix(X,b,L)
        tables.append(D);policies.append(p)
    if all_constant:
        return M,Layout((F(1,2),F(1,2))),tuple((D[p.default],)for D,p in zip(tables,policies))
    T=public_tape
    if T is None or T.raw is not raw or tuple(T.O)!=O or T.N!=len(raw)or T.base!=M[0].base.base_cp or T.B.cp!=T.base:
        raise ValueError("actual same immutable public leaf packet for suffix dispatch")
    B=T.B;K=len(B.rows);seq=[]
    for p in policies:
        if all(b==p.default for a,b in p.rules):seq.append((p.default,)*K);continue
        D=dict(p.rules)
        if any(w not in B.ids for w in D):raise Refused("actual suffix literals not in frozen FNG context ancestry")
        X=[p.default]
        for j,c in enumerate(B.contexts,1):
            q=B.parent[j]
            if not 0<=q<j:raise ValueError("actual earlier FNG suffix parent")
            X.append(D[c]if c in D else X[q])
        seq.append(tuple(X))
    ids={};map0=array('I');rows=[[]for _ in M]
    if map0.itemsize!=4:raise ValueError("actual uint32 leaf route ABI")
    for j in range(K):
        sig=tuple(seq[m][j]for m in range(len(M)));i=ids.get(sig)
        if i is None:
            i=len(ids)
            if i>=1<<32:raise Refused("actual finite shared leaf route extent")
            ids[sig]=i
            for m,b in enumerate(sig):rows[m].append(tables[m][b])
        map0.append(i);L.work(1,len(map0),"actual shared FNG suffix route signature")
    # Existing public tape supplies the pre-target leaf directly:
    # policy trigger is previous byte, whose postbyte suffix is
    # exactly this prebyte FNG history. No raw replay/copy.
    V=memoryview(T.leaf).cast("B")
    if len(V)!=4*len(raw)or not V.readonly:
        V.release();raise ValueError("actual immutable public leaf ABI")
    layout=Layout((F(1,2),F(1,2)),route=V,route_map=map0,routes=len(ids))
    return M,layout,tuple(tuple(x)for x in rows)

def score_brc(lib,cps,packet,L,*,memory,other_named_bytes,seconds,bits=35,physical_limit=None,physical=None,
              public_tape=None,count_lane=None,count_groups=None):
    """Actual portable decoded CP authority for admitted chronological
    chain. Fee actual physical checkpoint delta; no accepted claim
    from a proposed matrix or detached surrogate alone."""
    start=perf_counter();end=start+seconds;cps=tuple(cps)
    if any(type(cp)is not bytes for cp in cps):raise ValueError("actual CP bytes")
    try:M,layout,matrices=compile_brc(cps,packet,L,public_tape)
    except (Refused,Unresolved,MemoryError)as e:return dict(complete=False,failure=str(e),stage="actual BRC equivalence compiler",seconds=perf_counter()-start,old_observer_replays=0)
    try:
        named=other_named_bytes+sum(len(x)for x in{ id(x):x for x in(*cps,packet.cp)}.values())
        out=score_bank(lib,packet,layout,matrices,tuple(X.mode for X in M),L,memory=memory,other_named_bytes=named,
            seconds=_remain(end),bits=bits,physical_limit=physical_limit,physical=physical,count_lane=count_lane,count_groups=count_groups)
        if out["complete"]:
            for cp,X,r in zip(cps,M,out["scores"]):
                fee=8*(len(cp)-len(X.old))*(1<<bits)
                r.update(mode=X.mode,cp_bytes=len(cp),fee=fee,
                    paid_lo=None if r["raw_lo"]is None else r["raw_lo"]-fee,paid_hi=None if r["raw_hi"]is None else r["raw_hi"]-fee)
        out.update(decoded=True,decoded_routes=layout.routes,full_seconds=perf_counter()-start,scope="actual BRC1 decoded chronological role/library equivalence; exact directed old set ledger, no DGR replay")
        return out
    finally:
        if layout.route is not None and isinstance(layout.route,memoryview):layout.route.release()

