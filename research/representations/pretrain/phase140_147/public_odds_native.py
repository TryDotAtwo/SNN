"""Exact decoded public odds score over existing old mass/public leaf packets.

BOP1 actual previous-observed group rows; BOC1 old-FNG suffix subset.
Generic grouped profile/direct evaluator accepts any actual complete
causal group plan and positive rates. No new DGR query/observer, data
loader, source fitting or optimizer. Prepared profile is derived state.
"""
from array import array
from contextlib import ExitStack,contextmanager
from dataclasses import dataclass
from fractions import Fraction as F
from time import perf_counter
from pathlib import Path
from math import isfinite
import ctypes as C,resource,sys
from broad_channel_native import R32,r32,Tick
from broad_public_odds_pair import PairLeafModel
from broad_public_odds import Model as SuffixOdds
from role_old_law import old_definition
from predictive_state_operations import Refused
from semantic_shared_renewal_io import Unresolved
from dgr_target_ledger import _hard_cap,_head,_frames,_remain
from sqa_native import borrowed

U=C.c_uint64;I=C.c_int64;Z=C.c_void_p;D=C.c_double;NIL=(1<<64)-1
class Input(C.Structure):
    _fields_=[("raw",Z),("N",U),("q",Z),("leaf",Z),("off",Z),("docs",U),("mask",Z),
               ("breaks",Z),("nb",U),("map",Z),("leaves",U),("groups",U),("pos",Z),("npos",U),("sparse",U)]
class Rate(C.Structure):_fields_=[("value",R32),("delta",R32),("sign",U)]
class Row(C.Structure):_fields_=[("n",U),("y",U)]
class Score(C.Structure):
    _fields_=[("lo",Tick),("hi",Tick)]
    def box(self):
        a,b=self.lo.value(),self.hi.value()
        if a>b:raise ArithmeticError("actual directed grouped score")
        return a,b
class Stats(C.Structure):
    _fields_=[(k,U)for k in ("requested","visited","active","docs","groups","models","complete","reason","named","records","unique","log_calls","log_hits","rate_evals","profile")]+[(k,D)for k in ("prepare_seconds","scan_seconds","score_seconds","seconds")]
    def dict(self):return {k:getattr(self,k)for k,t in self._fields_}
assert [C.sizeof(x)for x in(Input,Rate,Row,Score,Stats)]==[120,72,16,48,152]

def bind(lib):
    a=C.CDLL(str(lib))if isinstance(lib,(str,bytes,Path))else lib;P=C.POINTER
    a.public_odds_prepare.argtypes=[P(Input),U,D,P(Stats)];a.public_odds_prepare.restype=Z
    a.public_odds_close.argtypes=[Z];a.public_odds_close.restype=None
    a.public_odds_rows.argtypes=[Z,P(Row),U];a.public_odds_rows.restype=C.c_int
    a.public_odds_profile_score.argtypes=[Z,P(Rate),U,P(Score),Z,U,C.c_uint,D,P(Stats)];a.public_odds_profile_score.restype=C.c_int
    a.public_odds_direct.argtypes=[P(Input),P(Rate),U,P(Score),Z,P(Row),U,C.c_uint,D,P(Stats)];a.public_odds_direct.restype=C.c_int
    return a

def rate(x,L):
    x=L.checked(x)
    if x<=0:raise ValueError("actual positive primitive odds")
    d=L.add(x,-1);return Rate(r32(x,L),r32(abs(d),L),1 if d>0 else 2 if d<0 else 0)

@dataclass(frozen=True)
class Plan:
    """Actual immutable joint source partition. Group0 is globally
    neutral/excluded and cannot be activated in a reused profile.
    Later rate edits must be constant within these groups; arbitrary
    new public policy partition needs independently decoded rebind."""
    raw:bytes
    O:tuple
    old:bytes
    mask:int
    tape:object
    map:object
    breaks:tuple
    groups:int
    rates:tuple   # [candidate][group]
    cp:tuple
    warmups:tuple
    active:tuple
    @property
    def leaves(self):return len(self.active)
    @property
    def map_bytes(self):return 4*len(self.map)

def provenance(packet,tape):
    packet.require_complete();raw=packet.raw;O=_frames(raw,packet.O if hasattr(packet,"O")else packet.offsets)
    packet.bind(packet.cp,raw,O);B=old_definition(packet.cp)
    if type(raw)is not bytes or packet.N!=len(raw)or tape.raw is not raw or tuple(tape.O)!=O or tape.N!=len(raw)or tape.base!=B.base_cp or tape.B.cp!=tape.base:
        raise ValueError("actual same immutable old/public/source tape")
    return raw,O,tape.B

def compile_odds(cps,packet,tape,L,*,map_cap,end,physical=None):
    raw,O,B=provenance(packet,tape);cps=tuple(cps)
    if not cps or any(type(cp)is not bytes for cp in cps):raise ValueError("actual nonempty portable odds CP menu")
    values=[];warms=[]
    for cp in cps:
        _remain(end)
        if cp.startswith(b"BOP1"):
            M=PairLeafModel.read(cp)
            if M.base.cp!=B.cp:raise ValueError("actual old public FNG dictionary")
            V=M.compiled_pairs();w=M.warmup
        elif cp.startswith(b"BOC1"):
            M=SuffixOdds.read(cp);P=M.policy;d=dict(P.rules)
            if any(x not in B.ids for x in d):
                raise Refused("actual BOC suffix outside old FNG ancestry needs verified general route")
            A=[P.default]
            for j,c in enumerate(B.contexts,1):
                if not 0<=B.parent[j]<j:raise ValueError("actual FNG suffix ancestry")
                A.append(d[c]if c in d else A[B.parent[j]])
            V=tuple((r,r)for r in A);w=0
        else:raise Refused("actual odds CP needs its own exact route adapter")
        if M.old!=packet.cp or M.mask!=packet.mask or len(V)!=len(B.rows):raise ValueError("actual decoded same old/partition")
        if any(len(r)!=2 or min(r)<=0 for r in V):raise ValueError("actual positive public row table")
        values.append(tuple(tuple(map(L.checked,r))for r in V));warms.append(w)
    breaks=tuple(sorted(set(w for w in warms if w)));phases=(0,)+breaks
    K=len(B.rows);size=4*K*len(phases)*3
    if size>map_cap:raise Refused("actual public leaf x warmup x prior-group map cap")
    if physical is not None:physical.admit(size)
    A=array('I')
    if A.itemsize!=4 or sys.byteorder!="little":raise ValueError("actual packed public group ABI")
    neutral=(F(1),)*len(cps);ids={neutral:0};ranks=[neutral];active=[]
    for j in range(K):
        _remain(end);hit=False
        for depth in phases:
            for prev in (0,1,2):
                # The BOS previous-class2 can occur ONLY at depth0;
                # for any positive warmup, it is necessarily neutral.
                S=tuple(F(1)if depth<w or prev==2 and w else V[j][prev if prev<2 else 0]for V,w in zip(values,warms))
                k=ids.get(S)
                if k is None:
                    k=len(ids)
                    if k>=1<<32:raise Refused("actual joint causal group ID extent")
                    ids[S]=k;ranks.append(S)
                A.append(k);hit|=k!=0
        active.append(hit);L.work(len(phases)*3,len(A),"actual decoded joint public-odds leaf group")
    if len(A)*4!=size:raise AssertionError("actual packed group map extent")
    rates=tuple(tuple(r[m]for r in ranks)for m in range(len(cps)))
    return Plan(raw,O,packet.cp,packet.mask,tape,A,breaks,len(ranks),rates,cps,tuple(warms),tuple(active))

def sparse_positions(plan,postings,L,*,cap,end,physical=None):
    """Independent actual complete union of all potentially nonneutral
    leaf atoms. Exact count+membership from source-bound postings.
    Full native leaf scan is always a legal nonquery fallback."""
    N=len(plan.raw)
    if postings is None:return None,dict(route="full native public leaf scan",potential=N)
    if postings.T is not plan.tape or tuple(postings.O)!=plan.O:raise ValueError("actual same source public postings")
    A=[];H=0
    for j,atom in enumerate(postings.atoms):
        _remain(end);l=int(atom[0])
        if not 0<=l<plan.leaves:raise ValueError("actual posting leaf ID")
        if plan.active[l]:A.append(j);H+=len(postings.post[j])
        L.work(1,len(A),"actual decoded active leaf posting selection")
    if H>N:raise ValueError("actual complete posting support extent")
    work=H*max(1,len(A).bit_length())+len(A)
    if H==N or 8*H>cap or work>N:
        return None,dict(route="full native public leaf scan",potential=H,sparse_logical_work=work)
    try:
        if physical is not None:physical.admit(8*H)
        positions,route=postings.positions(tuple(A));P=array('Q')
        V=memoryview(plan.tape.leaf).cast("B");I0=V.cast("I")
        try:
            if len(I0)!=N:raise ValueError("actual prebyte leaf extent")
            last=-1
            for t0 in positions:
                _remain(end);t=int(t0)
                if not last<t<N or not plan.active[int(I0[t])]:raise ValueError("actual ordered complete active posting membership")
                P.append(t);last=t;L.work(1,len(P),"actual packed decoded active positions")
        finally:I0.release();V.release()
        if len(P)!=H:raise ValueError("actual complete active posting count")
        return P,dict(route=route,potential=H,sparse_logical_work=work,position_bytes=8*H)
    except (Refused,MemoryError,Unresolved):
        _remain(end)
        return None,dict(route="full native public leaf scan after sparse refusal",potential=H,sparse_logical_work=work)

@contextmanager
def source_input(plan,packet,positions,stack):
    if plan.raw is not packet.raw or plan.old!=packet.cp or plan.mask!=packet.mask:raise ValueError("actual bound odds plan source")
    packet.require_complete();packet.bind(plan.old,plan.raw,plan.O)
    N=len(plan.raw);q=memoryview(packet.masses).cast("B");stack.callback(q.release)
    leaf=memoryview(plan.tape.leaf).cast("B");stack.callback(leaf.release)
    if len(q)!=32*N or len(leaf)!=4*N or not q.readonly or not leaf.readonly:raise ValueError("actual immutable native q/leaf packet")
    off=(U*len(plan.O))(*plan.O);mask=(U*4)(*((plan.mask>>(64*j))&NIL for j in range(4)));breaks=(U*len(plan.breaks))(*plan.breaks)
    pos=None if positions is None or not len(positions)else stack.enter_context(borrowed(positions,8*len(positions)))
    a=Input(stack.enter_context(borrowed(plan.raw,N)),N,stack.enter_context(borrowed(q,len(q))),
        stack.enter_context(borrowed(leaf,len(leaf))),C.cast(off,Z),len(plan.O)-1,C.cast(mask,Z),
        C.cast(breaks,Z),len(breaks),stack.enter_context(borrowed(plan.map,plan.map_bytes)),plan.leaves,plan.groups,pos,
        0 if positions is None else len(positions),int(positions is not None))
    named=N+len(q)+len(leaf)+plan.map_bytes+(0 if positions is None else 8*len(positions))+C.sizeof(off)+C.sizeof(mask)+C.sizeof(breaks)+C.sizeof(a)
    yield a,named

def rate_shape(rates,G,L,end):
    M=len(rates)
    if not M or any(len(r)!=G or r[0]!=1 for r in rates):raise ValueError("actual complete grouped rate vectors with neutral group0")
    A=(Rate*(M*G))()
    for m,row in enumerate(rates):
        for g,r in enumerate(row):_remain(end);A[m*G+g]=rate(r,L)
    return A

def checked_rows(R,active):
    out=tuple((int(r.n),int(r.y))for r in R)
    if any(not 0<=y<=n for n,y in out)or out[0]!=(0,0)or sum(n for n,y in out)!=active:
        raise ArithmeticError("actual complete grouped public odds counts")
    return out

class PreparedProfile:
    """Reusable exact q endpoint histograms from one actual causal
    source partition, no raw/old observer during repeated evaluation.
    Caller owns source/packet lifetimes, and future rates must be
    constant on precisely these immutable groups. No stale relabeling.
    """
    def __init__(self,lib,plan,packet,positions,L,*,memory,other_named_bytes,end,physical_limit=None,physical=None):
        self.lib=bind(lib);self.plan=plan;self.L=L;self.end=end;self.h=None;self.memory=memory;self.other=other_named_bytes
        self.physical=physical;self.hard=_hard_cap(physical_limit,physical);self.named=0
        self.prep=None;self.receipt=None;start=perf_counter()
        with ExitStack()as S:
            x,z=S.enter_context(source_input(plan,packet,positions,S));self.source_named=z
            head,_=_head(self.hard,physical);cap=min(memory-other_named_bytes-z,head)
            if cap<=0:raise Refused("actual profile combined named/physical headroom")
            t=Stats();self.h=self.lib.public_odds_prepare(C.byref(x),cap,_remain(end),C.byref(t));self.prep=t.dict()
            if not self.h or not t.complete:
                self.close()
                if t.reason==1:raise ValueError("actual grouped odds source/native ABI")
                raise Refused(("actual grouped odds preparation",self.prep))
            self.named=int(t.named)
            if (t.requested,t.visited,t.docs,t.groups)!=(len(plan.raw),len(plan.raw)if positions is None else len(positions),len(plan.O)-1,plan.groups)or t.records!=2*t.active or not 0<=t.unique<=t.records or self.named>cap:
                self.close();raise ArithmeticError("actual complete grouped odds profile receipt")
            try:
                R=(Row*plan.groups)();_head(self.hard,physical,C.sizeof(R))
                if self.lib.public_odds_rows(self.h,R,plan.groups):raise ArithmeticError("actual grouped row ABI")
                self.rows=checked_rows(R,t.active);self.receipt=dict(self.prep,full_wrapper_prepare_seconds=perf_counter()-start)
            except BaseException:self.close();raise
    def evaluate(self,rates,*,bits=35,predicted=False,seconds=None):
        if not self.h:raise Refused("actual closed odds profile")
        end=self.end if seconds is None else min(self.end,perf_counter()+seconds);start=perf_counter()
        G=self.plan.groups;M=len(rates);extra=72*M*G+48*M+(32*M*G if predicted else 0)+C.sizeof(Stats)
        # Source remains live for this wrapper; retained profile counted
        # once in native cap, actual AS current head excludes it.
        if self.memory-self.other-self.source_named-self.named<extra:raise Refused("actual grouped odds rate packet cap")
        _head(self.hard,self.physical,extra);A=rate_shape(rates,G,self.L,end);Y=(Score*M)();P=(R32*(M*G))()if predicted else None
        head,_=_head(self.hard,self.physical);cap=min(self.memory-self.other-self.source_named-extra,self.named+head)
        t=Stats();rc=self.lib.public_odds_profile_score(self.h,A,M,Y,None if P is None else C.cast(P,Z),cap,bits,_remain(end),C.byref(t))
        if rc or not t.complete:
            if t.reason==1:raise ValueError("actual grouped odds rate/native ABI")
            raise Refused(("actual grouped odds score partial",t.dict()))
        if (t.groups,t.models,t.active)!=(G,M,self.prep["active"])or t.named>cap:raise ArithmeticError("actual grouped odds score receipt")
        _remain(end)
        return dict(scores=tuple(y.box()for y in Y),rows=self.rows,predicted=None if P is None else tuple(p.pair()for p in P),native=t.dict(),full_wrapper_score_seconds=perf_counter()-start)
    def close(self):
        if self.h:self.lib.public_odds_close(self.h);self.h=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

def direct(lib,plan,packet,positions,rates,L,*,memory,other_named_bytes,end,bits,physical_limit,physical,predicted=False):
    start=perf_counter();hard=_hard_cap(physical_limit,physical);a=bind(lib);G=plan.groups;M=len(rates)
    with ExitStack()as S:
        x,z=S.enter_context(source_input(plan,packet,positions,S))
        extra=72*M*G+48*M+16*G+(32*M*G if predicted else 0)+C.sizeof(Stats)
        if other_named_bytes+z+extra>=memory:raise Refused("actual direct odds rate packet cap")
        _head(hard,physical,extra);A=rate_shape(rates,G,L,end);Y=(Score*M)();R=(Row*G)();P=(R32*(M*G))()if predicted else None
        head,_=_head(hard,physical);cap=min(memory-other_named_bytes-z-extra,head);t=Stats()
        if cap<=0:raise Refused("actual direct odds working headroom")
        rc=a.public_odds_direct(C.byref(x),A,M,Y,None if P is None else C.cast(P,Z),R,cap,bits,_remain(end),C.byref(t))
        if rc or not t.complete:
            if t.reason==1:raise ValueError("actual direct odds source/native ABI")
            raise Refused(("actual direct odds partial",t.dict()))
        if (t.requested,t.visited,t.docs,t.groups,t.models)!=(len(plan.raw),len(plan.raw)if positions is None else len(positions),len(plan.O)-1,G,M)or t.named>cap:
            raise ArithmeticError("actual direct odds complete source receipt")
        _remain(end);rows=checked_rows(R,t.active)
        return dict(scores=tuple(y.box()for y in Y),rows=rows,predicted=None if P is None else tuple(p.pair()for p in P),native=t.dict(),
                    full_wrapper_score_seconds=perf_counter()-start,borrowed_named_bytes=z,caller_rate_packet_bytes=extra)

def choose(route,direct_cost,profile_cost):
    if route in("direct","profile"):return route
    if route!="auto":raise ValueError("actual native odds route")
    if direct_cost is None or profile_cost is None:return "direct"
    dl,dh=direct_cost;pl,ph=profile_cost
    if not 0<=dl<=dh or not 0<=pl<=ph:raise ValueError("actual full remaining cost intervals")
    return "profile"if ph<dl else "direct"

def score_odds(lib,cps,packet,tape,postings,L,*,memory,other_named_bytes,seconds,bits=35,physical_limit=None,physical=None,
               route="auto",direct_cost=None,profile_cost=None,predicted=False):
    """Actual portable decoded BOP1/BOC1 score, complete raw causal
    positions and full physical CP fee. Profile route only explicit or
    robust measured complete saving; otherwise direct exact fallback.
    No repeated old DGR traversal. Sparse profile refusal may fall back
    to direct on existing packet within original remaining resources."""
    start=perf_counter();end=start+seconds
    if any(type(x)is not int or x<0 for x in(memory,other_named_bytes))or memory<=other_named_bytes or not isfinite(seconds)or seconds<=0 or type(bits)is not int or not 2<=bits<=55:
        raise ValueError("actual odds complete resources")
    hard=_hard_cap(physical_limit,physical);_,as0=_head(hard,physical)
    out=None;failure=None;prep=None;fallback=None;pos_receipt=None;used=choose(route,direct_cost,profile_cost)
    try:
        raw,O,B=provenance(packet,tape);cps=tuple(cps);named=other_named_bytes+sum(len(x)for x in{id(x):x for x in(*cps,packet.cp)}.values())
        fixed=37*len(raw)+named+8*len(O)
        if fixed>=memory:raise Refused("actual existing q/raw/leaf named payload")
        plan=compile_odds(cps,packet,tape,L,map_cap=memory-fixed,end=end,physical=physical)
        P,pos_receipt=sparse_positions(plan,postings,L,cap=memory-fixed-plan.map_bytes,end=end,physical=physical)
        if used=="profile":
            try:
                with PreparedProfile(lib,plan,packet,P,L,memory=memory,other_named_bytes=named,end=end,physical_limit=physical_limit,physical=physical)as R:
                    prep=R.receipt;out=R.evaluate(plan.rates,bits=bits,predicted=predicted)
            except (Refused,Unresolved,MemoryError)as e:
                fallback=str(e)or type(e).__name__;_remain(end);used="direct"
        if used=="direct":
            out=direct(lib,plan,packet,P,plan.rates,L,memory=memory,other_named_bytes=named,end=end,bits=bits,physical_limit=physical_limit,physical=physical,predicted=predicted)
        _remain(end)
        rows=out["rows"];A=[]
        for m,((l,h),cp,rv)in enumerate(zip(out["scores"],cps,plan.rates)):
            f=8*(len(cp)-len(packet.cp))*(1<<bits)
            A.append(dict(raw_lo=l,raw_hi=h,fee=f,paid_lo=l-f,paid_hi=h-f,cp_bytes=len(cp),
                          active=sum(n for(n,y),r in zip(rows,rv)if r!=1),observed_group_hits=sum(y for(n,y),r in zip(rows,rv)if r!=1)))
        out["scores"]=tuple(A);out["actual_groups"]=plan.groups;out["warmups"]=plan.warmups
    except (Refused,Unresolved,MemoryError,OSError,AttributeError)as e:failure=str(e)or type(e).__name__;out=None
    wall=perf_counter()-start
    if wall>seconds:failure=failure or "actual odds complete wall deadline";out=None
    _,as1=_head(hard,physical)
    return dict(complete=failure is None,result=out,failure=failure,route=used,profile_prepare=prep,profile_fallback=fallback,
        sparse_support=pos_receipt,seconds=wall,old_observer_replays=0,bits=bits,physical_as_limit=hard,actual_as_start=as0,actual_as_end=as1,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope="actual decoded public odds full source; same q packet, hard AS separate")

