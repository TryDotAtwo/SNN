"""Actual portable BPX1 one-parent forest source compilation/replay.

Any decoded local stochastic program over the supplied latest and
previous singleton ports is eligible if its exact emitted row has at
most one live external dependency for the actual availability/alias
pattern. Local arbitrary New/Scan/strict operation banks are integrated
using the owner's exact reference. Unsupported true multi-parent or
retained-list invocation uses the existing generic semantics/fallback.
"""
from array import array
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from struct import Struct
from time import perf_counter
import ctypes as C,resource,sys
from broad_provider_overlay import Model,Bound,LATEST,PREVIOUS,RETAINED,source_gates
from persistent_broad_roles import Plan as ActualPlan,compile_call
from broad_categorical_roles import Posterior,Variable
from public_odds_native import Score,U,Z,D,NIL
from broad_channel_native import R32,r32
from confidence_provider_native import I,NO,TYPES
from predictive_state_operations import Refused
from semantic_shared_renewal_io import Unresolved
from dgr_target_ledger import _hard_cap,_head,_remain,_frames
from sqa_native import borrowed

class Plan(C.Structure):_fields_=[("row",I),("port",I)]
class Row(C.Structure):_fields_=[("p",R32*4)]
class Input(C.Structure):
    _fields_=[("raw",Z),("N",U),("mean",Z),("scale",U),("leaf",Z),("off",Z),("docs",U),("mask",Z),
        ("remote",Z),("pwidth",U),("leaves",U),("recipe",Z),("nrecipe",U),("warm",U),("write_start",U),
        ("dispatch",Z),("ncalls",U),("plans",Z),("rows",Z),("nrows",U),("modes",U)]
class Stats(C.Structure):
    _fields_=[(k,U)for k in ("requested","visited","docs","born","recipe_calls","selected_calls","nonneutral","edges","roots",
      "parent_support","neutral_skips","mean_reads","full_messages","full_root_factors","det_factors","hard_factors","gauge_shifts",
      "dense_docs","sparse_docs","message_peak","mark_peak","rank_peak","named","named_peak","log_calls","log_hits","forced_cuts",
      "support_mean_reads","complete","reason")]+[(k,D)for k in ("validate_seconds","prepare_seconds","score_seconds","seconds")]
    def dict(self):return {k:getattr(self,k)for k,t in self._fields_}
assert [C.sizeof(x)for x in(Plan,Row,Input,Stats)]==[8,128,168,272]
HALF=(F(1,2),F(1,2));NEUTRAL=HALF+HALF

def bind(lib):
    a=C.CDLL(str(lib))if isinstance(lib,(str,bytes,Path))else lib
    a.bpx_forest_score.argtypes=[C.POINTER(Input),C.POINTER(Score),U,C.c_uint,D,C.POINTER(Stats)]
    a.bpx_forest_score.restype=C.c_int;return a

def pattern_ports(p):
    """Actual available (latest,previous) port IDs; same timestamp
    aliases one clamped variable. Pattern bits 1/2, 4 both alias."""
    if p==0:return {}
    if p==1:return {LATEST:0}
    if p==2:return {PREVIOUS:0}
    if p==3:return {LATEST:0,PREVIOUS:1}
    if p==4:return {LATEST:0,PREVIOUS:0}
    raise ValueError("actual available port pattern")

def invocation(M,k,pat,L,gate_cap,ref_cap,end):
    """Exact output conditional rows from real decoded local program.
    Missing unseeded selector disables entire binding just as actual
    Handles.plan. Missing seeded selectors are independent proper
    local variables. Shared timestamp references alias one draw.
    """
    if k is None:return 0,NEUTRAL
    C0=M.calls[k];ports=pattern_ports(pat);n=0 if not ports else max(ports.values())+1
    args=[]
    for j,q in enumerate(C0.selectors):
        port=LATEST if q.port==RETAINED else q.port
        if port not in ports and (not C0.seeds or C0.seeds[j] is None):return 0,NEUTRAL
    for j,q in enumerate(C0.selectors):
        _remain(end)
        port=LATEST if q.port==RETAINED else q.port
        if q.port==RETAINED and q.all_handles and port in ports:
            return 3,NEUTRAL  # actual full eligible list not in selected parent packet
        args.append(None if port not in ports else(ports[port],))
    P=ActualPlan(0,Bound(k,C0.selectors),tuple(args),());A=[]
    for assignment in product((0,1),repeat=n):
        _remain(end);Q=Posterior(L)
        for j,x in enumerate(assignment):
            if Q.step(Variable(j,2,None,prior=(F(1-x),F(x))),(F(1),F(1)))!=1:
                raise AssertionError("actual deterministic local parent clamp")
        row=None
        for g in compile_call(M,P,n,L,gate_cap,ref_cap):
            _remain(end)
            if g.target:
                row=tuple(map(L.checked,Q.predict(g.V)))
                # All later local internal gates are proper and have no
                # external write in BPX; they integrate identically to1.
                break
            if Q.step(g.V,(F(1),)*g.V.dim)!=1:raise AssertionError("actual complete proper local pretarget gate")
            Q.drop(g.drop_after)
        if row is None or len(row)!=2 or min(row)<=0 or L.add(*row)!=1:
            raise ValueError("actual strict proper emitted BPX conditional row")
        A.append(row)
    if not n or all(r==A[0]for r in A):return 0,A[0]+A[0]
    if n==1:
        # Both alias pattern intentionally names latest (same draw).
        p=1 if LATEST in ports else 2
        return p,A[0]+A[1]
    # Exact finite semantic support quotient; no guessed arity cutoff.
    # Both distinct ports. Enumerated rows (l,p) lexicographic.
    if A[0]==A[1] and A[2]==A[3]:return 1,A[0]+A[2]
    if A[0]==A[2] and A[1]==A[3]:return 2,A[0]+A[1]
    return 3,NEUTRAL

@dataclass(frozen=True)
class Layout:
    recipe:object;dispatch:object;plans:object;rows:tuple
    nr:int;nc:int;warm:int;write_start:int;named:int;receipt:dict

def compile_layout(M,tape,L,gate_cap,ref_cap,*,cap,end,physical=None):
    R=M.provider;K=len(R.base.parent);nr=len(R.recipes)+1;nc=len(M.calls)+1
    if K>=NO or nr>=NO or nc>=NO or len(R.ids)!=K:raise Refused("actual BPX derived map extent")
    O=tuple(tape.O);maxdoc=max((b-a for a,b in zip(O,O[1:])),default=0)
    if maxdoc>=NIL:raise Refused("actual BPX document age extent")
    fixed=4*K+12*nr+40*nc
    if fixed+128>cap:raise Refused("actual BPX decoded dispatch/local plan cap")
    if physical is not None:physical.admit(fixed+128)
    recipe=array("I",R.ids);dispatch=array("I");active=set()
    for r in range(nr):
        for p in(0,1,2):
            _remain(end);k=M.choose(r,p);j=0 if k is None else k+1
            dispatch.append(j)
            if j:active.add(j)
            L.work(1,len(dispatch)+len(active),"actual decoded BPX recipe dispatch")
    A=(Plan*(5*nc))();rows=[NEUTRAL];ids={NEUTRAL:0};unsupported=0;refused=0;counts=defaultdict(int)
    for k in sorted(active):
        for p in range(5):
            _remain(end)
            try:port,row=invocation(M,k-1,p,L,gate_cap,ref_cap,end)
            except (Refused,RecursionError):
                _remain(end);port,row=3,NEUTRAL;refused+=1
            if port==3:unsupported+=1
            j=ids.get(row)
            if j is None:
                j=len(rows)
                if j>=NO or fixed+128*(j+1)>cap:raise Refused("actual strict effective row bank cap")
                ids[row]=j;rows.append(row)
            A[5*k+p]=Plan(j,port);counts[port]+=1
            L.work(1,len(rows)+len(A),"actual effective binary port-conditioned local row")
    named=4*(len(recipe)+len(dispatch))+C.sizeof(A)+128*len(rows)
    if named!=fixed+128*len(rows)or named>cap:raise AssertionError("actual BPX effective packed layout")
    return Layout(recipe,dispatch,A,tuple(rows),nr,nc,min(R.warmup,maxdoc+1),min(R.write_start,maxdoc+1),named,
        dict(decoded_calls=nc-1,reachable_calls=len(active),effective_rows=len(rows),unsupported_patterns=unsupported,local_refused_patterns=refused,port_counts=dict(counts),layout_bytes=named))

def provenance(M,tape,provider,grid):
    raw=tape.raw;O=_frames(raw,tape.O);N=len(raw)
    R=M.provider;C0=M.channels[0]
    if type(raw)is not bytes or tape.N!=N or tape.base!=R.base.cp or tape.B.cp!=R.base.cp or len(M.channels)!=1 or not C0.binary_set or C0.groups[0]!=R.mask:
        raise ValueError("actual same canonical BPX fair carrier/public source")
    provider.require_complete();provider.bind(M.old,raw,O)
    T=provider.receipt["native"];pw=T["output_width"]
    if not T["complete"]or pw not in(1,2,4,8)or(T["requested"],T["visited"],T["output_written"],T["docs"])!=(N,N,N,len(O)-1):
        raise ValueError("actual complete same ROP parent graph")
    grid.require_complete();grid.bind(M.old,raw,O)
    if grid.cp!=M.old or grid.raw is not raw or tuple(grid.O)!=O or grid.N!=N or type(grid.bits)is not int or not 0<=grid.bits<=61 or grid.scale!=1<<grid.bits:
        raise ValueError("actual complete same ROP neutral mean grid")
    if sys.byteorder!="little"or any(array(t).itemsize!=w for w,t in TYPES.items()):raise ValueError("actual BPX little-endian packed ABI")
    return raw,O,N,pw,T

def generic_score(cps,M,S,provider,grid,L,bits,end,gate_cap,ref_cap,graph_records,component_records,compiled=None,route="auto",physical=None):
    """Reuse existing exact positive component/DAG runtime for actual
    BPX full source gates. Selected parent packet does NOT support a
    true retained-list port; actual general provider fallback needed.
    No old observer, same actual mean grid.
    """
    from persistent_factor_runtime import doc_packets,Unaries,score_document
    if S.old_cp!=M.old or S.tape.raw is not grid.raw or tuple(S.O)!=tuple(grid.O)or S.N!=grid.N or S.tape.base!=M.provider.base.cp:
        raise ValueError("actual same generic BPX frozen source")
    if M.all_port:raise Refused("actual retained-list BPX needs complete actual port provider")
    class Producer:
        complete=False
        def bind(self,cp,old,raw,O):
            if cp!=M.wire()or old!=M.old or raw is not grid.raw or tuple(O)!=tuple(grid.O):raise ValueError("actual generic BPX provider binding")
            provider.bind(old,raw,O)
        def __call__(self,X,S0,L0,g,r):
            yield from source_gates(X,S0,provider,L0,g,r,physical)
            self.complete=True
        def require_complete(self):
            if not self.complete:raise Refused("actual generic BPX source incomplete")
    modes=tuple(Model.read(cp).mode for cp in cps);A={m:[0,0]for m in modes};tele=defaultdict(int);rec={m:defaultdict(int)for m in modes}
    V=memoryview(grid.means).cast("B");R=Struct("<qq")
    try:
        def w(r,c):
            l,h=R.unpack_from(V,16*r.pos);s=grid.scale
            if not -s<=l<=h<=s:raise ValueError("actual generic BPX mean")
            return ((F(s+l,s),F(s+h,s)),(F(s-h,s),F(s-l,s)))
        U0=Unaries(M,S,L,w,graph_records)
        for d,G in doc_packets(M,S,L,gate_cap,ref_cap,graph_records,end,Producer(),tele):
            _remain(end);U0.reset()
            for m in modes:
                q,z=score_document(M,G,U0,L,bits,component_records,end,m,compiled,route)
                a,b=A[m];A[m]=[None if a is None or q[0]is None else a+q[0],b+q[1]]
                rec[m]["documents"]+=1;rec[m]["route:"+z["route"]]+=1
        _remain(end)
    finally:V.release()
    return A,dict(gate_counts=dict(tele),mode_stats={m:dict(q)for m,q in rec.items()})

def score_bpx(lib,cps,tape,provider,grid,L,*,memory,other_named_bytes,seconds,gate_cap,ref_cap,bits=35,
              physical_limit=None,physical=None,generic=None):
    """Actual matched BPX1 mode CPs, exact directed full raw source
    gain and full physical fee. One local compile and native forest
    pass for all requested modes. Unsupported actual multi-parent
    pattern or resource refusal explicit; optional existing checked
    general BPX component/DAG fallback on same remaining deadline.
    """
    start=perf_counter();end=start+seconds;cps=tuple(cps)
    if not cps or any(type(cp)is not bytes for cp in cps)or any(type(x)is not int or x<0 for x in(memory,other_named_bytes))or memory<=other_named_bytes or not isfinite(seconds)or seconds<=0 or type(bits)is not int or not 2<=bits<=55 or type(gate_cap)is not int or gate_cap<1 or type(ref_cap)is not int or ref_cap<1:
        raise ValueError("actual complete BPX resource contract")
    hard=_hard_cap(physical_limit,physical);_,as0=_head(hard,physical)
    models=tuple(Model.read(cp)for cp in cps);M=models[0].with_mode(0);w=M.wire();modes=tuple(X.mode for X in models)
    if len(set(modes))!=len(modes)or any(X.with_mode(0).wire()!=w or X.wire()!=cp for X,cp in zip(models,cps)):
        raise ValueError("actual matched canonical BPX body/modes")
    failure=None;native=None;layout=None;out=None;fallback=None;raw,O,N,pw,T=provenance(M,tape,provider,grid)
    try:
        extra=0
        q=getattr(grid,"q",None)
        if q is not None:
            V=memoryview(q);extra=V.nbytes;V.release()
        owned=sum(len(x)for x in{id(x):x for x in(*cps,M.old,w)}.values())
        fixed=(21+pw)*N+8*len(O)+32+owned+extra+other_named_bytes+C.sizeof(Input)+C.sizeof(Stats)+3*C.sizeof(Score)
        if fixed>=memory:raise Refused("actual BPX combined source/parent/grid named payload")
        X=compile_layout(M,tape,L,gate_cap,ref_cap,cap=memory-fixed,end=end,physical=physical);layout=X.receipt
        _head(hard,physical,128*len(X.rows));A=(Row*len(X.rows))()
        for j,row in enumerate(X.rows):
            _remain(end);A[j]=Row((R32*4)(*[r32(p,L)for p in row]))
        with ExitStack()as stack:
            mean=memoryview(grid.means).cast("B");stack.callback(mean.release)
            leaf=memoryview(tape.leaf).cast("B");stack.callback(leaf.release)
            remote=memoryview(provider.remote).cast("B");stack.callback(remote.release)
            if len(mean)!=16*N or len(leaf)!=4*N or len(remote)!=pw*N or not mean.readonly or not leaf.readonly:
                raise ValueError("actual immutable BPX neutral mean/public/parent packets")
            off=(U*len(O))(*O);mask=(U*4)(*((M.provider.mask>>(64*j))&NIL for j in range(4)))
            def ptr(v):return None if not len(v)else stack.enter_context(borrowed(v,len(v)*(v.itemsize if isinstance(v,array)else 1)))
            x=Input(None if not N else stack.enter_context(borrowed(raw,N)),N,ptr(mean),grid.scale,ptr(leaf),C.cast(off,Z),len(O)-1,C.cast(mask,Z),
               ptr(remote),pw,len(X.recipe),ptr(X.recipe),X.nr,X.warm,X.write_start,ptr(X.dispatch),X.nc,C.cast(X.plans,Z),C.cast(A,Z),len(A),sum(1<<m for m in modes))
            head,_=_head(hard,physical);cap=min(memory-fixed-X.named,head)
            if cap<=0:raise Refused("actual BPX native message headroom")
            Y=(Score*3)();S=Stats();a=bind(lib);rc=a.bpx_forest_score(C.byref(x),Y,cap,bits,_remain(end),C.byref(S));native=S.dict()
            if rc or not S.complete:
                if S.reason==1:raise ValueError(("actual BPX decoded source/native ABI",native))
                raise Refused(("actual BPX forest resource/semantic scope",native))
            if (S.requested,S.visited,S.docs,S.recipe_calls)!=(N,N,len(O)-1,T["recipe_calls"])or S.edges+S.roots!=S.born or 0 in modes and S.full_messages!=S.edges or S.named_peak>cap:
                raise ArithmeticError("actual complete BPX source receipt")
            _remain(end);A0={m:Y[m].box()for m in modes}
        out=(A0,dict(route="actual effective one-parent forest",caller_named_bytes=fixed,layout_bytes=X.named,native_cap=cap))
    except(Refused,Unresolved,MemoryError,OSError)as e:
        failure=str(e)or type(e).__name__
        if generic is not None and perf_counter()<end:
            try:
                A0,Z0=generic_score(cps,M,generic["source"],provider,grid,L,bits,end,gate_cap,ref_cap,
                    generic["graph_records"],generic["component_records"],generic.get("compiled"),generic.get("route","auto"),physical)
                out=(A0,dict(route="actual generic exact component/DAG fallback",**Z0));fallback=failure;failure=None
            except(Refused,Unresolved,MemoryError,OSError,RecursionError)as e2:fallback=str(e2)or type(e2).__name__
    wall=perf_counter()-start
    if wall>seconds:failure=failure or "actual complete BPX wall deadline";out=None
    A0=[];ok=failure is None and out is not None
    for cp,m in zip(cps,modes):
        lo,hi=out[0][m]if ok else(None,None);fee=8*(len(cp)-len(M.old))*(1<<bits)
        A0.append(dict(mode=m,complete=ok,raw_lo=lo,raw_hi=hi,fee=fee,paid_lo=None if lo is None else lo-fee,
            paid_hi=None if hi is None else hi-fee,cp_bytes=len(cp),cp_sha256=sha256(cp).hexdigest()))
    _,as1=_head(hard,physical)
    return dict(complete=ok,results=tuple(A0),failure=failure,native=native,layout=layout,
        route=out[1]if ok else None,generic_fallback=fallback,old_cp_sha256=sha256(M.old).hexdigest(),old_cp_bytes=len(M.old),
        bits=bits,seconds=wall,old_observer_replays=0,provider_replays=0,physical_as_limit=hard,actual_as_start=as0,actual_as_end=as1,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

