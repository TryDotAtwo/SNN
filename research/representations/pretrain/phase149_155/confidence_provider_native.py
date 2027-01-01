"""Reusable exact actual ROP public parent schedule (no old mass).

The source packet records the latest eligible earlier writer for every
recipe-active cut, even if that actual ROP odds rate happens to be 1.
INACTIVE and MISSING distinct reserved IDs. Optional complete prior
rate-ID packet independent replay check. No old observer or model fit.
"""
from array import array
from contextlib import ExitStack,contextmanager
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter
import ctypes as C,resource,sys
from public_odds_native import U,Z,D,NIL
from remote_odds_model import RemoteOdds
from remote_odds_native import rate_bank
from predictive_state_operations import Refused
from semantic_shared_renewal_io import Unresolved
from dgr_target_ledger import _hard_cap,_head,_remain,_frames
from sqa_native import borrowed

I=C.c_uint32;NO=(1<<32)-1
class Rule(C.Structure):_fields_=[("lo",U),("hi",U),("rate",I*6)]
class Input(C.Structure):
    _fields_=[("raw",Z),("N",U),("leaf",Z),("off",Z),("docs",U),("mask",Z),("leaves",U),("maxdoc",U),
        ("recipe",Z),("address",Z),("rules",Z),("nr",U),("first",Z),("parent",Z),("age",Z),("keys",U),("warm",U),("write_start",U)]
class Stats(C.Structure):
    _fields_=[(k,U)for k in ("requested","visited","docs","recipe_calls","present","missing","nonneutral","keys","recipes",
        "searches","comps","writes","queue_growth","queue_peak_records","named","named_peak","complete","reason","output_width",
        "output_written","rate_check","rate_checked","max_age")]+[(k,D)for k in ("prepare_seconds","scan_seconds","seconds")]
    def dict(self):return {k:getattr(self,k)for k,t in self._fields_}
assert [C.sizeof(x)for x in(Rule,Input,Stats)]==[40,144,208]
TYPES={1:"B",2:"H",4:"I",8:"Q"}
def width(maxvalue,reserved=0):
    for w in TYPES:
        if maxvalue+reserved<1<<(8*w):return w
    raise Refused("actual packed unsigned ID extent")
def bind(lib):
    a=C.CDLL(str(lib))if isinstance(lib,(str,bytes,Path))else lib
    a.confidence_provider_schedule.argtypes=[C.POINTER(Input),U,Z,C.c_uint,Z,C.c_uint,U,D,C.POINTER(Stats)]
    a.confidence_provider_schedule.restype=C.c_int;return a

def source(M,tape):
    raw=tape.raw;O=_frames(raw,tape.O)
    if type(raw)is not bytes or tape.N!=len(raw)or tape.base!=M.base.cp or tape.B.cp!=M.base.cp:
        raise ValueError("actual same immutable decoded ROP public source")
    return raw,O,tape.B

@dataclass(frozen=True)
class Plan:
    M:object;tape:object;raw:bytes;O:tuple;rates:tuple
    recipe:object;address:object;rules:object;first:object;parent:object;age:object
    maxdoc:int;named:int
    @property
    def leaves(self):return len(self.recipe)
    @property
    def keys(self):return len(self.age)

def compile_provider(M,tape,L,*,map_cap,end,physical=None):
    raw,O,B=source(M,tape);N=len(raw);K=len(B.parent);maxdoc=max((b-a for a,b in zip(O,O[1:])),default=0)
    if maxdoc>=NIL or K>=NO or len(M.recipes)+1>=NO or len(M.R)!=K:
        raise Refused("actual ROP ancestry/index extent")
    rates=rate_bank(M);rid={r:i for i,r in enumerate(rates)}
    if len(rates)>NO:raise Refused("actual provider rate ID extent")
    D={}
    for a,k in zip(M.R,M.addresses):
        if a is not None and a.lo<=maxdoc:D[k]=max(D.get(k,0),a.lo)
    J=tuple(sorted(D));ix={k:j for j,k in enumerate(J)}
    if any(not 0<=k<K for k in J):raise ValueError("actual required old ancestor")
    nr=len(M.recipes)+1;named=12*K+12*len(J)+40*nr
    if named>map_cap:raise Refused("actual compact provider map cap")
    if physical is not None:physical.admit(named)
    if sys.byteorder!="little"or any(array(t).itemsize!=w for w,t in TYPES.items()):raise ValueError("actual native packed source ABI")
    First=array("I");Parent=array("I")
    for j,p in enumerate(B.parent):
        _remain(end)
        if j and not 0<=p<j:raise ValueError("actual earlier FNG ancestor")
        f=First[p]if j else NO
        if j in ix:Parent.append(f);f=ix[j]
        First.append(f)
    Recipe=array("I",M.ids);Address=array("I",(ix[k]if a is not None and a.lo<=maxdoc else NO for a,k in zip(M.R,M.addresses)))
    Age=array("Q",(D[k]for k in J));Rules=(Rule*nr)();Rules[0]=Rule(1,maxdoc+1,(I*6)())
    for j,a in enumerate(M.recipes,1):
        _remain(end);lo=min(a.lo,maxdoc+1);hi=maxdoc+1 if a.hi is None else min(a.hi,maxdoc+1)
        Rules[j]=Rule(lo,hi,(I*6)(*[rid[r]for r in a.rates]))
    if named!=sum(len(v)*v.itemsize for v in(Recipe,Address,First,Parent,Age))+C.sizeof(Rules):raise AssertionError("actual provider map accounting")
    return Plan(M,tape,raw,O,rates,Recipe,Address,Rules,First,Parent,Age,maxdoc,named)

@contextmanager
def provider_input(P,stack):
    M=P.M;raw,O,B=source(M,P.tape);N=len(raw)
    if raw is not P.raw or O!=P.O:raise ValueError("actual provider-plan source binding")
    leaf=memoryview(P.tape.leaf).cast("B");stack.callback(leaf.release)
    if len(leaf)!=4*N or not leaf.readonly:raise ValueError("actual immutable prebyte leaf packet")
    off=(U*len(O))(*O);mask=(U*4)(*((M.mask>>(64*j))&NIL for j in range(4)))
    def ptr(v):return None if not len(v)else stack.enter_context(borrowed(v,len(v)*v.itemsize))
    x=Input(None if not N else stack.enter_context(borrowed(raw,N)),N,None if not N else stack.enter_context(borrowed(leaf,len(leaf))),
        C.cast(off,Z),len(O)-1,C.cast(mask,Z),P.leaves,P.maxdoc,ptr(P.recipe),ptr(P.address),C.cast(P.rules,Z),len(P.rules),
        ptr(P.first),ptr(P.parent),ptr(P.age),P.keys,min(M.warmup,P.maxdoc+1),min(M.write_start,P.maxdoc+1))
    yield x,ptr

@dataclass
class Result:
    receipt:dict
    remote:object=None
    cp:bytes=b""
    raw:bytes=b""
    O:tuple=()
    @property
    def inactive(self):return (1<<(8*self.receipt["native"]["output_width"]))-1
    @property
    def missing(self):return self.inactive-1
    def require_complete(self):
        if not self.receipt.get("complete"):raise Refused(("actual incomplete ROP parent packet",self.receipt.get("failure")))
        return self
    def bind(self,cp,raw,O):
        self.require_complete()
        if cp!=self.cp or raw is not self.raw or tuple(O)!=self.O:raise ValueError("actual bound immutable ROP parent packet")

def provider_schedule(lib,cp,tape,L,*,memory,other_named_bytes,seconds,physical_limit=None,physical=None,expected=None):
    """Actual no-mass full ROP recipe parent schedule with optional
    independent accepted old-rate ID parity check. The parent packet
    is private derived state, not a CP or public corpus artifact."""
    start=perf_counter();end=start+seconds
    if type(cp)is not bytes or not cp.startswith(b"ROP1")or any(type(x)is not int or x<0 for x in(memory,other_named_bytes))or memory<=other_named_bytes or not isfinite(seconds)or seconds<=0:
        raise ValueError("actual provider resource contract")
    hard=_hard_cap(physical_limit,physical);_,as0=_head(hard,physical)
    failure=None;native=None;out=None;raw=b"";O=()
    try:
        M=RemoteOdds.read(cp);raw,O,B=source(M,tape);N=len(raw);w=width(max(0,N-1),2)
        expected_bytes=0;ew=0
        if expected is not None:
            expected.require_complete();expected.bind(cp,raw,O)
            if tuple(expected.rates)!=rate_bank(M):raise ValueError("actual independently certified same prior rate bank")
            T=expected.receipt["native"];ew=T["id_width"]
            if not T["complete"]or T["id_written"]!=N or ew not in(1,2,4)or expected.ids is None:
                raise ValueError("actual complete prior rate ID extent")
            expected_bytes=ew*N
        fixed=5*N+8*len(O)+32+len(cp)+other_named_bytes+expected_bytes+w*N+C.sizeof(Input)+C.sizeof(Stats)
        if fixed>=memory:raise Refused("actual provider combined packet cap")
        P=compile_provider(M,tape,L,map_cap=memory-fixed,end=end,physical=physical)
        _head(hard,physical,w*N+C.sizeof(Input)+C.sizeof(Stats));out=array(TYPES[w],[0])*N
        with ExitStack()as stack:
            x,ptr=stack.enter_context(provider_input(P,stack));ep=None
            if expected is not None:
                E=memoryview(expected.ids).cast("B");stack.callback(E.release)
                if len(E)!=expected_bytes:raise ValueError("actual prior rate packet extent")
                ep=stack.enter_context(borrowed(E,len(E)))if len(E)else None
            head,_=_head(hard,physical);cap=min(memory-fixed-P.named,head)
            if cap<=0:raise Refused("actual causal provider native headroom")
            T=Stats();a=bind(lib);rc=a.confidence_provider_schedule(C.byref(x),len(P.rates),ptr(out),w,ep,ew,cap,_remain(end),C.byref(T));native=T.dict()
            if rc or not T.complete:
                if T.reason==1:raise ValueError(("actual provider/source ABI or verified rate mismatch",native))
                raise Refused(("actual provider partial",native))
            if (T.requested,T.visited,T.docs,T.output_width,T.output_written,T.rate_checked)!=(N,N,len(O)-1,w,N,N if expected is not None else 0)or T.recipe_calls!=T.present+T.missing or T.nonneutral>T.recipe_calls or T.named_peak>cap:
                raise ArithmeticError("actual complete provider receipt")
        _remain(end)
    except (Refused,Unresolved,MemoryError,OSError)as e:failure=str(e)or type(e).__name__;out=None
    wall=perf_counter()-start
    if wall>seconds:failure=failure or "actual complete provider deadline";out=None
    _,as1=_head(hard,physical)
    ok=failure is None and out is not None
    receipt=dict(complete=ok,failure=failure,native=native,seconds=wall,cp_sha256=sha256(cp).hexdigest(),cp_bytes=len(cp),
        old_observer_replays=0,mass_queries=0,physical_as_limit=hard,actual_as_start=as0,actual_as_end=as1,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        parent_bytes=len(out)*out.itemsize if ok else None,inactive=(1<<(8*w))-1 if ok else None,missing=(1<<(8*w))-2 if ok else None,
        map_bytes=P.named if ok else None,caller_named_bytes=fixed if ok else None,native_cap=cap if ok else None,
        scope="actual complete ROP recipe coverage, prior positions, separate nonneutral count; no old mass")
    return Result(receipt,out,cp if ok else b"",raw if ok else b"",O if ok else ())

