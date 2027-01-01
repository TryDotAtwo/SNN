"""Independent exact portable ROP1 full source score against decoded BOP1.

Borrow immutable original DGR set R32, actual prebyte public leaf tape,
and raw framing. Rebuild only actual old BOP corrections at ROP-active
events. Optional complete private rate ID buffer for the next proper
old-law adapter. No new DGR traversal or raw loader; no learned weights.
"""
from array import array
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter
import ctypes as C,resource,sys
from public_odds_native import Rate,Row,Score,rate_shape,provenance,U,Z,D,NIL
from broad_public_odds_pair import PairLeafModel
from broad_public_odds import rate_wire
from remote_odds_model import RemoteOdds
from predictive_state_operations import Refused
from semantic_shared_renewal_io import Unresolved
from dgr_target_ledger import _hard_cap,_head,_remain
from sqa_native import borrowed

I=C.c_uint32;NO=(1<<32)-1
class Rule(C.Structure):_fields_=[("lo",U),("hi",U),("rate",I*6)]
class Input(C.Structure):
    _fields_=[("raw",Z),("N",U),("q",Z),("leaf",Z),("off",Z),("docs",U),("mask",Z),("leaves",U),("maxdoc",U),
      ("old_map",Z),("old_warm",U),("recipe",Z),("address",Z),("rules",Z),("nr",U),("first",Z),("parent",Z),("age",Z),
      ("keys",U),("warm",U),("write_start",U)]
class Stats(C.Structure):
    _fields_=[(k,U)for k in ("requested","visited","active","docs","old_corrected","rate_count","keys","recipes",
      "searches","comps","writes","queue_growth","queue_peak_records","named","named_peak","log_calls","log_hits","complete","reason","id_width","id_written")]+[(k,D)for k in ("prepare_seconds","scan_seconds","seconds")]
    def dict(self):return {k:getattr(self,k)for k,t in self._fields_}
assert [C.sizeof(x)for x in(Rule,Input,Stats)]==[40,168,192]

def bank(A):
    """Private canonical IDs: neutral exactly0; all other actual
    rational rate values ordered by physical primitive rate encoding."""
    return (F(1),)+tuple(sorted({F(x)for x in A if x!=1},key=rate_wire))
def rate_bank(M):return bank(r for a in M.recipes for r in a.rates)

def bind(lib):
    a=C.CDLL(str(lib))if isinstance(lib,(str,bytes,Path))else lib;P=C.POINTER
    a.remote_odds_score.argtypes=[P(Input),P(Rate),U,P(Rate),U,P(Score),P(Row),Z,C.c_uint,U,C.c_uint,D,P(Stats)]
    a.remote_odds_score.restype=C.c_int;return a

@dataclass
class Result:
    receipt:dict
    # Private geometry; do NOT put source-level IDs or rate values in
    # public receipts. Buffer exists only after fully accepted replay.
    ids:object=None
    rates:tuple=()
    cp:bytes=b""
    raw:bytes=b""
    O:tuple=()
    def require_complete(self):
        if not self.receipt.get("complete"):raise Refused(("actual ROP incomplete replay",self.receipt.get("failure")))
        return self
    def bind(self,cp,raw,O):
        self.require_complete()
        if cp!=self.cp or raw is not self.raw or tuple(O)!=self.O:raise ValueError("actual source-bound ROP ID packet")

def score_rop(lib,cp,packet,tape,L,*,memory,other_named_bytes,seconds,bits=35,physical_limit=None,physical=None,output_ids=False):
    """Actual decoded ROP1 vs its embedded BOP1, both on the same
    frozen DGR mass and immutable causal public tape. All source
    observations including old-neutral writes; one pass, no candidate
    supplied trace. Full physical code fee. Resource refusals explicit.
    """
    start=perf_counter();end=start+seconds
    if type(cp)is not bytes or not cp.startswith(b"ROP1")or any(type(x)is not int or x<0 for x in(memory,other_named_bytes))or memory<=other_named_bytes or not isfinite(seconds)or seconds<=0 or type(bits)is not int or not 2<=bits<=55:
        raise ValueError("actual ROP full resource contract")
    hard=_hard_cap(physical_limit,physical);_,as0=_head(hard,physical)
    ids=None;failure=None;native=None;body=None;R=();raw=b"";O=()
    try:
        raw,O,B=provenance(packet,tape);M=RemoteOdds.read(cp);old=PairLeafModel.read(M.old)
        if M.wire()!=cp or old.wire()!=M.old or old.old!=packet.cp or old.mask!=packet.mask or M.mask!=packet.mask or M.base.cp!=B.cp or old.base.cp!=B.cp:
            raise ValueError("actual same canonical nested old/public source")
        N=len(raw);K=len(B.parent);maxdoc=max((b-a for a,b in zip(O,O[1:])),default=0)
        if maxdoc>=NIL or K>=NO or len(M.recipes)+1>=NO or len(M.R)!=K:raise Refused("actual ROP source/model index extent")
        A=tuple(tuple(map(L.checked,z))for z in old.compiled_pairs())
        if len(A)!=K or any(len(r)!=2 or min(r)<=0 for r in A):raise ValueError("actual decoded BOP row extent")
        OR=bank(r for row in A for r in row);R=rate_bank(M)
        if len(R)>NO or len(OR)>NO:raise Refused("actual ROP rate bank extent")
        oldid={r:i for i,r in enumerate(OR)};rid={r:i for i,r in enumerate(R)}
        # Impossible lower ages can never provide a remote source
        # value. No tracker needed for only impossible queries.
        D={}
        for a,k in zip(M.R,M.addresses):
            if a is not None and a.lo<=maxdoc:
                D[k]=max(D.get(k,0),a.lo)
        keys=tuple(sorted(D));index={k:j for j,k in enumerate(keys)}
        # Enumerate only immutable decoded actual public ancestry.
        # The compressed chain contains exactly required ancestors.
        if any(not 0<=k<K for k in keys):raise ValueError("actual ROP required public address")
        width=0 if not output_ids else 1 if len(R)<=256 else 2 if len(R)<=65536 else 4
        nr=len(M.recipes)+1
        maps=4*(5*K+len(keys))+8*len(keys)+40*nr
        outputs=width*N+72*(len(OR)+len(R))+16*len(R)+48+C.sizeof(Input)+C.sizeof(Stats)
        owned=sum(len(x)for x in{id(x):x for x in(cp,M.old,packet.cp)}.values())
        fixed=37*N+8*len(O)+32+owned+other_named_bytes
        if fixed+maps+outputs>=memory:raise Refused("actual ROP combined named packet cap")
        _head(hard,physical,maps+outputs)
        if sys.byteorder!="little"or any(array(t).itemsize!=w for t,w in(("B",1),("H",2),("I",4),("Q",8))):
            raise ValueError("actual ROP native little-endian packed ABI")
        Old=array("I",(oldid[r]for row in A for r in row));First=array("I");Parent=array("I")
        for j,p in enumerate(B.parent):
            _remain(end)
            if j and not 0<=p<j:raise ValueError("actual earlier old FNG ancestor")
            f=First[p]if j else NO
            if j in index:Parent.append(f);f=index[j]
            First.append(f)
        Recipe=array("I",M.ids);Address=array("I",(index[k]if a is not None and a.lo<=maxdoc else NO for a,k in zip(M.R,M.addresses)))
        Age=array("Q",(D[k]for k in keys))
        Rules=(Rule*nr)();Rules[0]=Rule(1,max(1,maxdoc+1),(I*6)())
        for j,a in enumerate(M.recipes,1):
            _remain(end);lo=min(a.lo,maxdoc+1);hi=maxdoc+1 if a.hi is None else min(a.hi,maxdoc+1)
            Rules[j]=Rule(lo,hi,(I*6)(*[rid[r]for r in a.rates]))
        if not(len(First)==len(Recipe)==len(Address)==K and len(Parent)==len(Age)==len(keys)):raise AssertionError("actual ROP compact maps")
        OA=rate_shape((OR,),len(OR),L,end);RA=rate_shape((R,),len(R),L,end)
        Y=Score();rows=(Row*len(R))();T=Stats()
        if width:ids=array({1:"B",2:"H",4:"I"}[width],[0])*N
        with ExitStack()as stack:
            q=memoryview(packet.masses).cast("B");stack.callback(q.release)
            leaf=memoryview(tape.leaf).cast("B");stack.callback(leaf.release)
            if len(q)!=32*N or len(leaf)!=4*N or not q.readonly or not leaf.readonly:raise ValueError("actual immutable complete old mass/public leaf packet")
            off=(U*len(O))(*O);mask=(U*4)(*((M.mask>>(64*j))&NIL for j in range(4)))
            def ptr(v):return None if not len(v)else stack.enter_context(borrowed(v,len(v)*v.itemsize))
            x=Input(stack.enter_context(borrowed(raw,N)),N,stack.enter_context(borrowed(q,len(q))),stack.enter_context(borrowed(leaf,len(leaf))),
                    C.cast(off,Z),len(O)-1,C.cast(mask,Z),K,maxdoc,ptr(Old),min(old.warmup,maxdoc+1),
                    ptr(Recipe),ptr(Address),C.cast(Rules,Z),nr,ptr(First),ptr(Parent),ptr(Age),len(keys),
                    min(M.warmup,maxdoc+1),min(M.write_start,maxdoc+1))
            # Actual packed extents. Named copy coexistence outside
            # these packets is subject to installed hard process AS.
            if maps!=sum(len(v)*v.itemsize for v in(Old,First,Parent,Recipe,Address,Age))+C.sizeof(Rules):raise AssertionError("actual ROP named maps")
            head,_=_head(hard,physical);cap=min(memory-fixed-maps-outputs,head)
            if cap<=0:raise Refused("actual ROP native working headroom")
            a=bind(lib)
            rc=a.remote_odds_score(C.byref(x),OA,len(OR),RA,len(R),C.byref(Y),rows,ptr(ids)if width else None,width,cap,bits,_remain(end),C.byref(T))
            native=T.dict()
            if rc or not T.complete:
                if T.reason==1:raise ValueError(("actual ROP native decoded source/ABI",native))
                raise Refused(("actual ROP partial native score",native))
            if (T.requested,T.visited,T.docs,T.rate_count,T.keys,T.recipes,T.id_width,T.id_written)!=(N,N,len(O)-1,len(R),len(keys),nr-1,width,N if width else 0)or T.named_peak>cap or T.old_corrected>T.active:
                raise ArithmeticError("actual ROP complete receipt")
            rowcounts=tuple((int(r.n),int(r.y))for r in rows)
            if sum(n for n,y in rowcounts)!=N or any(not 0<=y<=n for n,y in rowcounts)or N-rowcounts[0][0]!=T.active:raise ArithmeticError("actual ROP complete all-rate counts")
        _remain(end);lo,hi=Y.box();fee=8*(len(cp)-len(M.old))*(1<<bits)
        body=dict(raw_lo=lo,raw_hi=hi,fee=fee,paid_lo=lo-fee,paid_hi=hi-fee,cp_bytes=len(cp),
                  old_cp_bytes=len(M.old),old_cp_sha256=sha256(M.old).hexdigest(),cp_sha256=sha256(cp).hexdigest(),
                  borrowed_and_other_named=fixed,map_bytes=maps,output_bytes=outputs,rate_id_bytes=width*N,actual_native_cap=cap,
                  rate_counts=rowcounts,rate_id_order="neutral0; remaining exact rate_wire order; private values from decoded CP")
    except (Refused,Unresolved,MemoryError,OSError)as e:
        failure=str(e)or type(e).__name__;body=None;ids=None
    wall=perf_counter()-start
    if wall>seconds:failure=failure or "actual complete ROP wall deadline";body=None;ids=None
    _,as1=_head(hard,physical)
    receipt=dict(complete=failure is None and body is not None,result=body,native=native,failure=failure,seconds=wall,bits=bits,
      physical_as_limit=hard,actual_as_start=as0,actual_as_end=as1,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      old_observer_replays=0,scope="actual decoded ROP1 over decoded nested BOP1, original frozen R32; directed full source and code price")
    return Result(receipt,ids,R if body is not None else (),cp if body is not None else b"",raw if body is not None else b"",O if body is not None else ())

