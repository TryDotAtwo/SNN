"""Exact scalar confidence threshold compilation + robust native RCP1.

Reuse complete source-bound actual ROP parent schedule and immutable
original DGR R32 set mass. No repeated DGR, provider replay, fitting,
dataset loader, or dense q'' construction. Generic finite binary
classifier, including arbitrary linear-tree codebook. Native direct
outer score and shared-write ambiguity forest retain exact semantics.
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
from confidence_quantizer import Quantizer,ScalarClassifier
from confidence_odds import Model,n_codes
from broad_public_odds_pair import PairLeafModel
from public_odds_native import Rate,Score,rate_shape,provenance,U,Z,D,NIL
from broad_channel_native import R32,r32
from remote_odds_native import rate_bank,bank
from confidence_provider_native import Rule,NO,I,TYPES
from predictive_state_operations import Refused
from semantic_shared_renewal_io import Unresolved
from dgr_target_ledger import _hard_cap,_head,_remain
from sqa_native import borrowed

class Cut(C.Structure):_fields_=[("value",R32),("at",I),("after",I)]
class Pair(C.Structure):_fields_=[("key",U),("product",I),("pad",I)]
class Head(C.Structure):_fields_=[("begin",U),("end",U),("dense",U),("dep",U),("fixed",I*6)]
class HCell(C.Structure):_fields_=[("key",U),("rate",I),("pad",I)]
class Input(C.Structure):
    _fields_=[("raw",Z),("N",U),("q",Z),("leaf",Z),("off",Z),("docs",U),("leaves",U),("mask",Z),
      ("remote",Z),("pwidth",U),("old_map",Z),("old_warm",U),("recipe",Z),("rules",Z),("nr",U),("warm",U),
      ("product_map",Z),("product_sparse",Z),("nold",U),("nrop",U),("npair",U),
      ("products",Z),("nproduct",U),("toff",Z),("cuts",Z),("ncut",U),
      ("head_map",Z),("heads",Z),("nh",U),("dense",Z),("ndense",U),("sparse",Z),("nsparse",U),
      ("rates",Z),("nrate",U),("ncode",U),("pulled",U)]
class Stats(C.Structure):
    _fields_=[(k,U)for k in ("requested","visited","docs","recipe_calls","head_calls","dependent_reads","used_writes",
      "certified_writes","ambiguous_writes","ambiguous_cells","ambiguous_edges","q_reads","class_queries","cut_comps","code_pieces",
      "rewards","edge_pairs","dense_docs","sparse_docs","tag_bytes_peak","node_peak","cell_peak","named","named_peak","log_calls","log_hits","complete","reason")]+[(k,D)for k in ("validate_seconds","mark_seconds","score_seconds","seconds")]
    def dict(self):return {k:getattr(self,k)for k,t in self._fields_}
assert [C.sizeof(x)for x in(Cut,Pair,Head,HCell,Input,Stats)]==[40,16,56,16,296,256]

def bind(lib):
    a=C.CDLL(str(lib))if isinstance(lib,(str,bytes,Path))else lib
    a.confidence_threshold_score.argtypes=[C.POINTER(Input),C.POINTER(Score),U,C.c_uint,D,C.POINTER(Stats)]
    a.confidence_threshold_score.restype=C.c_int
    a.confidence_threshold_classify.argtypes=[C.POINTER(Input),Z,U,C.c_uint,Z,C.c_uint,U,D,C.POINTER(Stats)]
    a.confidence_threshold_classify.restype=C.c_int;return a

def scalar_cuts(Q,L,end,records):
    """Every actual test of a finite binary confidence classifier is
    affine in p1 because p0=1-p1. Unreachable tree branch cuts allowed;
    only genuine semantic table discontinuities survive compilation."""
    if Q.K!=2 or not Q.tag:raise Refused("actual finite scalar confidence interface")
    if Q.tag==1:
        if len(Q.cuts)>records:raise Refused("actual classifier cut cap")
        return tuple(map(L.checked,Q.cuts))
    D=set();A=[Q.T]
    while A:
        _remain(end);x=A.pop()
        if not x[0]:continue
        _,v,t,a,b=x;s=L.add(v[1],-v[0])
        if s:
            p=L.div(L.add(t,-v[0]),s)
            if 0<=p<=1:D.add(p)
        A.extend((a,b))
        if len(D)+len(A)>records:raise Refused("actual scalar confidence tree cut cap")
        L.work(1,len(D)+len(A),"actual affine simplex-cut extraction")
    return tuple(sorted(D))

def odds(R,q,L):
    R,q=L.checked(R),L.checked(q)
    if R<=0 or not 0<=q<=1:raise ValueError("actual positive scalar odds transform")
    d=L.add(1,L.mul(L.add(R,-1),q))
    return L.div(L.mul(R,q),d)
def inverse_odds(R,h,L):
    # Exact positive-denominator Mobius inverse.
    return L.div(h,L.add(R,L.mul(L.add(1,-R),h)))
def confidence(q,y,L):
    q=L.checked(q)
    if not 0<=q<=1 or y not in(0,1):raise ValueError("actual scalar observed-group confidence")
    half=F(1,2)
    if y:return F(0)if q<=half else L.add(1,-L.div(half,q))
    return F(1)if q>=half else L.div(half,L.add(1,-q))
def code_point(Q,p,L):
    p=L.checked(p);q=L.add(1,-p)
    return Q.certified(((q,q),(p,p)))

@dataclass(frozen=True)
class ScalarTable:
    points:tuple
    at:tuple
    after:tuple  # length points-1, open intervals only
    def __post_init__(self):
        if len(self.points)<2 or self.points[0]!=0 or self.points[-1]!=1 or tuple(sorted(set(self.points)))!=self.points or len(self.at)!=len(self.points)or len(self.after)!=len(self.points)-1:
            raise ValueError("actual piecewise scalar classifier")
    def regions(self,a,b):
        """Exact outer closed source-box feasible code IDs + inf/sup
        hulls. General nonmonotone code table; points are not silently
        treated as right intervals. Reference for source-only fallback."""
        a,b=map(F,(a,b))
        if not 0<=a<=b<=1:raise ValueError("actual scalar source box")
        D={}
        def put(c,l,h):
            u,v=D.get(c,(l,h));D[c]=min(u,l),max(v,h)
        for j,x in enumerate(self.points):
            if a<=x<=b:put(self.at[j],x,x)
            if j<len(self.after)and a<self.points[j+1]and b>x:put(self.after[j],max(a,x),min(b,self.points[j+1]))
        return tuple(sorted(D.items()))

def transport_table(Q,pcuts,R,y,L,end):
    """Pull all finite actual scalar classifier cuts through the actual
    continuous monotone binary neutral channel and arbitrary positive
    composed odds. At each true breakpoint classify EXACT value;
    each open interval a rational interior witness. No sampled fit."""
    P={F(0),F(1),inverse_odds(R,F(1,2),L)}
    half=F(1,2)
    for c in pcuts:
        _remain(end)
        if y and 0<c<=half:h=L.div(half,L.add(1,-c))
        elif not y and half<=c<1:h=L.add(1,-L.div(half,c))
        else:continue
        P.add(inverse_odds(R,h,L))
    P=tuple(sorted(P));A=[];B=[]
    def value(q):return code_point(Q,confidence(odds(R,q,L),y,L),L)
    for j,p in enumerate(P):
        _remain(end);A.append(value(p))
        if j+1<len(P):B.append(value(L.div(L.add(p,P[j+1]),2)))
        L.work(1,len(P)+len(A)+len(B),"actual exact rational confidence threshold transport")
    # Remove only semantically invisible cut points. Arbitrary tree
    # labels can be nonmonotone, including special point-only cells.
    X=[P[0]];U0=[A[0]];V=[]
    for j in range(1,len(P)-1):
        if A[j]==B[j-1]==B[j]:continue
        V.append(B[j-1]);X.append(P[j]);U0.append(A[j])
    V.append(B[-1]);X.append(P[-1]);U0.append(A[-1])
    return ScalarTable(tuple(X),tuple(U0),tuple(V))

@dataclass(frozen=True)
class Tables:
    off:object;cuts:object;count:int;named:int;pulled:bool;actual_tables:int

def compile_tables(Q,products,L,cap,end,pulled):
    pcuts=scalar_cuts(Q,L,end,cap//8);R=products if pulled else(F(1),)
    # Actual safe upper per table: endpoints, plateau breakpoint,
    # and at most one inverse per semantic classifier cut.
    nmax=len(pcuts)+3;upper=8*(2*len(R)+1)+40*2*len(R)*nmax
    if upper>cap:raise Refused("actual precompiled confidence threshold table cap")
    O=array("Q",[0]);C0=bytearray();n=0
    for r in R:
        for y in(0,1):
            T=transport_table(Q,pcuts,r,y,L,end)
            for j,p in enumerate(T.points):
                _remain(end)
                C0.extend(bytes(Cut(r32(p,L),T.at[j],T.after[j]if j<len(T.after)else NO)));n+=1
            O.append(n)
    named=len(C0)+8*len(O)
    if named>cap or named>upper or len(C0)!=40*n:raise AssertionError("actual finite threshold table extent")
    return Tables(O,C0,n,named,pulled,2*len(R))

@dataclass(frozen=True)
class Layout:
    old_map:object;old_rate:tuple;old_warm:int;recipe:object;rules:object;rop_rate:tuple;warm:int
    prod_map:object;prod_sparse:object;npair:int;products:tuple
    head_map:object;heads:object;dense:object;sparse:object;nsparse:int
    correction:tuple;ncode:int;named:int

def compile_layout(M,old,B,maxdoc,L,cap,end,physical=None):
    K=len(B.parent);R=M.R;Q=M.Q;ncode=n_codes(Q)
    if not 0<ncode<NO or K>=NO or len(R.recipes)+1>=NO or len(M.heads)+1>=NO:raise Refused("actual finite public confidence map extent")
    oldrows=tuple(tuple(map(L.checked,r))for r in old.compiled_pairs())
    if len(oldrows)!=K or len(R.ids)!=K or len(M.ids)!=K or any(len(r)!=2 or min(r)<=0 for r in oldrows):raise ValueError("actual complete decoded old maps")
    A=bank(r for row in oldrows for r in row);B0=rate_bank(R);C0=bank(r for h in M.heads for a,r in h.rows)
    if max(len(A),len(B0),len(C0))>=NO:raise Refused("actual native rate IDs")
    ia={r:i for i,r in enumerate(A)};ib={r:i for i,r in enumerate(B0)};ic={r:i for i,r in enumerate(C0)}
    fixed=16*K+40*(len(R.recipes)+1)+56*(len(M.heads)+1)
    if fixed>cap:raise Refused("actual decoded immutable confidence map cap")
    if physical is not None:physical.admit(fixed)
    O=array("I",(ia[r]for row in oldrows for r in row));Recipe=array("I",R.ids);Hmap=array("I",M.ids)
    Rules=(Rule*(len(R.recipes)+1))();Rules[0]=Rule(1,maxdoc+1,(I*6)())
    for j,a in enumerate(R.recipes,1):
        _remain(end);lo=min(a.lo,maxdoc+1);hi=maxdoc+1 if a.hi is None else min(a.hi,maxdoc+1)
        Rules[j]=Rule(lo,hi,(I*6)(*[ib[r]for r in a.rates]))
    # Complete structural overapprox of possible actual rate pairs,
    # including independent warmup cases, no raw source or hidden test.
    D0={(0,0)};seen=set()
    for j in range(K):
        _remain(end);key=(O[2*j],O[2*j+1],Recipe[j])
        if key in seen:continue
        seen.add(key)
        for p in(0,1):
            for a in(0,O[2*j+p]):
                for b in(0,*Rules[Recipe[j]].rate[3*p:3*p+3]):D0.add((a,b))
        if fixed+16*len(D0)+12*len(seen)>cap:raise Refused("actual possible nested rate relation cap")
        L.work(1,len(D0)+len(seen),"actual structural nested rate-pair support")
    P={(a,b):L.mul(A[a],B0[b])for a,b in D0}
    products=bank(P.values());ip={r:i for i,r in enumerate(products)}
    if len(products)>=NO:raise Refused("actual combined old rate ID extent")
    if 4*len(A)*len(B0)<=16*len(P):
        size=4*len(A)*len(B0)
        if fixed+size>cap:raise Refused("actual dense combined rate relation cap")
        PM=array("I",[NO])*(len(A)*len(B0));PS=bytearray()
        for (a,b),r in P.items():PM[a*len(B0)+b]=ip[r]
    else:
        size=16*len(P)
        if fixed+size>cap:raise Refused("actual sparse combined rate relation cap")
        PM=array("I");PS=bytearray()
        for (a,b),r in sorted(P.items()):PS.extend(bytes(Pair(a<<32|b,ip[r],0)))
    H=(Head*(len(M.heads)+1))();H[0]=Head(0,0,0,0,(I*6)());dense=array("I");sparse=bytearray();ns=0
    Hwidth=6*(ncode+1)
    for j,h in enumerate(M.heads,1):
        _remain(end);D={(p,g,c):ic[r]for(p,g,c),r in h.rows};F0=[0]*6;dep=0
        for p in(0,1):
            for g in(0,1,2):
                k=3*p+g
                if g==2:F0[k]=D.get((p,g,0),0);continue
                Q0=[r for(a,b,c),r in D.items()if a==p and b==g]
                if not Q0:F0[k]=0
                elif len(Q0)==ncode and len(set(Q0))==1:F0[k]=Q0[0]
                else:dep|=1<<k
        if 4*Hwidth<=16*len(D):
            if fixed+size+4*(len(dense)+Hwidth)+len(sparse)>cap:raise Refused("actual dense confidence head cap")
            z=len(dense);dense.extend(array("I",[0])*Hwidth)
            for (p,g,c),r in D.items():dense[z+(3*p+g)*(ncode+1)+c]=r
            H[j]=Head(z,len(dense),1,dep,(I*6)(*F0))
        else:
            if fixed+size+4*len(dense)+len(sparse)+16*len(D)>cap:raise Refused("actual sparse confidence head cap")
            z=ns
            for(p,g,c),r in sorted(D.items()):sparse.extend(bytes(HCell((3*p+g)*(ncode+1)+c,r,0)));ns+=1
            H[j]=Head(z,ns,0,dep,(I*6)(*F0))
        L.work(1+len(D),len(dense)+ns,"actual decoded finite confidence row layout")
    named=4*(len(O)+len(Recipe)+len(Hmap)+len(PM)+len(dense))+C.sizeof(Rules)+C.sizeof(H)+len(PS)+len(sparse)
    if named>cap or named!=fixed+size+4*len(dense)+len(sparse):raise AssertionError("actual complete confidence plan accounting")
    return Layout(O,A,min(old.warmup,maxdoc+1),Recipe,Rules,B0,min(R.warmup,maxdoc+1),PM,PS,len(P),products,Hmap,H,dense,sparse,ns,C0,ncode,named)

def score_rcp(lib,cp,packet,tape,provider,L,*,memory,other_named_bytes,seconds,bits=35,physical_limit=None,physical=None,
              route="auto",fallback_source=None):
    """Actual independently decoded RCP1, full source robust directed
    score vs frozen embedded ROP. Exact pulled cuts preferred; if
    structural table/limb cap refuses, same native evaluator with
    corrected-mass outward boxes and only two unpulled tables.
    Optional explicit direct owner State fallback, same frozen source
    and remaining original deadline; ambiguity there may refuse.
    """
    start=perf_counter();end=start+seconds
    if type(cp)is not bytes or not cp.startswith(b"RCP1")or route not in("auto","pulled","unpulled")or any(type(x)is not int or x<0 for x in(memory,other_named_bytes))or memory<=other_named_bytes or not isfinite(seconds)or seconds<=0 or type(bits)is not int or not 2<=bits<=55:
        raise ValueError("actual RCP full source resource contract")
    hard=_hard_cap(physical_limit,physical);_,as0=_head(hard,physical)
    native=None;failure=None;out=None;prep={};fallback=None;M=None
    try:
        raw,O,B=provenance(packet,tape);M=Model.read(cp);old=PairLeafModel.read(M.R.old)
        if M.wire()!=cp or M.R.wire()!=M.old or old.wire()!=M.R.old or old.old!=packet.cp or old.mask!=packet.mask or M.mask!=packet.mask or M.R.base.cp!=B.cp or old.base.cp!=B.cp:
            raise ValueError("actual same nested RCP/ROP/BOP/DGR CP and group source")
        provider.require_complete();provider.bind(M.old,raw,O);T0=provider.receipt["native"];N=len(raw);pw=T0["output_width"]
        if not T0["complete"]or pw not in(1,2,4,8)or (T0["requested"],T0["visited"],T0["output_written"],T0["docs"])!=(N,N,N,len(O)-1):
            raise ValueError("actual complete bound old parent schedule")
        maxdoc=max((b-a for a,b in zip(O,O[1:])),default=0)
        if sys.byteorder!="little"or maxdoc>=NIL or any(array(t).itemsize!=w for w,t in TYPES.items()):raise Refused("actual native confidence packet ABI")
        owned=sum(len(x)for x in{id(x):x for x in(cp,M.old,M.R.old,packet.cp)}.values())
        fixed=(37+pw)*N+8*len(O)+32+owned+other_named_bytes+C.sizeof(Input)+C.sizeof(Stats)+C.sizeof(Score)
        if fixed>=memory:raise Refused("actual same source/parent/mass named payload")
        X=compile_layout(M,old,B,maxdoc,L,memory-fixed,end,physical)
        ratebytes=72*(len(X.products)+len(X.correction));cap0=memory-fixed-X.named-ratebytes
        if cap0<=0:raise Refused("actual bound confidence rate packet cap")
        t=perf_counter()
        try:T=compile_tables(M.Q,X.products,L,cap0,end,route!="unpulled")
        except (Refused,MemoryError)as e:
            if route!="auto":raise
            prep["pulled_refusal"]=str(e)or type(e).__name__;_remain(end)
            T=compile_tables(M.Q,X.products,L,cap0,end,False)
        prep.update(table_seconds=perf_counter()-t,table_bytes=T.named,table_count=T.actual_tables,
            threshold_records=T.count,product_rates=len(X.products),structural_rate_pairs=X.npair,
            product_map="dense"if len(X.prod_map)else"sparse",layout_bytes=X.named,rate_packet_bytes=ratebytes,
            threshold_route="exact pulled original R32"if T.pulled else"unpulled outward corrected mass box")
        _head(hard,physical,ratebytes);P=rate_shape((X.products,),len(X.products),L,end);R=rate_shape((X.correction,),len(X.correction),L,end)
        with ExitStack()as stack:
            q=memoryview(packet.masses).cast("B");stack.callback(q.release);leaf=memoryview(tape.leaf).cast("B");stack.callback(leaf.release)
            remote=memoryview(provider.remote).cast("B");stack.callback(remote.release)
            if len(q)!=32*N or len(leaf)!=4*N or len(remote)!=pw*N or not q.readonly or not leaf.readonly:raise ValueError("actual immutable original source packets")
            # Parent in-memory Result is trusted borrowed immutable by
            # contract; persisted verified mmap may be physically readonly.
            off=(U*len(O))(*O);mask=(U*4)(*((M.mask>>(64*j))&NIL for j in range(4)))
            def ptr(v):return None if not len(v)else stack.enter_context(borrowed(v,len(v)*(v.itemsize if isinstance(v,array)else 1)))
            x=Input(None if not N else stack.enter_context(borrowed(raw,N)),N,ptr(q),ptr(leaf),C.cast(off,Z),len(O)-1,len(B.parent),C.cast(mask,Z),
                ptr(remote),pw,ptr(X.old_map),X.old_warm,ptr(X.recipe),C.cast(X.rules,Z),len(X.rules),X.warm,
                ptr(X.prod_map),ptr(X.prod_sparse),len(X.old_rate),len(X.rop_rate),X.npair,C.cast(P,Z),len(X.products),ptr(T.off),ptr(T.cuts),T.count,
                ptr(X.head_map),C.cast(X.heads,Z),len(X.heads),ptr(X.dense),len(X.dense),ptr(X.sparse),X.nsparse,C.cast(R,Z),len(X.correction),X.ncode,int(T.pulled))
            head,_=_head(hard,physical);cap=min(cap0-T.named,head)
            if cap<=0:raise Refused("actual confidence robust runtime headroom")
            Y=Score();S=Stats();a=bind(lib);rc=a.confidence_threshold_score(C.byref(x),C.byref(Y),cap,bits,_remain(end),C.byref(S));native=S.dict()
            if rc or not S.complete:
                if S.reason==1:raise ValueError(("actual confidence decoded source/native ABI",native))
                raise Refused(("actual confidence partial native score",native))
            if (S.requested,S.visited,S.docs,S.recipe_calls)!=(N,N,len(O)-1,T0["recipe_calls"])or S.certified_writes+S.ambiguous_writes!=S.used_writes or S.class_queries!=S.used_writes or S.named_peak>cap:
                raise ArithmeticError("actual complete confidence/parent receipt")
            _remain(end);lo,hi=Y.box()
        fee=8*(len(cp)-len(M.old))*(1<<bits);out=dict(raw_lo=lo,raw_hi=hi,fee=fee,paid_lo=lo-fee,paid_hi=hi-fee,
            cp_bytes=len(cp),cp_sha256=sha256(cp).hexdigest(),old_cp_sha256=sha256(M.old).hexdigest(),old_cp_bytes=len(M.old),native_cap=cap,
            caller_fixed_named=fixed,scope="rigorous product-box source score with shared deterministic confidence ambiguity")
    except (Refused,Unresolved,MemoryError,OSError)as e:
        failure=str(e)or type(e).__name__
        if fallback_source is not None and M is not None and perf_counter()<end:
            try:
                from confidence_odds import source_rows,score
                if (fallback_source.old_cp!=M.old or fallback_source.tape.raw is not raw or tuple(fallback_source.O)!=O or fallback_source.N!=len(raw) or fallback_source.mask!=M.mask or fallback_source.tape.base!=B.cp):
                    raise ValueError("actual same immutable old/source/partition direct fallback")
                # Owner checked direct fallback, same actual old law and
                # deadline. Never choose midpoint under ambiguous cell.
                def guarded():
                    for r in source_rows(M.R,M.Q,fallback_source,L.W,L.cells):_remain(end);yield r
                q=score(M,guarded(),L.W,bits);_remain(end);lo,hi=q["raw"];fee=q["fee"]
                out=dict(raw_lo=lo,raw_hi=hi,fee=fee,paid_lo=lo-fee,paid_hi=hi-fee,cp_bytes=len(cp),
                    cp_sha256=sha256(cp).hexdigest(),old_cp_sha256=sha256(M.old).hexdigest(),old_cp_bytes=len(M.old),
                    scope="actual exact checked direct confidence fallback on certified cells")
                fallback=failure;failure=None
            except (Refused,Unresolved,MemoryError,OSError)as e2:fallback=str(e2)or type(e2).__name__
    wall=perf_counter()-start
    if wall>seconds:failure=failure or "actual full confidence deadline";out=None
    _,as1=_head(hard,physical)
    return dict(complete=failure is None and out is not None,result=out if failure is None else None,failure=failure,native=native,
        preparation=prep,direct_fallback=fallback,bits=bits,seconds=wall,old_observer_replays=0,provider_replays=0 if fallback is None else 1,
        physical_as_limit=hard,actual_as_start=as0,actual_as_end=as1,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


@dataclass
class CodePacket:
    """Private complete certified-code selection. Missing lookup and
    ambiguous code are explicit None; never substitute a midpoint."""
    receipt:dict
    positions:object=None
    codes:object=None
    cp:bytes=b""
    old:bytes=b""
    raw:bytes=b""
    O:tuple=()
    channel:int=0
    def require_complete(self):
        if not self.receipt.get("complete"):raise Refused(("actual incomplete confidence codes",self.receipt.get("failure")))
        return self
    def bind(self,cp,raw,O,channel=0):
        self.require_complete()
        if cp!=self.cp or raw is not self.raw or tuple(O)!=self.O or channel!=self.channel:raise ValueError("actual bound confidence code packet")
    def lookup(self,t):
        from bisect import bisect_left
        self.require_complete()
        if type(t)is not int or not 0<=t<len(self.raw):raise IndexError(t)
        if self.positions is None:j=t
        else:
            j=bisect_left(self.positions,t)
            if j==len(self.positions)or int(self.positions[j])!=t:return None
        k=int(self.codes[j]);return None if k==self.receipt["ambiguous"]else k

def classify_codes(lib,cp,packet,tape,provider,L,*,channel=0,positions=None,memory,other_named_bytes,seconds,
                   physical_limit=None,physical=None,route="auto"):
    """Actual RCP1 or QPC1 finite same-mask binary channel. Selected
    source cuts may be arbitrary sorted unique global positions.
    Same threshold compiler; certified IDs only; ambiguity directs
    caller to actual complete old probability/quantizer fallback.
    Other carrier geometries retain the generic QPC executor.
    """
    start=perf_counter();end=start+seconds
    if type(cp)is not bytes or route not in("auto","pulled","unpulled")or any(type(x)is not int or x<0 for x in(memory,other_named_bytes,channel))or memory<=other_named_bytes or not isfinite(seconds)or seconds<=0:
        raise ValueError("actual finite code classification contract")
    hard=_hard_cap(physical_limit,physical);_,as0=_head(hard,physical);failure=None;native=None;prep={};out=None;P0=None;raw=b"";O=();oldcp=b""
    try:
        raw,O,B=provenance(packet,tape);N=len(raw)
        if cp.startswith(b"RCP1"):
            V=Model.read(cp)
            if channel:raise ValueError("actual scalar RCP channel index")
            Q=V.Q;R0=V.R;oldcp=V.old
        else:
            from confidence_controller import Model as QPC
            from remote_odds_model import RemoteOdds
            A=QPC.read(cp)
            if channel>=len(A.quantizers):raise ValueError("actual QPC channel index")
            Q=A.quantizers[channel];C0=A.B.channels[channel];oldcp=A.old
            if not Q.tag or not C0.binary_set or C0.groups[0]!=packet.mask:raise Refused("actual other confidence carrier/identity uses exact general route")
            R0=RemoteOdds.read(oldcp)
        # Neutral head compiler preserves actual confidence cell IDs
        # (including scalar quantizer converted to identical cuts-only
        # classifier); no scoring or unrelated artificial CP accepted.
        M=Model(R0,Q,tuple(None for _ in R0.R))
        old=PairLeafModel.read(R0.old)
        if M.old!=oldcp or old.old!=packet.cp or old.mask!=packet.mask or M.mask!=packet.mask or R0.base.cp!=B.cp or old.base.cp!=B.cp:
            raise ValueError("actual same finite confidence/old/source geometry")
        provider.require_complete();provider.bind(oldcp,raw,O);A=provider.receipt["native"];pw=A["output_width"]
        if not A["complete"]or pw not in(1,2,4,8)or(A["requested"],A["visited"],A["output_written"],A["docs"])!=(N,N,N,len(O)-1):
            raise ValueError("actual complete bound source parent schedule")
        from confidence_provider_native import width
        w=width(n_codes(M.Q)-1,1);H=N if positions is None else len(positions)
        if w not in(1,2,4)or H>N:raise Refused("actual selected confidence code extent")
        owned=sum(len(x)for x in{id(x):x for x in(cp,oldcp,R0.old,packet.cp)}.values())
        fixed=(37+pw)*N+8*len(O)+32+owned+other_named_bytes+C.sizeof(Input)+C.sizeof(Stats)+w*H+(0 if positions is None else 8*H)
        if fixed>=memory:raise Refused("actual selected confidence source packet cap")
        X=compile_layout(M,old,B,max((b-a for a,b in zip(O,O[1:])),default=0),L,memory-fixed,end,physical)
        rbytes=72*(len(X.products)+len(X.correction));cap0=memory-fixed-X.named-rbytes
        if cap0<=0:raise Refused("actual selected confidence rate packet cap")
        t=perf_counter()
        try:T=compile_tables(M.Q,X.products,L,cap0,end,route!="unpulled")
        except(Refused,MemoryError)as e:
            if route!="auto":raise
            prep["pulled_refusal"]=str(e)or type(e).__name__;_remain(end);T=compile_tables(M.Q,X.products,L,cap0,end,False)
        prep.update(table_seconds=perf_counter()-t,table_bytes=T.named,threshold_records=T.count,
            product_rates=len(X.products),layout_bytes=X.named,rate_packet_bytes=rbytes,threshold_route="pulled"if T.pulled else"unpulled")
        _head(hard,physical,rbytes+w*H+(0 if positions is None else 8*H))
        P=rate_shape((X.products,),len(X.products),L,end);R=rate_shape((X.correction,),len(X.correction),L,end)
        if positions is not None:
            P0=array("Q")
            for t in positions:
                _remain(end)
                if type(t)is not int or not 0<=t<N or P0 and t<=P0[-1]:raise ValueError("actual sorted unique selected confidence positions")
                P0.append(t)
            if len(P0)!=H:raise ValueError("actual selected source extent")
        out=array(TYPES[w],[0])*H
        with ExitStack()as stack:
            q=memoryview(packet.masses).cast("B");stack.callback(q.release);leaf=memoryview(tape.leaf).cast("B");stack.callback(leaf.release)
            remote=memoryview(provider.remote).cast("B");stack.callback(remote.release)
            if len(q)!=32*N or len(leaf)!=4*N or len(remote)!=pw*N or not q.readonly or not leaf.readonly:raise ValueError("actual immutable selected source packets")
            off=(U*len(O))(*O);mask=(U*4)(*((M.mask>>(64*j))&NIL for j in range(4)))
            def ptr(v):return None if not len(v)else stack.enter_context(borrowed(v,len(v)*(v.itemsize if isinstance(v,array)else 1)))
            x=Input(None if not N else stack.enter_context(borrowed(raw,N)),N,ptr(q),ptr(leaf),C.cast(off,Z),len(O)-1,len(B.parent),C.cast(mask,Z),
                ptr(remote),pw,ptr(X.old_map),X.old_warm,ptr(X.recipe),C.cast(X.rules,Z),len(X.rules),X.warm,
                ptr(X.prod_map),ptr(X.prod_sparse),len(X.old_rate),len(X.rop_rate),X.npair,C.cast(P,Z),len(X.products),ptr(T.off),ptr(T.cuts),T.count,
                ptr(X.head_map),C.cast(X.heads,Z),len(X.heads),ptr(X.dense),len(X.dense),ptr(X.sparse),X.nsparse,C.cast(R,Z),len(X.correction),X.ncode,int(T.pulled))
            head,_=_head(hard,physical);cap=min(cap0-T.named,head)
            if cap<=0:raise Refused("actual selected native code working cap")
            S=Stats();a=bind(lib);rc=a.confidence_threshold_classify(C.byref(x),None if P0 is None else ptr(P0),H,int(P0 is None),ptr(out),w,cap,_remain(end),C.byref(S));native=S.dict()
            if rc or not S.complete:
                if S.reason==1:raise ValueError(("actual selected confidence source ABI",native))
                raise Refused(("actual selected confidence partial",native))
            if (S.requested,S.visited,S.class_queries,S.q_reads)!=(H,H,H,H)or S.certified_writes+S.ambiguous_writes!=H or S.named_peak>cap:
                raise ArithmeticError("actual complete selected code receipt")
            _remain(end)
    except(Refused,Unresolved,MemoryError,OSError)as e:failure=str(e)or type(e).__name__;out=None;P0=None
    wall=perf_counter()-start
    if wall>seconds:failure=failure or"actual selected confidence deadline";out=None;P0=None
    _,as1=_head(hard,physical);ok=failure is None and out is not None
    receipt=dict(complete=ok,failure=failure,native=native,preparation=prep,seconds=wall,cp_bytes=len(cp),cp_sha256=sha256(cp).hexdigest(),
      old_cp_sha256=sha256(oldcp).hexdigest()if ok else None,quantizer_sha256=sha256(Q.wire()).hexdigest()if ok else None,
      ambiguous=(1<<(8*w))-1 if ok else None,channel=channel,code_bytes=w*H if ok else None,position_bytes=0 if P0 is None else 8*H,
      old_observer_replays=0,provider_replays=0,physical_as_limit=hard,actual_as_start=as0,actual_as_end=as1,
      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return CodePacket(receipt,P0,out,cp if ok else b"",oldcp if ok else b"",raw if ok else b"",O if ok else(),channel)

