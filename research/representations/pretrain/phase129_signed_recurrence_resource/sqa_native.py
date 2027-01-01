"""Native SQA1 fixed CP score and optional shared ratio profiles.

No raw loader, optimizer or new CP. Canonical SQA1 Model decoder remains
the format authority; all source/old law provenance explicitly bound.
Native exact integer grid/update and directed proper rational readout.
No timing/quality claim before actual matched run.
"""
from contextlib import contextmanager
from fractions import Fraction as F
from collections import Counter
from time import perf_counter
import ctypes as C
import math,resource,sys
from semantic_shared_renewal_io import U,Z,R,Unresolved
from dgr_target_ledger import _hard_cap,_head,_frames,_remain
from signed_sequence_model import Model,base_control
from causal_native_package import u

class Tick(C.Structure):
    _fields_=[(k,U) for k in ("lo","mid","hi","negative")]
    def value(self):
        z=int(self.lo)+(int(self.mid)<<64)+(int(self.hi)<<128)
        if self.negative not in (0,1):raise ArithmeticError("native signed tick")
        return -z if self.negative else z
class SStats(C.Structure):
    _fields_=[(k,U)for k in ("narrow_updates","wide_updates","changes","identities","head_updates","narrow_energy","wide_energy")]
class Receipt(C.Structure):
    _fields_=[(k,U)for k in ("requested","events","docs","complete","reason","models","structures","heads","query_width",
        "named_prepare","named_runtime","named_observed","log_calls","log_hits")]+[("work",SStats)]+[(k,C.c_double)for k in (
        "prepare_seconds","feed_seconds","old_correction_seconds","state_seconds","readout_seconds","score_seconds","total_seconds")]
    def dict(self):
        return {k:(dict((j,int(getattr(self.work,j)))for j,_ in self.work._fields_)if k=="work" else getattr(self,k))for k,_ in self._fields_}
class Result(C.Structure):
    _fields_=[("raw_lo",Tick),("raw_hi",Tick)]+[(k,U)for k in("cpbytes","active","hits")]
class PInfo(C.Structure):
    _fields_=[(k,U)for k in("records","active","precision","coarse","capacity","coarsenings")]
    def dict(self):return {k:int(getattr(self,k))for k,_ in self._fields_}
class PSlot(C.Structure):
    _fields_=[("box",R),("count",U)]
assert [C.sizeof(t)for t in(Tick,SStats,Receipt,Result,PInfo,PSlot)]==[32,56,224,88,48,40]

class Buffer(C.Structure):
    # CPython stable Py_buffer layout; a borrowed read-only contiguous
    # buffer needs no bytes copy or writable ctypes ownership trick.
    _fields_=[("buf",Z),("obj",Z),("len",C.c_ssize_t),("itemsize",C.c_ssize_t),("readonly",C.c_int),
        ("ndim",C.c_int),("format",C.c_char_p),("shape",Z),("strides",Z),("suboffsets",Z),("internal",Z)]
_get=C.pythonapi.PyObject_GetBuffer;_get.argtypes=[C.py_object,C.POINTER(Buffer),C.c_int];_get.restype=C.c_int
_release=C.pythonapi.PyBuffer_Release;_release.argtypes=[C.POINTER(Buffer)];_release.restype=None
@contextmanager
def borrowed(x,extent=None):
    b=Buffer()
    if _get(x,C.byref(b),0):raise BufferError("actual contiguous read-only buffer")
    try:
        if b.len<0 or extent is not None and b.len!=extent:raise ValueError("actual byte extent")
        yield b.buf
    finally:_release(C.byref(b))

def _lib(lib):
    L=C.CDLL(lib)if isinstance(lib,(str,bytes))else lib
    L.sqa_open.argtypes=[C.POINTER(Z),C.POINTER(U),U,Z,U,Z,U,C.POINTER(U),U,U,U,C.c_uint,U,U,C.c_uint,C.c_double,C.POINTER(Receipt)]
    L.sqa_open.restype=Z
    L.sqa_close.argtypes=[Z];L.sqa_close.restype=None
    L.sqa_feed.argtypes=[Z,U,Z,Z,Z,U,U,C.POINTER(Receipt)];L.sqa_feed.restype=C.c_int
    L.sqa_results.argtypes=[Z,C.POINTER(Result),U,C.POINTER(Receipt)];L.sqa_results.restype=C.c_int
    L.sqa_profile_info.argtypes=[Z,U,C.POINTER(PInfo)];L.sqa_profile_info.restype=C.c_int
    L.sqa_profile_rows.argtypes=[Z,U,C.POINTER(PSlot),U];L.sqa_profile_rows.restype=C.c_int
    return L

def _int(x,label,positive=False):
    if type(x)is not int or x<int(positive) or x>=1<<64:raise ValueError(label)
    return x
def _wire(m):
    cp=m if type(m)is bytes else m.wire()
    if type(cp)is not bytes:raise ValueError("actual SQA1 CP")
    X=Model.read(cp)
    if X.wire()!=cp:raise ValueError("actual canonical SQA1 CP")
    return cp,X.old
def _fraction(z):
    m,e=map(int,z)
    if not m:return F(0)
    # Fraction export is an optional consumer allocation. Extremely
    # large exponents may exceed actual Python AS; no hidden narrowing.
    return F(m<<e)if e>=0 else F(m,1<<-e)

class Prepared:
    """One native candidate batch over exact immutable source bytes/framing.

    memory is the combined named cap (raw, CP packets, packed offsets,
    native preparation/runtime). Native reserve includes finite widths
    and explicit scratch geometry; actual process AS is separate.
    No full target ledger retained by this object. Feed spans are borrowed
    synchronously and must be from one actual old observer on same source.
    A partially failed batch is terminal; only complete results usable.
    """
    def __init__(self,lib,models,raw,O,*,memory,seconds,bits=35,physical_limit=None,
                 log_entries=0,profile_bytes=0,profile_precision=0,physical=None):
        self.start=perf_counter();self.end=self.start+seconds;self.ptr=None
        self.raw=raw;self.O=_frames(raw,O);self.N=len(raw);self.bits=bits
        self.memory=_int(memory,"actual named cap",True)
        if not math.isfinite(seconds)or seconds<=0 or type(bits)is not int or not 2<=bits<=55 or sys.byteorder!="little":raise ValueError("actual SQA deadline/precision/ABI")
        _int(log_entries,"actual optional log cache");_int(profile_bytes,"actual optional profile payload")
        if type(profile_precision)is not int or profile_bytes and not 1<=profile_precision<=64 or not profile_bytes and profile_precision!=0:raise ValueError("actual profile precision")
        self.profile_bytes=profile_bytes;self.physical=physical
        self.as_limit=_hard_cap(physical_limit,physical);_,self.as_start=_head(self.as_limit,physical)
        self.cps=[];old=None
        for m in models:
            _remain(self.end);cp,b=_wire(m)
            if old is None:old=b
            elif b!=old:raise ValueError("actual common frozen old CP")
            self.cps.append(cp)
        if not self.cps:raise ValueError("actual finite nonempty model menu")
        self.cps=tuple(self.cps);self.old=old;self.base,self.w=base_control(old)
        self.order=tuple(sorted(self.w));self.q=len(self.order)
        corr=u(self.q)+b''.join(bytes((c,))+u(self.w[c].numerator)+u(self.w[c].denominator)for c in self.order)
        self.L=_lib(lib);self.R=Receipt();self.pos=0;self.failed=False
        # Distinct Python CP/base/old bytes are concurrently held. Even
        # same content but separate objects must not get free storage.
        payload={id(x):x for x in (*self.cps,self.old,self.base,corr)}
        self.external_model_bytes=sum(map(len,payload.values()))
        n=len(self.cps);_int(n,"actual model count",True)
        # Packed pointers/offsets and receipt built only for native open.
        ext=self.N+self.external_model_bytes+8*len(self.O)+16*n+C.sizeof(Receipt)
        head,_=_head(self.as_limit,physical)
        native_limit=min(memory-ext,head)
        if native_limit<=0:raise Unresolved("SQA actual preparation memory")
        # Py_buffer pins CP packets and raw for each appropriate lifetime.
        from contextlib import ExitStack
        with ExitStack()as S:
            p=(Z*n)(*(S.enter_context(borrowed(x,len(x)))for x in self.cps))
            lengths=(U*n)(*(len(x)for x in self.cps));off=(U*len(self.O))(*self.O)
            op=S.enter_context(borrowed(self.old,len(self.old)));q=S.enter_context(borrowed(corr,len(corr)))
            self.ptr=self.L.sqa_open(p,lengths,n,op,len(self.old),q,len(corr),off,len(self.O)-1,self.N,native_limit,bits,
                                    log_entries,profile_bytes,profile_precision,_remain(self.end),C.byref(self.R))
        if not self.ptr:raise Unresolved(("SQA native preparation refused",self.R.dict()))
        try:
            self.reserved=int(self.R.named_runtime)
            if self.reserved>native_limit or self.R.models!=n or self.R.requested!=self.N or self.R.query_width!=self.q:raise ArithmeticError("actual SQA prepared extent")
            _,self.as_after_prepare=_head(self.as_limit,physical)
            _remain(self.end)
        except BaseException:self.close();raise
    @property
    def receipt(self):
        return dict(self.R.dict(),as_limit=self.as_limit,as_start=self.as_start,
            as_after_prepare=getattr(self,"as_after_prepare",None),wrapper_seconds=perf_counter()-self.start,
            model_external_bytes=self.external_model_bytes,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    def remaining_for_old(self):
        # Old exporter charges raw/framing/schedule/chunks itself.
        # CP and complete native runtime reserve are concurrently live.
        z=self.memory-self.external_model_bytes-self.reserved
        if z<=0:raise Unresolved("actual concurrent SQA/old packet memory")
        return z
    def feed(self,start,count,targets,queries):
        """Borrowed original pre-byte targets and singleton selected rows
        in self.order. Caller must bind CP/raw/framing and true schedule.
        No copying raw chunks, no duplicate observer.
        """
        if not self.ptr or self.failed or type(start)is not int or start!=self.pos or type(count)is not int or not 0<=count<=self.N-start:raise ValueError("actual SQA contiguous stream")
        try:
            _remain(self.end);_head(self.as_limit,self.physical)
            with borrowed(self.raw,self.N)as a,borrowed(targets,32*count)as p,borrowed(queries,32*count*self.q)as q:
                x=0 if not count else int(a)+start
                k=self.L.sqa_feed(self.ptr,start,x,p,q,count,self.q,C.byref(self.R))
            if k or self.R.events!=start+count:raise Unresolved(("actual native SQA stream partial",self.receipt))
            self.pos+=count;return True
        except BaseException:
            self.failed=True;raise
    def results(self):
        if not self.ptr or self.failed or self.pos!=self.N:raise Unresolved(("actual complete SQA score required",self.receipt))
        _remain(self.end);n=len(self.cps);_head(self.as_limit,self.physical,n*C.sizeof(Result))
        A=(Result*n)()
        if self.L.sqa_results(self.ptr,A,n,C.byref(self.R))or not self.R.complete or self.R.docs!=len(self.O)-1:raise Unresolved(("actual native SQA result partial",self.receipt))
        D=[]
        for cp,r in zip(self.cps,A):
            if r.cpbytes!=len(cp):raise ArithmeticError("actual score CP fee identity")
            lo,hi=r.raw_lo.value(),r.raw_hi.value()
            if lo>hi:raise ArithmeticError("actual ordered directed gain")
            fee=8*(len(cp)-len(self.old))*(1<<self.bits)
            D.append(dict(raw_lo=lo,raw_hi=hi,paid_lo=lo-fee,paid_hi=hi-fee,cp_bytes=len(cp),active=int(r.active),hits=int(r.hits)))
        return tuple(D)
    def profile(self,lane,*,consume=None,output_bytes=None):
        """One exact head's bounded outward ratio profile. The native
        source has already scored every event. Materialization to Python
        Fraction is optional, charged to actual physical/output budget.
        consume callback receives (lo,hi,count) and may reuse optimizer.
        No native histogram discarded/retained silently.
        """
        if not self.ptr or self.failed or not self.R.complete or not self.profile_bytes or type(lane)is not int or not 0<=lane<len(self.cps):raise Unresolved("actual complete native SQA profile unavailable")
        p=PInfo()
        if self.L.sqa_profile_info(self.ptr,lane,C.byref(p)):raise Unresolved("actual native profile metadata")
        count=int(p.records);n=count*C.sizeof(PSlot)
        if output_bytes is not None and (type(output_bytes)is not int or output_bytes<n):raise Unresolved("actual additional packed profile output cap")
        if self.external_model_bytes+self.N+self.reserved+n>self.memory:raise Unresolved("actual concurrent profile packet cap")
        _head(self.as_limit,self.physical,n);A=(PSlot*count)()
        if self.L.sqa_profile_rows(self.ptr,lane,A,count):raise Unresolved("actual native profile export")
        if consume is not None and not callable(consume):raise ValueError("actual profile consumer")
        D=None if consume is not None else Counter();total=0
        for a in A:
            _remain(self.end);l,h=map(_fraction,a.box.pair());k=int(a.count)
            if not 0<=l<=h or not k:raise ArithmeticError("actual profile bucket")
            if D is None:consume(l,h,k)
            else:D[l,h]+=k
            total+=k
        if total!=p.active:raise ArithmeticError("actual complete profile count")
        meta=p.dict();return (D,meta)if D is not None else meta
    def as_profile(self,lane,*,output_bytes=None):
        from signed_sequence_fit import Profile
        D,q=self.profile(lane,output_bytes=output_bytes)
        P=Profile(int(q["precision"]),max(1,int(q["capacity"])))
        P.D=D;P.active=q["active"];P.coarse=bool(q["coarse"])
        return P,q
    def close(self):
        if self.ptr:
            self.L.sqa_close(self.ptr);self.ptr=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def stream_old(P,selected_lib,*,stream_bytes,cache_bytes=0):
    """Exactly one old DGR observer. Use fixed full-range singleton
    schedule (empty static correction uses one harmless zero-mask dummy,
    then consumes targets only). Existing target interval exporter may
    alternatively supply a complete immutable bound packet to P.feed.
    """
    from dgr_selected_ledger import Schedule,Query,export
    if not isinstance(P,Prepared)or P.pos or P.failed:raise ValueError("actual fresh SQA batch")
    if not P.N:return dict(complete=True,events=0,source_empty=True)
    q=P.q;mask=tuple(1<<c for c in P.order)if q else (0,)
    mem=P.remaining_for_old();S=Schedule(P.raw,P.O,[Query(masks=mask)],[(0,P.N,0)],mem,_remain(P.end),physical=P.physical,physical_limit=P.as_limit)
    if S.plan_masks(0)!=mask:raise ArithmeticError("actual sorted singleton correction plan")
    error=None
    def sink(e0,en,q0,qn,view,targets):
        nonlocal error
        try:
            k=len(mask)
            if e0!=P.pos or q0!=k*e0 or qn!=k*en or len(view)!=32*qn or len(targets)!=32*en:raise ValueError("actual selected source order/extent")
            return P.feed(e0,en,targets,view if q else memoryview(b""))
        except BaseException as e:
            error=e;raise
    Z=export(selected_lib,P.base,P.raw,P.O,S,mem,_remain(P.end),full_targets=False,selected_targets=True,
             physical=P.physical,physical_limit=P.as_limit,cache_bytes=cache_bytes,sink=sink,stream_bytes=stream_bytes)
    try:
        receipt=dict(Z.receipt)
        if not Z.complete or P.pos!=P.N or P.failed:raise Unresolved(("actual shared old/native SQA incomplete",str(error),receipt,P.receipt))
        return receipt
    finally:Z.close()

def score_source(native_lib,selected_lib,models,raw,O,*,memory,seconds,bits,stream_bytes,
                 physical_limit,cache_bytes=0,log_entries=0,physical=None):
    """Fixed complete actual-CP scores. One pass, no automatic duplicate
    old replay after refusal. Caller may choose independent exact existing
    Model.reader / signed_sequence_fit.replay fallback before old pass or
    under a newly justified remaining budget. Never use partial scores."""
    start=perf_counter()
    with Prepared(native_lib,models,raw,O,memory=memory,seconds=seconds,bits=bits,
                  physical_limit=physical_limit,log_entries=log_entries,physical=physical)as P:
        old=stream_old(P,selected_lib,stream_bytes=stream_bytes,cache_bytes=cache_bytes);scores=P.results()
        return dict(complete=True,scores=scores,native=P.receipt,old=old,full_seconds=perf_counter()-start)
