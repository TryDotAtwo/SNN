"""Canonical PIM1 -> proved diagonal invariant derived packet -> native score.
Native exact interval state-set law; no new CP/loader/optimizer and no
source model selection. Reference fallback from pim_packet_score if
diagonal compiler is refused BEFORE source scoring.
"""
from math import gcd,isfinite
from functools import reduce
from time import perf_counter
import ctypes as C,resource,sys
from causal_native_package import u
from portable_predictive_instrument import Model,square,shift,near,Refused
from pim_source_birth import diagonal_coefficients
from dgr_target_ledger import _hard_cap,_head,_frames,_remain
from semantic_shared_renewal_io import U,Z,Unresolved
from sqa_native import Tick,borrowed

class Stats(C.Structure):
    _fields_=[(k,U)for k in ("requested","events","docs","complete","reason","active","unknown","recovered","ambiguous",
        "narrow","wide","common_cell","crossing_cells","peak_states","peak_named_state","named_prepare","named_limit",
        "log_calls","log_hits","passive_skipped","state_admitted","scratch_admitted")]+[("lo",Tick),("hi",Tick),("seconds",C.c_double)]
    def dict(self):return {k:(getattr(self,k).value()if k in("lo","hi") else getattr(self,k))for k,_ in self._fields_}
assert C.sizeof(Stats)==248

def _coeff(M,y,m,L):
    A=M.D.get(y,());n=M.n
    if not A:return None
    b=max(abs(x).bit_length()for B in A for r in B for x in r)
    # Absolute sum of each column covariance is bounded by
    # count * maximum coefficient magnitude squared.
    L.pre(2*b+(len(A)-1).bit_length())
    L.charge(len(A)*n*m*(m+1)//2,k="actual diagonal invariance certificate")
    q=diagonal_coefficients(M,y,m)
    if q is None:raise Refused("actual PIM operation is not diagonal invariant")
    c,T=q
    if c!=M.scale:raise AssertionError("actual compiler coefficient scale")
    if any(x<0 for r in T for x in r):raise AssertionError("actual nonnegative classical coefficient")
    for r in T:
        for x in r:L.ck(x)
    return T

def _ray(J,V,n,m,active,D,L):
    # V=None is the actual default pad/retain/reset shadow. No
    # need to materialize dense identity or a full default map.
    if m==1:return None # native unique state
    if V is None and n>1:return None # distinct coordinate images 0,1
    ray=None;k0=None
    def cols(T):
        for j in range(n):yield tuple(T[i][j]for i in range(m))
    if V is None:ray=(1,)+(0,)*(m-1);k0=0;S=()
    else:S=cols(V)
    from itertools import chain
    for v in chain(S,cols(J)if active and J is not None else ()):
        k=next((i for i,x in enumerate(v)if x),None)
        if k is None:continue
        if ray is None:ray=v;k0=k
        elif any(L.mul(x,ray[k0])!=L.mul(v[k0],y)for x,y in zip(v,ray)):return None
        L.charge(m,k="actual diagonal common ray")
    if ray is None:raise AssertionError("actual trace-preserving shadow has a column")
    t=L.sum(ray);q=tuple(L.mul(D,x)for x in ray)
    v=tuple(near(x,t,L)for x in q)
    if any(x%t for x in q):v=tuple(L.add(x,shift(m))for x in v)
    g=reduce(gcd,v,0)
    return tuple(x//g for x in v)

def compile_diagonal(M,L,*,packet_cap,deadline,physical_check=None):
    """The actual CP's complete maps and initial PSD state decide
    admission. No rank2/specific mask. Refusal is not model rejection.
    Derived bytearray is private immutable-by-contract after return."""
    if not isinstance(M,Model)or type(packet_cap)is not int or packet_cap<=0:raise ValueError("actual compiler resource")
    P=bytearray()
    def put(z):
        _remain(deadline)
        if len(P)+len(z)>packet_cap:raise Refused("actual packed diagonal compiler cap")
        P.extend(z)
    def ui(x):
        if type(x)is not int or x<0:raise ValueError("actual nonnegative coefficient")
        L.ck(x) # before arbitrary-length ULEB allocation
        if len(P)+max(1,(x.bit_length()+6)//7)>packet_cap:raise Refused("actual diagonal packed integer cap")
        put(u(x))
    def sparse(T):
        if T is None:ui(0);return
        ui(sum(x!=0 for r in T for x in r))
        for i,r in enumerate(T):
            for j,x in enumerate(r):
                if x:ui(i);ui(j);ui(x)
    B=M.bank;dims=B.dims;t=M.initial_type;n=dims[t]
    L.scratch(n*n)
    X=square(M.initial,n)
    if any(X[i][j]for i in range(n)for j in range(n)if i!=j):raise Refused("actual initial density is not diagonal")
    put(b'PDI1');ui(len(dims))
    for n,D,g,m in zip(dims,M.grids,M.gates,B.modes):
        for x in(n,D,g.b,g.a,m.scale):ui(x)
    ui(t)
    for i in range(dims[t]):ui(X[i][i])
    X=None
    emitted=entries=0
    for t,n in enumerate(dims):
        if physical_check is not None:physical_check()
        mode=B.modes[t];keys=sorted(set(mode.D)|set(mode.R)|{y for i,y in M.shadow_overrides if i==t})
        ui(len(keys))
        for y in keys:
            _remain(deadline);d=B.dest(t,y);m=dims[d];U0=M.shadow(t,y)
            L.scratch(2*n*m+3*m)
            J=_coeff(mode,y,m,L)
            custom=(t,y)in M.shadow_overrides
            V=_coeff(U0.mode,0,m,L)if custom else None
            if custom and V is None:raise AssertionError("actual proper shadow nonempty")
            put(bytes([y]));ui(d);sparse(J);put(bytes([int(custom)]))
            if custom:ui(U0.mode.scale);sparse(V)
            # Synchronization is optional, same-law. If arithmetic
            # bound alone refuses the certificate, leave it absent;
            # actual wall/physical refusal remains a compiler refusal.
            try:z=_ray(J,V,n,m,bool(M.gates[t].a),M.grids[d],L)
            except Refused:_remain(deadline);z=None
            put(bytes([int(z is not None)]))
            if z is not None:
                for x in z:ui(x)
            entries+=sum(x!=0 for T in(J,V)if T is not None for row in T for x in row);emitted+=1
    if physical_check is not None:physical_check()
    return P,dict(packet_bytes=len(P),typed_actions=emitted,positive_entries=entries,
        compiler_actual_checked_magnitude_bits=L.peak,compiler_named_scratch_peak_bytes=L.scratch_peak)

def score_diagonal(lib,cp,packet,raw,O,L,*,memory,packet_named_bytes,seconds,physical_limit,log_entries=0,physical=None):
    """Complete one-call rounded PIM1 source score over actual
    already-observed target R32 ledger. No old replay. Packet must
    bind exact embedded old CP, raw identity and document framing,
    .targets is immutable full native R32 (not rational object list).
    Explicit partial receipt; no silent reference replay after native
    traversal. Actual decoded reference verification can be chosen
    separately if still required by available resources."""
    start=perf_counter();end=start+seconds
    if type(cp)is not bytes or type(memory)is not int or memory<=0 or type(packet_named_bytes)is not int or packet_named_bytes<0 or type(log_entries)is not int or log_entries<0 or not isfinite(seconds)or seconds<=0 or not 2<=L.log_bits<=55 or sys.byteorder!="little":raise ValueError("actual native PIM resources/ABI")
    O=_frames(raw,O);N=len(raw)
    cap=_hard_cap(physical_limit,physical);_,as0=_head(cap,physical)
    M=Model.read(cp);pO=getattr(packet,"offsets",None)
    if pO is None:pO=getattr(packet,"O",None)
    if packet.cp!=M.old or packet.raw is not raw or packet.N!=N or pO is None or tuple(pO)!=O:raise ValueError("actual native PIM packet provenance")
    packet.require_complete()
    # Own a fresh view even if packet.targets itself is cached.
    V=memoryview(packet.targets)
    try:
        if len(V)!=32*N or not V.readonly or packet_named_bytes<len(V):raise ValueError("actual immutable R32 target extent")
        fixed=N+8*len(O)+packet_named_bytes+sum(map(len,{id(x):x for x in(cp,M.old,packet.cp)}.values()))+C.sizeof(Stats)
        stats=Stats();native=None;prep=None;as1=None;failure=None;prepared=called=False
        try:
            if fixed>=memory:raise Refused("actual existing PIM packet memory")
            P,prep=compile_diagonal(M,L,packet_cap=memory-fixed,deadline=end,physical_check=lambda:_head(cap,physical))
            prepared=True;q=perf_counter();prep["full_prepare_seconds"]=q-start
            # Decoded model is no longer needed by native compiled route;
            # actual physical AS after releasing it separately recorded.
            oldbytes=len(M.old);M=None
            head,_=_head(cap,physical)
            native_limit=min(memory-fixed-len(P),head)
            if native_limit<=0 or L.scratch_bytes>=native_limit:raise Refused("actual native PIM combined caps")
            from contextlib import ExitStack
            L0=C.CDLL(lib)if isinstance(lib,(str,bytes))else lib
            f=L0.pim_diag_score;f.restype=C.c_int
            f.argtypes=[Z,U,Z,U,Z,Z,U,U,U,U,U,C.c_uint,U,C.c_double,Z]
            off=(U*len(O))(*O);_remain(end)
            with ExitStack()as S:
                a=S.enter_context(borrowed(P,len(P)));b=S.enter_context(borrowed(raw,N));r=S.enter_context(borrowed(V,32*N))
                called=True;rc=f(a,len(P),b,N,r,off,len(O)-1,native_limit,L.bits,L.state_bytes,L.scratch_bytes,L.log_bits,log_entries,_remain(end),C.byref(stats))
            native=stats.dict()
            if rc or not stats.complete:raise Unresolved(("native PIM score partial",native))
            if (stats.events,stats.requested,stats.docs,stats.named_limit)!=(N,N,len(O)-1,native_limit)or stats.lo.value()>stats.hi.value():raise ArithmeticError("actual complete PIM native receipt")
            if not 0<stats.state_admitted<=L.state_bytes or stats.scratch_admitted!=L.scratch_bytes or stats.peak_named_state>stats.state_admitted or stats.named_prepare+stats.state_admitted+stats.scratch_admitted+144>native_limit:raise ArithmeticError("actual adaptive native named admission")
            _remain(end);_,as1=_head(cap,physical)
            fee=8*(len(cp)-oldbytes)*(1<<L.log_bits)
            result=dict(raw_lo=stats.lo.value(),raw_hi=stats.hi.value(),fee=fee,paid_lo=stats.lo.value()-fee,paid_hi=stats.hi.value()-fee,cp_bytes=len(cp))
        except (Refused,Unresolved,MemoryError,OSError,AttributeError)as e:
            failure=str(e)or type(e).__name__;result=None
        return dict(complete=failure is None,result=result,failure=failure,native=native,preparation=prep,
            compiler_prepared=prepared,native_called=called,existing_packet_bytes=packet_named_bytes,old_observer_replays=0,
            requested_state_bytes=L.state_bytes,requested_scratch_bytes=L.scratch_bytes,integer_bits=L.bits,log_entries=log_entries,
            physical_as_limit=cap,actual_as_start=as0,actual_as_end=as1,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            full_seconds=perf_counter()-start,scope="actual directed rounded PIM1 diagonal invariant; named compiler/native payload, hard process AS")
    finally:V.release()
