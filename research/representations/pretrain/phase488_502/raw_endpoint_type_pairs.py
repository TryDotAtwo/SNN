"""Owner adapter for exact directed endpoint class-pair chart.

Actual Phase486 packet per frame:
 length=n, hazards tuple n exact nonempty-boundary STOP Fractions,
 components (coefficient=(lo F,hi F), starts tuple n+1 (lo,hi)
 fixed input grid, end_weights Boolean n+1, complete actual hits
 (start,end,lo,hi) base physical target path mass on same grid).
 h0 actual fresh hazard supplied explicitly (Phase486 zero).
 Coefficients may exceed one and applied OUTSIDE each component.

Native returns directed fixed-grid pair Z/H boxes, no private source
acquisition. Python reference exact positive endpoint arithmetic is
same law and may be narrower than native rounding. Explicit owner
certificate binds COMPLETE actual base/hit inputs and class labels.
"""
import ctypes as C
from dataclasses import dataclass
from fractions import Fraction as F
from collections.abc import Mapping
from operator import index
from time import monotonic
from raw_substring_donor import Refused

U=C.c_uint64;I=C.c_int64;V=C.c_uint32;B=C.c_uint8;MAX=(1<<64)-1
class S(C.Structure):_fields_=[("m",U),("e",I)]
class R(C.Structure):_fields_=[("lo",S),("hi",S)]
class Box(C.Structure):_fields_=[("lo",U),("hi",U)]
class Rat(C.Structure):_fields_=[("n",U),("d",U)]
class Hit(C.Structure):_fields_=[("s",U),("e",U),("lo",U),("hi",U)]
class Comp(C.Structure):_fields_=[("start_off",U),("end_off",U),("hit_off",U),("hit_n",U),("coeff",R)]
class Stats(C.Structure):
    _fields_=[(x,U)for x in ("work","rat_ops","box_ops","boundary_visits","active_rows","cell_writes","hit_visits","components","peak_payload","shift_min","shift_max","complete")]
assert tuple(map(C.sizeof,(S,R,Box,Rat,Hit,Comp,Stats)))==(16,32,16,16,32,64,96)

def uint(x):
    if isinstance(x,bool):x=int(x)
    else:x=index(x)
    if not 0<=x<=MAX:raise Refused("actual uint64 carrier extent")
    return x
def exact(x):
    if type(x)not in(int,F):raise ValueError("actual rational owner coefficient/hazard")
    y=F(x)
    if y<0:raise ValueError("actual nonnegative rational")
    return y
def fbox(Q):
    if len(Q)!=2:raise ValueError("actual directed coefficient box")
    a,b=map(exact,Q)
    if a>b:raise ValueError("actual ordered positive interval")
    return a,b
def ibox(Q):
    if len(Q)!=2:raise ValueError("actual directed physical grid row")
    a,b=map(uint,Q)
    if a>b:raise ValueError("actual ordered physical interval")
    return a,b
def norm(q,up):
    q=exact(q)
    if not q:return S(0,0)
    a,b=q.numerator,q.denominator;k=a.bit_length()-b.bit_length()
    if k>=0:
        if a<b<<k:k-=1
    elif a<<(-k)<b:k-=1
    e=k-63
    if e>=0:m,r=divmod(a,b<<e)
    else:m,r=divmod(a<<(-e),b)
    if up and r:m+=1
    if m==1<<64:m>>=1;e+=1
    if not 1<<63<=m<=MAX or not -(1<<63)<=e<(1<<63):raise Refused("actual dyadic exponent/carrier")
    return S(m,e)
def rbox(Q):
    a,b=fbox(Q);return R(norm(a,False),norm(b,True))
def rat(q):
    q=exact(q)
    if q>1:raise ValueError("actual proper hazard")
    return Rat(uint(q.numerator),uint(q.denominator))
def cticks(q,b,up):
    n,d=q.numerator<<b,q.denominator;z,r=divmod(n,d)
    return uint(z+int(up and r!=0))

@dataclass(frozen=True)
class Physical:
    coeff:tuple
    starts:tuple
    ends:tuple
    hits:tuple

class Packet:
    """Complete named physical input. Caller-owned raw metadata is
    borrowed; packed arrays/labels local allocated separately."""
    def __init__(self,p,start_labels,end_labels,*,h0=F(0),in_bits=44,out_bits=44,owner_certified=False):
        if owner_certified is not True or not isinstance(p,Mapping):raise ValueError("actual immutable Phase486 source packet")
        self.n=uint(p["length"]);q=self.n+1
        if q>MAX:raise Refused("actual raw boundary extent")
        self.h0=exact(h0);self.h=tuple(map(exact,p["hazards"]))
        if len(self.h)!=self.n or self.h0>1 or any(h>1 for h in self.h):raise ValueError("actual complete one-byte suffix hazard rows")
        self.h=self.h+(F(1),) # right boundary forced, not used by recurrence
        self.in_bits=uint(in_bits);self.out_bits=uint(out_bits)
        if self.in_bits>63 or self.out_bits>63:raise Refused("actual uint64 fixed output/input grid")
        if len(start_labels)!=q or len(end_labels)!=q:raise ValueError("actual complete raw boundary label extent")
        A=tuple(index(x)for x in start_labels);B0=tuple(index(x)for x in end_labels)
        if any(x<0 for x in A+B0):raise ValueError("actual nonnegative global content IDs")
        R0=[];sa=set();ea=set();self.nh=0
        for c in p["components"]:
            if isinstance(c,Mapping):co,st,en,hi=c["coefficient"],c["starts"],c["end_weights"],c["hits"]
            else:co,st,en,hi=c
            co=fbox(co);st=tuple(map(ibox,st));en=tuple(index(x)for x in en)
            if len(st)!=q or len(en)!=q or any(x not in(0,1)for x in en):raise ValueError("actual complete start/end predicate support")
            H=[]
            for s,e,l,h in hi:
                s,e,l,h=map(uint,(s,e,l,h))
                if s>e or e>self.n or l>h or h and(not st[s][1]or not en[e]):raise ValueError("actual positive physical target path box")
                H.append((s,e,l,h))
            self.nh+=len(H);R0.append(Physical(co,st,en,tuple(H)))
            sa.update(x for x,v in zip(A,st)if v[1]);ea.update(x for x,v in zip(B0,en)if v)
        if not R0:raise ValueError("actual complete prior components")
        self.components=tuple(R0);self.sids=tuple(sorted(sa));self.eids=tuple(sorted(ea));self.ks=len(sa);self.ke=len(ea)
        if self.ks>=(1<<32)or self.ke>=(1<<32):raise Refused("actual local class rank width")
        X={x:i for i,x in enumerate(self.sids)};Y={x:i for i,x in enumerate(self.eids)}
        # Inactive boundary IDs never contribute; dummy local rank 0
        # only for globally inactive starts/end predicates.
        self.sl=tuple(X.get(x,0)for x in A);self.el=tuple(Y.get(x,0)for x in B0)
        self.cells=self.ks*self.ke;self._geometry=None
    def quote(self):
        if self._geometry is not None:return dict(self._geometry)
        q=self.n+1;k=self.cells;ks,ke=self.ks,self.ke;c=len(self.components)
        base=q*(8+16)+c*64+c*q*17+self.nh*32+k*32
        scratch=ks*(8+16)+ke*16
        w=2*k+q;vis=0;rows=0
        for C0 in self.components:
            w+=1+3*ks+q+3*len(C0.hits);first={}
            if C0.coeff[1]:
                for i,(s,t)in enumerate(zip(self.sl,C0.starts)):
                    if t[1]and s not in first:first[s]=i
            for i in first.values():
                rows+=1;vis+=q-i
                w+=(8 if self.h0 else 5)*(q-i)+4*ke
        self._geometry=dict(boundaries=q,components=c,local_start_classes=ks,local_end_classes=ke,potential_cells=k,
            actual_active_component_rows=rows,boundary_visits=vis,target_hit_rows=self.nh,named_work_upper=w,
            named_input_output_bytes=base,named_scratch_offer=scratch,named_payload_offer=base+scratch)
        return dict(self._geometry)

class Result:
    def __init__(self,P,Z,H,stats):
        # Never retain the full decoded source packet with each result.
        self.sids=P.sids;self.eids=P.eids;self.ke=P.ke;self.out_bits=P.out_bits;self.geometry=P.quote();self.Z=Z;self.H=H;self.stats=stats
    @property
    def grid(self):return 1<<self.out_bits
    def rows(self):
        for i,u in enumerate(self.sids):
            for j,v in enumerate(self.eids):
                p=i*self.ke+j;z,h=self.Z[p],self.H[p]
                if z.hi or h.hi:yield u,v,int(z.lo),int(z.hi),int(h.lo),int(h.hi)
    def sums(self):
        return tuple(sum(int(getattr(x,k))for x in R0)for R0 in (self.Z,self.H)for k in ("lo","hi"))
    def receipt(self):return dict(geometry=self.geometry,execution=self.stats,grid_bits=self.out_bits)

class Native:
    def __init__(self,lib):
        self.lib=C.CDLL(lib)if isinstance(lib,(str,bytes))else lib;f=self.lib.endpoint_pairs
        f.argtypes=[U,U,U,C.POINTER(V),C.POINTER(V),C.POINTER(Rat),Rat,C.POINTER(Comp),U,
            C.POINTER(Box),U,C.POINTER(B),U,C.POINTER(Hit),U,U,U,C.POINTER(Box),C.POINTER(Box),U,U,U,C.c_double,C.POINTER(Stats)]
        f.restype=C.c_int;self.f=f
    def run(self,P,*,seconds,work=None,payload=None):
        if type(P)is not Packet or not 0<seconds<float("inf"):raise ValueError("actual native finite budget")
        Q=P.quote();work=uint(Q["named_work_upper"]if work is None else work)
        payload=uint(Q["named_payload_offer"]if payload is None else payload)
        if payload<Q["named_payload_offer"]or work<2*P.cells+P.n+1:raise Refused("actual native endpoint packet admission")
        k=P.cells
        if not k:return Result(P,(Box*0)(),(Box*0)(),dict(route="empty",complete=1))
        q=P.n+1;nc=len(P.components);start=monotonic()
        try:
            SL=(V*q)(*P.sl);EL=(V*q)(*P.el);D=(Rat*q)(*(rat(h)for h in P.h));h0=rat(P.h0)
            CS=(Comp*nc)();A=(Box*(q*nc))();E=(B*(q*nc))();HI=(Hit*P.nh)();j=0
            for i,X in enumerate(P.components):
                off=i*q;CS[i]=Comp(off,off,j,len(X.hits),rbox(X.coeff))
                for t,(a,b)in enumerate(X.starts):A[off+t]=Box(a,b)
                for t,v in enumerate(X.ends):E[off+t]=v
                for s,e,l,h in X.hits:HI[j]=Hit(s,e,l,h);j+=1
            Z=(Box*k)();H=(Box*k)();S0=Stats()
        except (MemoryError,OverflowError)as e:raise Refused("actual endpoint packed allocation")from e
        prep=monotonic()-start;rem=seconds-prep
        if rem<=0:raise Refused("actual endpoint preparation deadline")
        status=self.f(P.n,P.ks,P.ke,SL,EL,D,h0,CS,nc,A,len(A),E,len(E),HI,len(HI),P.in_bits,P.out_bits,Z,H,k,work,payload,rem,C.byref(S0))
        stats={n:int(getattr(S0,n))for n,_ in Stats._fields_};stats.update(route="native-fixed",preparation_seconds=prep,total_seconds=monotonic()-start)
        if status or not S0.complete:
            if status==2:
                e=Refused("actual native endpoint resource refusal");e.receipt=stats;raise e
            raise ValueError("actual native endpoint packet/ABI")
        return Result(P,Z,H,stats)
    def scan(self,p,start_labels,end_labels,*,h0=F(0),in_bits=44,out_bits=44,seconds,work=None,payload=None,fallback=False,limb_bits=None,owner_certified=False):
        start=monotonic();P=Packet(p,start_labels,end_labels,h0=h0,in_bits=in_bits,out_bits=out_bits,owner_certified=owner_certified)
        elapsed=monotonic()-start
        if seconds<=elapsed:raise Refused("actual physical endpoint packet acquisition deadline")
        try:R0=self.run(P,seconds=seconds-elapsed,work=work,payload=payload)
        except Refused as e:
            if not fallback:raise
            rem=seconds-(monotonic()-start);used=getattr(e,"receipt",{}).get("work",0)
            w=None if work is None else int(work)-used
            if rem<=0 or w is not None and w<0:raise
            R0=reference(P,seconds=rem,work=w,payload=payload,limb_bits=limb_bits)
            R0.stats["attempted_native"]=getattr(e,"receipt",{})
        R0.stats["full_seconds"]=monotonic()-start;return R0

def reference(P,*,seconds,work=None,payload=None,limb_bits=None):
    """Independent exact positive interval endpoint recurrence.
    No floating arithmetic. Input interval uncertainties unchanged.
    Named Fraction limb/payload caps, not whole Python heap."""
    if type(P)is not Packet or not 0<seconds<float("inf"):raise ValueError("actual exact reference budget")
    A=1<<P.in_bits;T=monotonic();W=0;k=P.cells;ks,ke=P.ks,P.ke
    base=P.quote()["named_input_output_bytes"] # conservative offered packed input/output tariff
    def limb_bytes(x):return 16+(x.numerator.bit_length()+7)//8+(x.denominator.bit_length()+7)//8
    def mass_bytes(x):return 16+sum(map(limb_bytes,x))
    zero=(F(0),F(0));live=base+2*k*mass_bytes(zero);peak=live
    def mem(d=0,scratch=0):
        nonlocal live,peak
        live+=d;peak=max(peak,live+scratch)
        if payload is not None and live+scratch>payload:raise Refused("actual reference named rational payload")
    mem()
    def poll(n=1):
        nonlocal W
        W+=n
        if work is not None and W>work or monotonic()-T>seconds:raise Refused("actual reference work/deadline")
    def guard(x):
        if limb_bits is not None and max(x.numerator.bit_length(),x.denominator.bit_length())>limb_bits:raise Refused("actual reference rational limb cap")
        return x
    Z=[zero for _ in range(k)];H=[zero for _ in range(k)]
    def add(x,y):return guard(x[0]+y[0]),guard(x[1]+y[1])
    def mul(x,r):return guard(x[0]*r),guard(x[1]*r)
    def put(D,i,v):
        old=D[i];mem(mass_bytes(v)-mass_bytes(old));D[i]=v
    q=P.n+1
    for C0 in P.components:
        for u in range(ks):
            poll();v=zero;mem((ke+1)*mass_bytes(zero));R0=[zero for _ in range(ke)]
            for i in range(q):
                poll();a=tuple(F(t,A)for t in C0.starts[i])if P.sl[i]==u else (F(0),F(0))
                if i==P.n:t=add(v,a)
                else:
                    t=add(mul(v,P.h[i]),mul(a,P.h0));nv=add(mul(v,1-P.h[i]),mul(a,1-P.h0))
                    mem(mass_bytes(nv)-mass_bytes(v),mass_bytes(a)+mass_bytes(t));v=nv
                if C0.ends[i]:j=P.el[i];put(R0,j,add(R0[j],t))
            for j,(l,h)in enumerate(R0):
                p=u*ke+j;put(Z,p,add(Z[p],(guard(l*C0.coeff[0]),guard(h*C0.coeff[1]))))
            mem(-mass_bytes(v)-sum(map(mass_bytes,R0)))
        for s,e,l,h in C0.hits:
            poll()
            if not k or not h:continue
            p=P.sl[s]*ke+P.el[e];put(H,p,add(H[p],(guard(F(l,A)*C0.coeff[0]),guard(F(h,A)*C0.coeff[1]))))
    def pack(V0):
        R0=(Box*k)()
        for j,(l,h)in enumerate(V0):poll();R0[j]=Box(cticks(l,P.out_bits,False),cticks(h,P.out_bits,True))
        return R0
    return Result(P,pack(Z),pack(H),dict(route="python-exact-endpoints",work=W,complete=1,peak_named_rational_payload=peak,total_seconds=monotonic()-T))

