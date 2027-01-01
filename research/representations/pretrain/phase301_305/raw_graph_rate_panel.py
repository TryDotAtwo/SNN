"""Aligned exact directed raw graph ratio columns and all-rate point.
No raw observer replay. The retained private packet preserves every
byte+STOP position incl exact misses and inactive/neutral ratio1.
Numerical proposal never authorizes a decision.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from contextlib import contextmanager
import ctypes as C
import hashlib,mmap,struct,tempfile,os,shutil,math,sys
from raw_graph_language import Clock,append_model,STOP
from raw_graph_admission import Group,restrict,physical,Table,support_key
from raw_graph_old_mass import masses
from proper_gate_gc import nats_ticks,limb_bytes,dyadic
from predictive_state_operations import ticks
from causal_evidence_rates import neighbors
from joint_latent_parse import Refused
from semantic_shared_renewal_io import S,R,U,Z

ONE=(1<<63,-63);ZERO=(0,0)
EXP=(1<<63)//4-257

def endpoint(n,d,up):
    if type(n)is not int or type(d)is not int or n<0 or d<=0:raise ValueError("actual nonnegative exact ratio")
    if not n:return ZERO
    k=n.bit_length()-d.bit_length()
    if (n<d<<k if k>=0 else n<<(-k)<d):k-=1
    e=k-63
    if not -EXP<=e<=EXP:raise Refused("actual R32 exponent")
    a,b=(n,d<<e)if e>=0 else(n<<(-e),d);m,r=divmod(a,b)
    if up and r:m+=1
    if m==1<<64:m=1<<63;e+=1
    if not 1<<63<=m<1<<64 or not -EXP<=e<=EXP:raise Refused("actual R32 endpoint")
    return m,e

def ratio_box(B,h,n):
    if not n:return (*ONE,*ONE)
    if not 0<=h<=n:raise ArithmeticError("actual proper graph tickets")
    if not h:return (*ZERO,*ZERO)
    a,b=B
    return (*endpoint(h*b.denominator,n*b.numerator,False),*endpoint(h*a.denominator,n*a.numerator,True))

class Column:
    def __init__(self,path,N):
        self.path=Path(path);self.N=N
        if self.path.exists():raise FileExistsError("actual private ratio packet destination already exists")
        self.f=tempfile.NamedTemporaryFile(dir=self.path.parent,prefix=self.path.name+".",suffix=".partial",delete=False)
        self.tmp=Path(self.f.name);self.hash=hashlib.sha256();self.n=0;self.active=0;self.misses=0;self.hits=0;self.neutral=0;self.published=False
    def add(self,B,h,n):
        if self.n>=self.N:raise ValueError("actual aligned column extent")
        q=ratio_box(B,h,n);z=struct.pack("<QqQq",*q);self.f.write(z);self.hash.update(z);self.n+=1
        self.active+=int(bool(n));self.misses+=int(bool(n)and not h);self.hits+=int(bool(h));self.neutral+=int(q==(*ONE,*ONE))
    def publish(self):
        if self.n!=self.N or self.f.tell()!=32*self.N:raise ValueError("actual incomplete ratio column")
        self.f.flush();self.f.close()
        if self.path.exists():raise FileExistsError("actual private ratio destination changed")
        # Same local filesystem target. No partially written public path.
        os.link(self.tmp,self.path);self.published=True;self.tmp.unlink()
    def receipt(self):
        if not self.published:raise ValueError("actual complete published private column")
        return dict(path=str(self.path),records=self.n,bytes=32*self.n,sha256=self.hash.hexdigest(),active=self.active,
                    misses=self.misses,hits=self.hits,neutral=self.neutral)
    def close(self):
        if not self.f.closed:self.f.close()
        if not self.published and self.tmp.exists():self.tmp.unlink()

def collect(old,bank,features,groups,fields,old_mass_iter,L,*,reset,segment_limit,N,output_prefix,tape_bytes,owner_certified=False,prior_hits=None):
    """One same-source causal table pass, no G/C reaccumulation. Exactly
    32*N*groups private aligned bytes, checked before allocation.
    Every published column has the same full declared source extent.
    """
    if owner_certified is not True:raise ValueError("actual immutable old/source binding")
    A=tuple(features);G=tuple(groups);olditer=iter(old_mass_iter)
    if type(N)is not int or N<1 or not G or len(set(G))!=len(G)or type(tape_bytes)is not int or tape_bytes<0:raise ValueError("actual finite ratio panel")
    size=32*N*len(G);parent=Path(output_prefix).parent
    if size>tape_bytes or size>shutil.disk_usage(parent).free:raise Refused("actual aligned ratio packet capacity")
    U0=tuple(sorted({i for g in G for i in g.features}));V,J=restrict(A,Group(U0));I0=dict(zip(U0,J));Q=tuple(Group(tuple(I0[i]for i in g.features),g.phases)for g in G)
    M=append_model(old,bank,V,(((),1,3),),F(1,2),reset=reset,segment_limit=segment_limit)
    C0=Clock(M,L);T=tuple(Table(L)for _ in G);P=[];n=0;t=monotonic();success=False
    try:
        for i in range(len(G)):P.append(Column(f"{output_prefix}.ratio{i}.private.bin",N))
        for i,ab in enumerate(fields):
            if len(ab)!=2:raise ValueError("actual alternating field source")
            for j,w in enumerate(ab):
                p=next(olditer,None)
                if p is None or p[:2]!=(i,j)or len(p[2])!=len(w)+1 or type(w)is not bytes:raise ValueError("actual same old target alignment")
                for k in range(len(w)+1):
                    if n>=N or C0.phase!=j:raise ValueError("actual complete chronological event extent")
                    y=w[k]if k<len(w)else STOP;B=tuple(map(F,p[2][k]))
                    if len(B)!=2 or not 0<B[0]<=B[1]<=1:raise ValueError("actual positive strongest old probability")
                    X=C0.features();H=tuple(support_key(X,g,j)for g in Q)
                    for g,a,t0,v in zip(G,H,T,P):
                        L.charge(2+len(g.features));h,m=t0.pair(a,y);v.add(B,h,m)
                    for a,t0 in zip(H,T):t0.commit(a,y)
                    if C0.commit(y):
                        for t0 in T:t0.reset()
                    n+=1
        if n!=N or next(olditer,None)is not None:raise ValueError("actual complete old/source extent")
        if prior_hits is not None and tuple(prior_hits)!=tuple(v.hits for v in P):
            raise ValueError("actual same previous causal table hit geometry")
        state=tuple(dict(retained_contexts=len(t0.rows),distinct_final_edges=t0.edge_rows,
                         RGI1_edge_payload_lower_bytes=t0.edge_rows*(2+len(g.features))+t0.count_bytes)for g,t0 in zip(G,T))
        for v in P:v.publish()
        success=True
        return dict(complete=True,events=n,fields=C0.fields,packet_bytes=size,seconds=monotonic()-t,
                    columns=tuple(dict(v.receipt(),group=list(g.features),phases=g.phases,**s)for v,g,s in zip(P,G,state)),limits=L.receipt())
    except Refused as e:
        return dict(complete=False,events=n,fields=C0.fields,packet_bytes=0,seconds=monotonic()-t,
                    reason=str(e),partial_column_records=tuple(v.n for v in P),limits=L.receipt())
    finally:
        C0.close()
        for t0 in T:t0.reset()
        for v in P:
            v.close()
            if not success and v.published and v.path.exists():v.path.unlink()

def stamp(s):return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns

def bind_column(row,deadline):
    """One actual immutable packet verification, reused for all rate
    points. Owner must not concurrently mutate private published file."""
    p=Path(row["path"]);n=row["records"]
    if type(n)is not int or n<1 or row["bytes"]!=32*n:raise ValueError("actual full ratio column extent")
    if monotonic()>=deadline:raise Refused("actual column verification deadline")
    with p.open("rb")as f:
        q=stamp(os.fstat(f.fileno()))
        if q[2]!=32*n or hashlib.file_digest(f,"sha256").hexdigest()!=row["sha256"]or stamp(os.fstat(f.fileno()))!=q:
            raise ValueError("actual immutable ratio column hash")
    if stamp(p.stat())!=q or monotonic()>=deadline:raise Refused("actual ratio column changed/deadline")
    return dict(row,_bound_stamp=q)

@contextmanager
def mapped(row):
    p=Path(row["path"]);q=row.get("_bound_stamp")
    if q is None:raise ValueError("actual verified ratio column required")
    with p.open("rb")as f:
        if stamp(os.fstat(f.fileno()))!=q:raise ValueError("actual immutable ratio column changed")
        b=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)
        try:yield b
        finally:b.close()
        if stamp(os.fstat(f.fileno()))!=q or stamp(p.stat())!=q:raise ValueError("actual immutable ratio column changed")

def numeric_root(row,bits,deadline):
    """Approximate root of concave upper endpoint function only.
    Bisection grid is requested exact log resolution (not a fit
    threshold); all subsequent exclusion/witness proof directed.
    """
    if monotonic()>=deadline:raise Refused("actual numeric gate deadline")
    import numpy as np
    S0=1<<bits
    with mapped(row)as b:
        A=None
        try:
            A=np.ndarray((row["records"],),dtype=np.dtype([("lm","<u8"),("le","<i8"),("hm","<u8"),("he","<i8")]),buffer=b)
            m=A["hm"].astype(np.float64);e=A["he"]+63
            # Stable z=(r-1)/(r+1) in [-1,1] even for huge exponent.
            z=np.full(len(m),-1.,dtype=np.float64);q=(m>0)&(e<0);p=(m>0)&(e>=0)
            r=np.ldexp(m[q]/float(1<<63),np.maximum(e[q],-1074).astype(np.int32));z[q]=(r-1)/(r+1)
            r=np.ldexp(float(1<<63)/m[p],-np.minimum(e[p],1074).astype(np.int32));z[p]=(1-r)/(1+r)
        finally:del A
    calls=0
    def der(k):
        nonlocal calls
        if monotonic()>=deadline:raise Refused("actual numeric gate deadline")
        a=k/S0;calls+=1
        # Strict interior k, denominator stays positive.
        return float(np.sum(2*z/(1+(2*a-1)*z),dtype=np.float64))
    l,h=1,S0-1;u,v=der(l),der(h)
    if not math.isfinite(u)or not math.isfinite(v):return F(1,2),calls
    if u<=0:return F(0),calls
    if v>=0:return F(h,S0),calls
    while h-l>1:
        k=(l+h)//2;d=der(k)
        if not math.isfinite(d):break
        if d>0:l=k
        else:h=k
    return F((l+h)//2,S0),calls

class Signed(C.Structure):_fields_=[("lo",U),("hi",U),("negative",U)]
class Out(C.Structure):_fields_=[("raw_lo",Signed),("raw_hi",Signed),("pos",R),("neg",R),("curv",R)]
class Stats(C.Structure):_fields_=[(k,U)for k in ("requested","records","misses","events","complete","reason","log_calls","named_work_upper")]+[("seconds",C.c_double)]
assert C.sizeof(R)==32 and C.sizeof(Signed)==24 and C.sizeof(Out)==144 and C.sizeof(Stats)==72

def signed(q):
    if q.negative not in (0,1):raise ArithmeticError("actual signed tick ABI")
    a=int(q.lo)+(int(q.hi)<<64);return -a if q.negative else a

def box(x):
    x=F(x);return R(S(*endpoint(x.numerator,x.denominator,False)),S(*endpoint(x.numerator,x.denominator,True)))

def readbox(x,limb_cap):
    a=x.pair()
    if sum(limb_bytes(z)for z in a)>limb_cap:raise Refused("actual directed derivative limb payload cap")
    return tuple(map(dyadic,a))

@dataclass(frozen=True)
class Point:
    rate:F
    raw:tuple
    derivative:tuple # derivative of upper endpoint source envelope, nats
    curvature:F # global lower of minus second derivative
    upper:int # complete all-rate raw upper in bits ticks
    stats:dict

def upper_point(a,raw,der,C0,bits):
    C0=F(C0);d,e=der;A=[F(0)]
    for g,r in ((-d,a),(e,1-a)):
        if g<=0 or not r:continue
        t=min(r,g/C0)if C0 else r;A.append(g*t-C0*t*t/2)
    return raw[1]+nats_ticks(max(A),bits)[1]

class Native:
    def __init__(self,lib):
        self.lib=C.CDLL(str(Path(lib).resolve()));self.f=self.lib.raw_graph_gate_point
        self.f.argtypes=[Z,U,U,U,R,R,C.c_uint,U,C.c_double,C.POINTER(Out),C.POINTER(Stats)];self.f.restype=C.c_int
    def point(self,row,a,bits,deadline,limb_cap):
        a=F(a);n=row["records"];m=row["misses"]
        if not 0<=a<1 or not 2<=bits<=55 or sys.byteorder!="little":raise ValueError("actual native aligned rate ABI")
        left=deadline-monotonic()
        if left<=0:raise Refused("actual remaining native gate wall")
        quote=n*(1+4+2+2+3+2+4*bits)+(1+2+1+2+4*bits if m else 0);q=Out();st=Stats()
        if quote>=1<<64:raise Refused("actual native gate work width")
        with mapped(row)as b:
            A=C.c_char.from_buffer(b)
            try:rc=self.f(C.addressof(A),n,m,n,box(1-a),box(a),bits,quote,left,C.byref(q),C.byref(st))
            finally:del A
        if rc or not st.complete or st.records!=n or st.events!=n or st.misses!=m:raise Refused(f"actual native rate point incomplete {rc}/{st.reason}")
        raw=signed(q.raw_lo),signed(q.raw_hi);p=readbox(q.pos,limb_cap);v=readbox(q.neg,limb_cap);d=(p[0]-v[1],p[1]-v[0]);c=readbox(q.curv,limb_cap)[0]
        if raw[0]>raw[1]or d[0]>d[1]or c<0:raise ArithmeticError("actual directed point receipt")
        return Point(a,raw,d,c,upper_point(a,raw,d,c,bits),{k:getattr(st,k)for k,t in st._fields_})

def reference_point(row,a,bits,deadline,limb_cap):
    """Exact rational source point fallback, no new raw pass. Directed
    derivative/curvature sums on requested integer grid (no huge LCM).
    """
    a=F(a)
    if not 0<=a<1:raise ValueError("actual strict graph reserve rate")
    S0=1<<bits;lo=hi=dl=dh=c=0;miss=0
    with mapped(row)as b:
        for lm,le,hm,he in struct.iter_unpack("<QqQq",b):
            if monotonic()>=deadline:raise Refused("actual exact rate deadline")
            z=((lm,le),(hm,he))
            if sum(limb_bytes(x)for x in z)>limb_cap:raise Refused("actual ratio limb payload")
            r,s=map(dyadic,z)
            if not 0<=r<=s:raise ValueError("actual directed source ratio")
            miss+=int(not s)
            if r==s==1:continue
            x=1-a+a*r;y=1-a+a*s
            lo+=ticks(x,bits)[0];hi+=ticks(y,bits)[1]
            g=S0*(s-1)/y;h=S0*((s-1)/max(F(1),s))**2
            dl+=g.numerator//g.denominator;dh+=-((-g.numerator)//g.denominator);c+=h.numerator//h.denominator
    if miss!=row["misses"]:raise ValueError("actual aligned miss count")
    d=F(dl,S0),F(dh,S0);v=F(c,S0)
    return Point(a,(lo,hi),d,v,upper_point(a,(lo,hi),d,v,bits),dict(complete=True,records=row["records"],route="rational"))

def fit(row,old,bank,features,g,bits,*,reset,segment_limit,native,deadline,limb_cap,point_cap=None):
    """One actual numerical root and exact concavity certificate first.
    Further physical-width proposals only if remaining upper can
    improve actual incumbent; unvisited rates not claimed optimal.
    """
    S0=1<<bits;points=[];best=None;best_lower=0;U0=None;reason=None
    def evaluate(a):
        nonlocal best,best_lower,U0
        if point_cap is not None and len(points)>=point_cap:raise Refused("actual rate point budget")
        q=native.point(row,a,bits,deadline,limb_cap)if native is not None else reference_point(row,a,bits,deadline,limb_cap)
        U0=q.upper if U0 is None else min(U0,q.upper)
        cp=None;fee=0;paid=q.raw
        if a:
            cp=physical(old,bank,features,g,a,reset=reset,segment_limit=segment_limit).wire();fee=8*(len(cp)-len(old))*S0
            paid=q.raw[0]-fee,q.raw[1]-fee
            if paid[0]>best_lower:best_lower=paid[0];best=(cp,q,paid,fee)
        points.append(dict(rate=str(a),raw_ticks=q.raw,upper_ticks=q.upper,paid_ticks=paid,fee_ticks=fee,stats=q.stats))
    from raw_graph_language import minimum_bytes
    minimum=minimum_bytes(physical(old,bank,features,g,F(1,2),reset=reset,segment_limit=segment_limit))
    minfee=8*(minimum-len(old))*S0;calls=0;x=None
    try:
        row=bind_column(row,deadline);x,calls=numeric_root(row,bits,deadline);evaluate(x)
        if U0>minfee+best_lower and not x:evaluate(F(1,S0))
        if U0>minfee+best_lower and x:
            # Existing actual Farey neighbor fitter, physical ULEB
            # denominator plateaus through the numerical root width.
            D=127;R0=set()
            while D<x.denominator:
                R0.update(neighbors(x,D));D=128*(D+1)-1
            R0.update(neighbors(x,x.denominator))
            V=[]
            for a in R0-{x,F(0)}:
                cp=physical(old,bank,features,g,a,reset=reset,segment_limit=segment_limit).wire();fee=8*(len(cp)-len(old))*S0
                V.append((fee,abs(a-x),a))
            for fee,_,a in sorted(V):
                if U0-fee>best_lower:evaluate(a)
                if U0-minfee<=best_lower:break
    except Refused as e:reason=str(e)
    status="no complete directed point"if U0 is None else "all positive rates paid excluded"if U0<=minfee else "strict source witness pending decoded replay"if best is not None else "all-rate upper open; no strict priced witness"
    return dict(complete_source=True,decision_status=status,reason=reason,numeric_rate=None if x is None else str(x),numeric_scans=calls,
                points=points,raw_all_rate_upper_ticks=U0,minimum_fee_ticks=minfee,paid_upper_ticks=None if U0 is None else U0-minfee,
                paid_lower_ticks=best_lower,best=best,scale=S0)

