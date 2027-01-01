"""ctypes compiler/owner for actual native positive field executor.

Materialize native_positive_prefix.cpp, compile shared library.
No source parsing or fitting; actual JMR/role frozen FieldLaw only.
Descriptor arrays immutable and borrowed for full native lifetime.
Native feed has actual cooperative wall and named capacity guards;
L.work covers Python preparation, NOT a strict native instruction/visit cap.
Native actual visits are separately reported by field/old receipts.
"""
import ctypes as C
from fractions import Fraction as F
from collections import Counter
from array import array
from time import perf_counter
import sys
from causal_native_package import u,blob
from jmr_online import PPMConfig,PPM as ExactPPM,nbytes
from predictive_state_operations import Refused

U=C.c_uint64;I=C.c_int64;J=C.c_uint32;B=C.c_uint8;P=C.c_void_p
NIL=(1<<32)-1
GO,RAW,LIT,ATOM,STOP=range(5)

class S(C.Structure):_fields_=[("m",U),("e",I)]
class R(C.Structure):_fields_=[("lo",S),("hi",S)]
class Factor(C.Structure):_fields_=[("n",U),("d",U)]
class Rec(C.Structure):_fields_=[("edge",J),("count",J),("total",J)]
class Action(C.Structure):_fields_=[("kind",J),("id",J),("w",R)]
class Raw(C.Structure):_fields_=[("dest",J),("first",J),("count",J),("pad",J),("hazard",R),("cont",R),("escape",R)]
class Byte(C.Structure):_fields_=[("y",J),("pad",J),("w",R)]
class Lit(C.Structure):_fields_=[("offset",J),("len",J),("dest",J),("pad",J)]
class Node(C.Structure):_fields_=[("first",J),("count",J)]
class Edge(C.Structure):_fields_=[("y",J),("child",J)]
class Map(C.Structure):_fields_=[("first",J),("count",J),("base",J),("dense",J)]
class Mass(C.Structure):_fields_=[("node",J),("pad",J),("term",R),("strict",R)]
class Comp(C.Structure):_fields_=[("map",J),("pad",J),("coef",R)]
class Atom(C.Structure):_fields_=[("dest",J),("root",J),("first",J),("count",J)]
class In(C.Structure):
    _fields_=[(x,J)for x in("ng","na","nr","nb","nl","nw","nn","ne","nm","nc","nk","nt")]+[(x,P)for x in("offsets","actions","raw","bytes","lit","words","node","edge","map","mass","comp","atom")]
class PStats(C.Structure):_fields_=[(x,U)for x in("semantic","physical","used","depth","history","n","dropped","arcs","count_visits","record_capacity","history_capacity")]
class FStats(C.Structure):_fields_=[(x,U)for x in("bytes","ready","peak_ready","ready_visits","gate_visits","appended","map_queries","retained_named","peak_named")]
for t,n in ((S,16),(R,32),(Factor,16),(Rec,12),(Action,40),(Raw,112),(Byte,40),(Lit,16),(Node,8),(Edge,8),(Map,16),(Mass,72),(Comp,40),(Atom,16),(PStats,88),(FStats,72)):
    if C.sizeof(t)!=n:raise RuntimeError("actual native prefix ABI")
if C.sizeof(In)!=48+12*C.sizeof(P):raise RuntimeError("actual native field descriptor ABI")

def info(x):return {k:int(getattr(x,k))for k,t in x._fields_}
def ptr(x):return None if x is None else C.cast(x,P)
def guard_uint(n,cap=NIL):
    if type(n)is not int or not 0<=n<=cap:raise Refused("actual native index width")
    return n
def dyad(q):
    """Canonical outward normalized 64-bit positive mantissas.
    Exact arbitrary int rational -> native box, no float."""
    q=F(q)
    if q<0:raise ValueError("actual positive coefficient")
    if not q:return R(S(0,0),S(0,0))
    n,d=q.numerator,q.denominator;k=n.bit_length()-d.bit_length()
    if (n<d<<k)if k>=0 else (n<<(-k)<d):k-=1
    e=k-63
    if not -(1<<63)<=e<1<<63:raise Refused("actual native dyadic exponent")
    a,b=(n,d<<e)if e>=0 else(n<<(-e),d)
    lo,rem=divmod(a,b);hi=lo+bool(rem)
    if not 1<<63<=lo<1<<64:raise ArithmeticError("actual normalized mantissa")
    eh=e+int(hi==1<<64)
    if not -(1<<63)<=eh<1<<63:raise Refused('actual upper exponent')
    h=S(1<<63,eh)if hi==1<<64 else S(hi,eh)
    return R(S(lo,e),h)
def rational(s,L=None):
    if not s.m:return F(0)
    if L is not None and abs(s.e)+64>L.bits:raise Refused("actual explicit dyadic endpoint limb cap")
    return F(s.m<<s.e)if s.e>=0 else F(s.m,1<<(-s.e))
def box(r,L=None):return rational(r.lo,L),rational(r.hi,L)
def row(a):return (a.lo.m,a.lo.e,a.hi.m,a.hi.e)

class Lib:
    def __init__(self,path):
        x=C.CDLL(str(path));self.x=x
        def f(n,res,A):
            q=getattr(x,n);q.restype=res;q.argtypes=A;return q
        self.pp_open=f("np_pp_open",P,[J,U,U,U,U,C.POINTER(C.c_int)])
        self.pp_close=f("np_pp_close",None,[P]);self.pp_info=f("np_pp_info",C.c_int,[P,C.POINTER(PStats)])
        self.pp_export=f("np_pp_export",C.c_int,[P,P,U,P,U]);self.pp_import=f("np_pp_import",C.c_int,[P,P,U,P,U,U,U])
        self.field_open=f("np_field_open",P,[C.POINTER(In),U,C.POINTER(R),C.POINTER(R),C.POINTER(C.c_int)])
        self.field_close=f("np_field_close",None,[P]);self.field_info=f("np_field_info",C.c_int,[P,C.POINTER(FStats)])
        self.field_stop=f("np_field_stop",C.c_int,[P,C.POINTER(R),C.POINTER(R)])
        self.field_law=f("np_field_law",C.c_int,[P,P,P])
        self.feed=f("np_feed",C.c_int,[P,P,P,U,P,P,P,U,P,C.POINTER(U),C.POINTER(U),C.c_double])
        self.feed_packet=f("np_feed_packet",C.c_int,[P,P,P,U,P,C.POINTER(U),C.c_double])
    @staticmethod
    def check(z):
        if z==1:raise ValueError('actual native descriptor/law status1')
        if z:raise Refused('actual native resource status '+str(z))

class Builder:
    """Actual immutable descriptor compiler, no source parser.
    Named list payload + final ctypes arrays coexist charged.
    """
    def __init__(self,ng,L,gate):
        self.L=L;self.ng=guard_uint(ng);self.gate=F(gate);self.A=[[]for _ in range(ng)]
        self.raw=[];self.byte=[];self.lit=[];self.words=bytearray()
        self.node=[];self.edge=[];self.map=[];self.mass=[];self.comp=[];self.atom=[]
        self.named=4*(ng+1)
        L.check(ng,self.named,"actual native field descriptor start")
    def append(self,A,x):
        k=guard_uint(len(A));n=C.sizeof(type(x));self.L.check(1,self.named+n,"actual native descriptor row");A.append(x);self.named+=n;return k
    def action(self,g,kind,id,w):
        if w:self.append(self.A[g],Action(guard_uint(kind),guard_uint(id),dyad(w)))
    def raw_id(self,dest,h,escape,counts,total):
        h=F(h);escape=F(escape);total=F(total)
        if not 0<h<=1 or not 0<escape<=total or sum(counts.values())+escape!=total:
            raise ValueError("actual proper affine raw emission")
        at=guard_uint(len(self.byte))
        for y,n in sorted(counts.items()):
            if n:self.append(self.byte,Byte(guard_uint(y,255),0,dyad(F(n)/total)))
        return self.append(self.raw,Raw(guard_uint(dest),at,guard_uint(len(self.byte)-at),0,dyad(h),dyad(1-h),dyad(escape/total)))
    def literal(self,w,g):
        if type(w)is not bytes:raise ValueError("actual literal word")
        at=guard_uint(len(self.words));guard_uint(at+len(w));self.L.check(len(w),self.named+len(w),"actual literal packet")
        self.words.extend(w);self.named+=len(w)
        return self.append(self.lit,Lit(at,guard_uint(len(w)),guard_uint(g),0))
    def tree(self,T):
        base=guard_uint(len(self.node));guard_uint(base+len(T))
        for D in T:
            a=guard_uint(len(self.edge))
            for y,k in sorted(D.items()):
                if type(k)is not int or not 0<=k<len(T):raise ValueError('actual trie child extent')
                self.append(self.edge,Edge(guard_uint(y,255),guard_uint(base+k)))
            self.append(self.node,Node(a,guard_uint(len(self.edge)-a)))
        return base,len(T)
    def count_map(self,tree,A):
        base,n=tree;first=guard_uint(len(self.mass));last=-1
        for i,t,s in A:
            if not 0<=i<n or i<=last or min(t,s)<0:raise ValueError("actual sorted nonnegative subtree count")
            last=i
            if t or s:self.append(self.mass,Mass(base+i,0,dyad(t),dyad(s)))
        k=len(self.mass)-first
        return self.append(self.map,Map(first,guard_uint(k),base,int(k==n)))
    def atom_id(self,tree,g,comps):
        first=guard_uint(len(self.comp))
        for mid,q in comps:
            if q:self.append(self.comp,Comp(guard_uint(mid),0,dyad(q)))
        return self.append(self.atom,Atom(guard_uint(g),tree[0],first,guard_uint(len(self.comp)-first)))
    def finish(self):
        return Prepared(self)

class Prepared:
    def __init__(self,B0):
        L=B0.L;offset=[0];A=[]
        for Q in B0.A:A.extend(Q);offset.append(len(A))
        counts=[B0.ng,len(A),len(B0.raw),len(B0.byte),len(B0.lit),len(B0.words),len(B0.node),len(B0.edge),len(B0.map),len(B0.mass),len(B0.comp),len(B0.atom)]
        for n in counts:guard_uint(n)
        rows=((J,offset),(Action,A),(Raw,B0.raw),(Byte,B0.byte),(Lit,B0.lit),(B,B0.words),(Node,B0.node),(Edge,B0.edge),(Map,B0.map),(Mass,B0.mass),(Comp,B0.comp),(Atom,B0.atom))
        self.named=sum(C.sizeof(t)*len(a)for t,a in rows)
        L.check(len(A),B0.named+self.named+8*len(A),"actual borrowed field ABI construction coexistence")
        self.arrays=tuple((t*len(a))(*a)if t is not B else (B*len(a)).from_buffer_copy(a)for t,a in rows)
        self.input=In(*counts,*(ptr(a)for a in self.arrays));self.base=dyad(1-B0.gate);self.grammar=dyad(B0.gate)
        self.counts=tuple(counts)

def compile_jmr(r):
    """Actual ordinary JMR/JPP reader at field start, no pending
    prefix or hidden source labels. Use owner Program/G rows/trie."""
    r.ready();L=r.L
    if r.phase not in(0,1)or r.prefix:raise ValueError("actual input field boundary")
    P0=r.C;B0=Builder(1 if P0 is None else len(P0.gates),L,r.M.gate)
    a,b=r.M.P.length[r.phase];B0.raw_id(NIL,F(a,a+b),1,{},1)
    if P0 is None:return B0.finish()
    M=r.G;T=M.trie;tree=B0.tree(T.children)
    mid=B0.count_map(tree,((i,t,T.total[i]-t)for i,t in enumerate(T.term)))
    tot=1+T.total[0];t,d=M.rows[r.phase];tt=sum(t);dd=sum(d)
    for g,c in zip(P0.starts,t):B0.action(0,GO,g,F(c,tt))
    for i,x in enumerate(P0.gates):
        if x is None:continue
        k,w,g=x
        if k==0:B0.action(i,LIT,B0.literal(P0.words[w],g),F(1))
        else:
            B0.action(i,RAW,B0.raw_id(g,F(1,2),1,{},1),F(1,tot))
            B0.action(i,ATOM,B0.atom_id(tree,g,((mid,F(1,tot)),)),F(1))
    B0.action(P0.end,STOP,0,F(d[0],dd))
    for w,c in zip(P0.delims[r.phase],d[1:]):B0.action(P0.end,LIT,B0.literal(P0.words[w],0),F(c,dd))
    return B0.finish()

def compile_role(F0):
    """Actual role_capture_online.Frontier (immutable field).
    Reuse owner's exact MassIndex projection; no duplicate source
    capture/lookup acquisition. If projection refused, direct
    owner semantics remains fallback, not zero atom weight."""
    L=F0.L;A=F0.A;C0=F0.C;B0=Builder(len(C0.gates),L,F0.gate)
    a,b=F0.P.length[A.j];B0.raw_id(NIL,F(a,a+b),1,{},1)
    trees=(B0.tree(A.trie.A),B0.tree(A.copy_trie.A));maps={}
    def component(t,C,q):
        if not q or not C:return None
        key=t,id(C)
        if key not in maps:
            D=F0.M.D.get(key)
            if D is None:raise Refused("actual owner role projection unavailable; direct fallback")
            T=F0.M.tree(t)
            def rows():
                for i,n in sorted(D.items()):
                    w=T.terminal[i];s=0 if w is None else C.get(w,0)
                    if not 0<=s<=n:raise ArithmeticError("actual exact strict subtree count")
                    yield i,s,n-s
            maps[key]=B0.count_map(trees[t],rows())
        return maps[key],q
    for g,v in zip(C0.starts,A.T):B0.action(0,GO,g,v)
    for i,x in enumerate(C0.gates):
        if x is None:continue
        k,w,g=x
        if k==0:B0.action(i,LIT,B0.literal(C0.words[w],g),F(1));continue
        z=F0.law(F0.gaterole[i])
        B0.action(i,RAW,B0.raw_id(g,z.hazard,z.byte_escape,z.byte_counts,z.byte_total),z.reserve)
        comps=tuple(v for v in(component(0,z.global_atoms,z.gcoef),component(0,z.atoms,z.acoef))if v is not None)
        if comps:B0.action(i,ATOM,B0.atom_id(trees[0],g,comps),F(1))
        c=component(1,z.donors,z.dcoef)
        if c is not None:B0.action(i,ATOM,B0.atom_id(trees[1],g,(c,)),F(1))
    B0.action(C0.end,STOP,0,A.K[0])
    for w,p in zip(C0.delims[A.j],A.K[1:]):B0.action(C0.end,LIT,B0.literal(C0.words[w],0),p)
    return B0.finish()

class NativePPM:
    def __init__(self,lib,C0,L,*,physical_bytes,history_cap=None):
        self.lib=lib;self.C=C0;self.L=L;self.ptr=None
        if not isinstance(C0,PPMConfig):raise ValueError("actual old PPM CP")
        self.physical_bytes=12*(physical_bytes//12)
        self.hcap=C0.depth if history_cap is None else history_cap
        if type(self.hcap)is not int or not 0<=self.hcap<=C0.depth or not 36<=self.physical_bytes<=12*(C0.cap//12):
            raise Refused("actual native old physical resource route")
        # Actual listed max path+factor stack/full law or rollback
        # journal and coexisting new bounded history.
        self.scratch=257*16+max(4*(self.hcap+1)+256+256*32,48*(self.hcap+1)+self.hcap+1)
        L.check(0,self.physical_bytes+self.hcap+self.scratch,"actual native PPM allocation")
        e=C.c_int();self.ptr=lib.pp_open(C0.depth,C0.cap,self.physical_bytes,self.hcap,self.scratch,C.byref(e))
        if not self.ptr:lib.check(e.value or 1)
        try:L.check(0,self.named+self.scratch,'actual native old allocated capacity')
        except BaseException:self.close();raise
    @property
    def named(self):
        q=self.receipt();return 12*q['record_capacity']+q['history_capacity']
    def close(self):
        if self.ptr:self.lib.pp_close(self.ptr);self.ptr=None
    def receipt(self):
        s=PStats();self.lib.check(self.lib.pp_info(self.ptr,C.byref(s)));z=info(s)
        z.update(used_bytes=12*z["used"],physical_bytes=12*z["physical"],semantic_bytes=12*z["semantic"],named_scratch=self.scratch);return z
    def import_exact(self,P0):
        """Actual previously verified Python PPM object, not
        arbitrary raw arrays. Exact same configured cap/depth."""
        if not isinstance(P0,ExactPPM)or P0.C!=self.C:raise ValueError('actual same verified old CP state')
        A=(J*len(P0.A)).from_buffer(P0.A);h=C.c_char_p(P0.h)
        self.lib.check(self.lib.pp_import(self.ptr,ptr(A),P0.used,ptr(h),len(P0.h),P0.n,P0.dropped))
    def wire(self):
        z=self.receipt();n=z["used"];nh=z["history"]
        self.L.check(0,self.named+2*(12*n+nh),"actual private native old checkpoint export")
        a=(Rec*n)();h=(B*nh)();self.lib.check(self.lib.pp_export(self.ptr,ptr(a),n,ptr(h),nh))
        w=bytes(a);hh=bytes(h);del a,h
        if sys.byteorder!='little':
            self.L.check(0,self.named+3*len(w)+len(hh),'actual endian conversion coexistence')
            A=array('I');A.frombytes(w);A.byteswap();w=A.tobytes();del A
        P0=(u(n),u(z['n']),u(z['dropped']),u(len(hh)),hh,w)
        self.L.check(0,self.named+len(w)+len(hh)+sum(map(len,P0)),'actual native old state wire output')
        return b''.join(P0)
    def exact(self):
        # Actual owner's structural validation and exact state
        # adoption, no old replay or approximate snapshot.
        return ExactPPM.read(self.C,self.L,self.wire())
    def __enter__(self):return self
    def __exit__(self,*a):self.close()

class NativeField:
    def __init__(self,lib,prepared,L,*,native_cap):
        self.lib=lib;self.P=prepared;self.L=L;self.ptr=None;self.cap=native_cap
        L.check(0,prepared.named+native_cap,"actual native field cap admission")
        e=C.c_int();self.ptr=lib.field_open(C.byref(prepared.input),native_cap,C.byref(prepared.base),C.byref(prepared.grammar),C.byref(e))
        if not self.ptr:lib.check(e.value or 1)
    def close(self):
        if self.ptr:self.lib.field_close(self.ptr);self.ptr=None
    def receipt(self):
        s=FStats();self.lib.check(self.lib.field_info(self.ptr,C.byref(s)));z=info(s);z.update(descriptor_bytes=self.P.named,native_cap=self.cap);return z
    def stop(self):
        q=R();r=R();self.lib.check(self.lib.field_stop(self.ptr,C.byref(q),C.byref(r)));return box(q,self.L),box(r,self.L)
    def law(self,old):
        self.L.check(0,self.P.named+self.cap+old.named+old.scratch+257*C.sizeof(R),"actual native full law admission")
        Q=(R*257)();self.lib.check(self.lib.field_law(self.ptr,old.ptr,ptr(Q)));return tuple(box(x,self.L)for x in Q)
    def feed(self,old,w,*,inverse=False,conditional=False,exact_tape=False):
        """Actual already observed bytes; native state commits
        each exactly once. Output arrays borrowed by returned
        receipt; only explicit committed prefix valid. No STOP."""
        if type(w)is not bytes:raise ValueError("actual raw observed input")
        n=len(w);k=min(old.C.depth+2,257)
        extent=(n*32*int(inverse)+n*32*int(conditional)+(16*n*k+8*(n+1))*int(exact_tape))
        self.L.check(0,self.P.named+self.cap+old.named+old.scratch+extent,"actual native batch output admission")
        A=(R*n)()if inverse else None;B0=(R*n)()if conditional else None
        T=(Factor*(n*k))()if exact_tape else None;O=(U*(n+1))()if exact_tape else None
        done=U();written=U();p=C.c_char_p(w);t=perf_counter()
        z=self.lib.feed(self.ptr,old.ptr,ptr(p),n,ptr(A),ptr(B0),ptr(T),n*k if exact_tape else 0,ptr(O),C.byref(done),C.byref(written),self.L.end-perf_counter())
        return dict(status=z,complete=z==0 and done.value==n,committed=done.value,factors=written.value,inverse=A,conditional=B0,tape=T,offsets=O,output_named=extent,seconds=perf_counter()-t)
    def feed_packet(self,w,inverse,conditional=False):
        """Actual external source-bound old inverse ledger only;
        no PPM traversal. Caller must bind exact source chronology."""
        n=len(w)
        if type(w)is not bytes or not isinstance(inverse,C.Array)or inverse._type_ is not R or len(inverse)!=n:raise ValueError('actual exact external inverse extent')
        self.L.check(0,self.P.named+self.cap+(32*n if conditional else 0),'actual native ledger route')
        Q=(R*n)()if conditional else None;done=U()
        z=self.lib.feed_packet(self.ptr,ptr(C.c_char_p(w)),ptr(inverse),n,ptr(Q),C.byref(done),self.L.end-perf_counter())
        return dict(status=z,complete=z==0 and done.value==n,committed=done.value,conditional=Q)
    def __enter__(self):return self
    def __exit__(self,*a):self.close()

def exact_old_history(feed):
    """Exact selected p factors from native old path (inverse
    integer ratios), no old state replay. Use committed prefix only."""
    T,O=feed["tape"],feed["offsets"]
    if T is None:raise Refused("actual exact factor tape unavailable")
    for i in range(feed["committed"]):
        q=F(1)
        for j in range(O[i],O[i+1]):
            a=T[j];q*=F(a.d,a.n)
        yield q


def field_cap(L,prepared,old,observed_bytes,*,inverse=False,conditional=False,exact_tape=False):
    """Named simultaneous capacity admission based on actual caller
    resource/headroom and requested output lifetimes. L.resident
    contains OTHER caller state, excluding these native objects.
    No arbitrary state/frontier threshold; dynamic native ready
    guard may still refuse exact route at later actual cut."""
    n=observed_bytes;k=min(old.C.depth+2,257)
    if type(n)is not int or n<0:raise ValueError("actual observed batch extent")
    out=n*32*(int(inverse)+int(conditional))+(16*n*k+8*(n+1))*int(exact_tape)
    c=L.cap-L.resident-prepared.named-old.named-old.scratch-out
    if c<1:raise Refused("actual native combined capacity")
    return c

