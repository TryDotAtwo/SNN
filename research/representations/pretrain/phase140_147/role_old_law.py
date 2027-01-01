"""Generic frozen old byte law for a deterministic role overlay.

PST and actual DGR/DPR are installed adapters. DGR is not cloned or
reinterpreted as a finite private state: its ONE native old marginal
observer updates on every committed actual byte. The role event port
uses its frozen FNG public contexts with explicitly neutral map IDs.
This is a new autoregressive law, not conditioning a hidden mixture
of old DGR latent paths and the role head.

Directed interval mode certifies likelihood/MAP when bounds suffice;
exact Fraction mode uses the actual resource-bounded native route.
No silent floating approximation, redraw, or unpriced replay.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from time import perf_counter
from array import array
from bisect import bisect_right,bisect_left
from predictive_state_operations import Model as PST,Refused,ticks
from pst_memory_bridge import Prefix
from causal_native_package import u,blob,Reader as Code,finish,index,Law
from pst_structured_memory_model import event,boundary,start_cursor,advance_cursor

@dataclass(frozen=True)
class OldDefinition:
    cp:bytes
    public:object
    kind:str
    @property
    def base_cp(self):return self.public.base
    def reader(self,resources=None):return OldReader(self,resources)

def old_definition(cp):
    if type(cp)is not bytes:raise ValueError('actual immutable old CP')
    if cp.startswith((b'BOP1',b'ROP1')):
        from group_odds_old_law import definition
        return definition(cp)
    if cp.startswith((b'DGR1',b'DPR1')):
        from phase102_causal_provider import provider_read
        from phase109_direct_provider import direct_read
        w=direct_read(cp)[0]if cp.startswith(b'DGR1')else cp
        base,_,p=provider_read(w)
        if len(p)!=1:raise ValueError('installed DGR adapter is one actual provider')
        return OldDefinition(cp,PST(base),'dgr')
    if not cp.startswith((b'PST1',b'FNG2',b'\0',b'\1')):raise ValueError('unknown installed old-law adapter')
    M=PST.read(cp)
    if M.wire()!=cp:raise ValueError('canonical actual old checkpoint')
    return OldDefinition(cp,M,'pst')

@dataclass(frozen=True)
class Resources:
    lib:str
    memory:int
    seconds:float
    horizon:int=0
    route:str='interval'
    bit_cap:object=None
    cache_bytes:int=0
    def __post_init__(self):
        from math import isfinite
        if type(self.memory)is not int or self.memory<1 or not isfinite(self.seconds)or self.seconds<=0 or type(self.horizon)is not int or self.horizon<0 or self.route not in('interval','exact')or type(self.cache_bytes)is not int or self.cache_bytes<0:raise ValueError('actual native resource contract')
        if self.route=='exact'and not self.horizon and self.bit_cap is None:raise ValueError('actual exact limb/horizon cap')

def dyadic(x):
    m,e=x
    return F(m<<e)if e>=0 else F(m,1<<-e)
def prefix_loss_upper(z,bits):
    # Cheap exact directed ceiling in whole bits from native lower
    # mantissa/exponent, no per-byte Fraction/log computation.
    m,e=z[0]
    if m<=0:raise Refused('positive old target interval unresolved')
    return max(0,-e-(m.bit_length()-1))*(1<<bits)

def endpoints(z):
    a,b=map(dyadic,z);b=min(F(1),b)
    if not 0<a<=b<=1:raise Refused('positive old target interval unresolved')
    return a,b

class OldReader:
    def __init__(self,D,R=None,track_public=True):
        self.track_public=bool(track_public);self.D=D;self.native=None;self.exact=D.kind=='pst'
        if D.kind=='pst':self.old=D.public.reader()
        else:
            if not isinstance(R,Resources):raise ValueError('DGR actual native resource contract required')
            from dgr_online import NativeDGRReplay
            self.end=perf_counter()+R.seconds
            self.native=NativeDGRReplay(R.lib,D.cp,R.memory,R.seconds,horizon=R.horizon,
                cache_bytes=R.cache_bytes,route=R.route,bit_cap=R.bit_cap)
            self.exact=R.route=='exact'
            if self.track_public:
                C=self.native.model.contexts;self.ids={c:i+1 for i,c in enumerate(C)};self.K=max(map(len,C),default=0)
        self.reset()
    def remain(self):
        q=self.end-perf_counter()
        if q<=0:raise Refused('actual old observer deadline')
        return q
    def reset(self):
        if self.native is None:self.old.reset()
        else:self.native.reset();self.h=b''
    def prefix(self):
        if self.native is None:return Prefix(self.old.B.leaf(self.old.h),self.old.s,None)
        if not self.track_public:raise ValueError('old source target-only observer')
        l=next((self.ids[self.h[-d:]if d else b'']for d in range(len(self.h),-1,-1)if (self.h[-d:]if d else b'')in self.ids),0)
        return Prefix(l,0,None)
    def event(self,y):
        P=self.prefix();return event(self.D.public,P.state,P.leaf,y)
    def p(self,y):
        if self.native is None:
            x=self.old.M.rows[self.old.s].prob(self.old.B.probability(self.old.B.leaf(self.old.h),y),y);return x,x
        if self.exact:
            q=self.native.exact_probability(y,self.remain());return q,q
        return endpoints(self.native.probability(y,self.remain()))
    def observe_packet(self,y):
        if self.native is None:
            x=self.old.observe(y);return x,x
        q=self.native.exact_probability(y,self.remain())if self.exact else None
        z=self.native.observe(y,self.remain())
        if self.track_public:self.h=(self.h+bytes((y,)))[-self.K:]if self.K else b''
        if q is not None:
            a,b=endpoints(z)
            if not a<=q<=b:raise AssertionError('exact old target outside native interval')
            return q,q
        return z
    def observe(self,y):
        z=self.observe_packet(y)
        return z if self.exact else endpoints(z)
    def weights(self):
        if self.native is None:return tuple((q,q)for q in self.old.law())
        if self.exact:return tuple(self.p(y)for y in range(256))
        return tuple(endpoints(z)for z in self.native.weights(self.remain()))
    def close(self):
        if self.native is not None:self.native.close();self.native=None

def mixture(p,alpha,head,y):
    a,b=p
    if head is None:return (a,b),(F(1),F(1))
    m=int(head==y);q=((1-alpha)*a+alpha*m,(1-alpha)*b+alpha*m)
    r=(1-alpha+alpha*m/b,1-alpha+alpha*m/a)
    return q,r

def exact_map(L):
    # Certified least-byte tie rule. Return unresolved for overlapping
    # interval comparisons; no invented midpoint winner.
    for i,(a,b)in enumerate(L):
        if all(a>h if j<i else a>=h for j,(l,h)in enumerate(L)if j!=i):return i
    return None

class OverlayOnline:
    def __init__(self,M,resources):
        self.model=M;self.old=M.base.reader(resources);self.exact=self.old.exact;self.reset()
    def reset(self):
        self.old.reset();self.cap=bytearray();self.prev=None
        from pst_structured_memory_model import INVALID
        self.prevkey=INVALID;self.cursor=None;self.D={};self.failed=False
    def check(self):
        if self.failed:raise RuntimeError('reader invalid after refusal; reset/replay')
    def law(self):
        self.check();h=self.cursor[0][self.cursor[1]]if self.cursor else None
        A=tuple(mixture(p,self.model.gate.rate,h,y)[0]for y,p in enumerate(self.old.weights()))+((F(0),F(0)),)
        return tuple(p[0]for p in A)if self.exact else A
    def greedy(self):
        A=self.law()[:256]
        return min(range(256),key=lambda i:(-A[i],i))if self.exact else exact_map(A)
    def observe_ratio(self,y):
        self.check();index(y,256);M=self.model;S=M.S;e=self.old.event(y);C=self.cursor
        try:
            p=self.old.observe(y);q,r=mixture(p,M.gate.rate,C[0][C[1]]if C else None,y)
            self.cursor=advance_cursor(C,y);self.cap.append(y)
            if boundary(S.route.guard,e):
                from role_binder_program import Snapshot,writer
                w=bytes(self.cap)
                if S.route.trigger is not None and not S.fires(Snapshot(w,self.prev,self.prevkey,self.cursor,self.D),e):return q,r
                k=writer(S.route,w,self.prev,self.prevkey,e,self.D)
                A=Snapshot(w,self.prev,self.prevkey,self.cursor,self.D)
                self.cursor=start_cursor(S.choose_word(A,e,w,self.prev,self.D))
                self.prev=w;self.prevkey=k;self.cap.clear()
            return q,r
        except BaseException:self.failed=True;raise
    def observe(self,y):
        q,r=self.observe_ratio(y);return q[0]if self.exact else q
    def close(self):self.old.close()


class BareOnline:
    """Actual bare frozen old-law fallback (no added observer)."""
    def __init__(self,D,R=None):self.old=D.reader(R);self.exact=self.old.exact;self.failed=False
    def reset(self):self.old.reset();self.failed=False
    def law(self):
        if self.failed:raise RuntimeError('reader invalid after refusal; reset/replay')
        A=self.old.weights()+((F(0),F(0)),)
        return tuple(p[0]for p in A)if self.exact else A
    def greedy(self):
        A=self.law()[:256];return min(range(256),key=lambda i:(-A[i],i))if self.exact else exact_map(A)
    def observe_ratio(self,y):
        if self.failed:raise RuntimeError('reader invalid after refusal; reset/replay')
        try:return self.old.observe(y),(F(1),F(1))
        except BaseException:self.failed=True;raise
    def observe(self,y):
        q,r=self.observe_ratio(y);return q[0]if self.exact else q
    def close(self):self.old.close()

@dataclass(frozen=True)
class RawSlice:
    raw:bytes
    a:int
    b:int
    def __len__(self):return self.b-self.a
    def __iter__(self):return iter(memoryview(self.raw)[self.a:self.b])
    def __getitem__(self,i):
        if isinstance(i,slice):
            a,b,k=i.indices(len(self))
            if k==1:return self.raw[self.a+a:self.a+b]
            return bytes(self[j]for j in range(a,b,k))
        if i<0:i+=len(self)
        if not 0<=i<len(self):raise IndexError(i)
        return self.raw[self.a+i]

class ObservedSource:
    """Exact outward native old target ledger on existing immutable
    public FNG Tape. One actual DGR traversal, no candidate copies.
    Native endpoint packet 32B/byte, NLL prefix 8B/byte unless
    integer overflow, public Tape/allocator/native resources separate.
    Existing exact same-base public Tape is authoritative; independent final decoded replay rechecks actual event/old score.
    """
    def __init__(self,tape,old_cp,W,bits,physical,resources):
        D=old_definition(old_cp)
        if D.kind!='dgr'or tape.base!=D.base_cp or resources.route!='interval':raise ValueError('same actual DGR interval/public tape')
        self.definition=D;self.old_cp=old_cp;self.tape=tape;self.M=D.public;self.W=W;self.bits=bits;self.scale=1<<bits;self.phys=physical
        self.N=tape.N;self.O=[0];self.raw=[];self.U=[];self.P=[];self.fixed=5*self.N+len(tape.docs)*8
        if array('Q').itemsize!=8 or array('q').itemsize!=8:raise Refused('actual native endpoint packet ABI')
        physical.admit(41*self.N+8*len(tape.docs));W.charge(0,self.fixed,'actual old endpoint packet preadmission')
        R=OldReader(D,resources,track_public=False)
        try:
            for doc in tape.docs:
                physical.admit(41*len(doc)+8);R.reset()
                b=bytearray();U0=array('Q',(0,));P0=array('Q');E0=array('q');P1=array('Q');E1=array('q');s=0
                for l,y in doc:
                    W.charge(1,self.fixed,'actual frozen DGR target')
                    z=R.observe_packet(y)
                    (m,e),(n,f)=z;P0.append(m);E0.append(e);P1.append(n);E1.append(f);b.append(y)
                    s+=prefix_loss_upper(z,bits)
                    if isinstance(U0,array)and s>=1<<64:U0=list(U0)
                    U0.append(s)
                self.P.append((P0,E0,P1,E1));self.U.append(U0);self.raw.append(bytes(b));self.O.append(self.O[-1]+len(b))
        finally:R.close()
        self.O=tuple(self.O);self.raw=tuple(self.raw);self.U=tuple(self.U);self.P=tuple(self.P)
        self.raw_upper=sum(x[-1]for x in self.U)
    @classmethod
    def from_packet(cls,tape,old_cp,W,bits,physical,packet,prefix=None):
        """Existing actual native immutable endpoint packet, no old
        observer replay or copied endpoints. Required packet ABI:
        cp, raw bytes, offsets, N, pair(global index). Optional
        prefix is a trusted exact directed tick prefix from the same
        packet and precision, otherwise compute it from endpoints.
        """
        D=old_definition(old_cp)
        if D.kind!='dgr'or tape.base!=D.base_cp or packet.cp!=old_cp or type(packet.raw)is not bytes or packet.N!=tape.N:raise ValueError('actual same old/source endpoint packet')
        O=tuple(packet.offsets)
        if len(O)!=len(tape.docs)+1 or O[0]or O[-1]!=len(packet.raw)or any(a>b for a,b in zip(O,O[1:])):raise ValueError('actual same document reset geometry')
        A=cls.__new__(cls);A.definition=D;A.old_cp=old_cp;A.tape=tape;A.M=D.public;A.W=W;A.bits=bits;A.scale=1<<bits;A.phys=physical;A.N=tape.N;A.O=O;A.packet=packet
        A.raw=tuple(RawSlice(packet.raw,a,b)for a,b in zip(O,O[1:]));A.fixed=5*A.N+8*len(tape.docs);A.P=None
        for doc,x in zip(tape.docs,A.raw):
            if len(doc)!=len(x):raise ValueError('actual document extent')
            if getattr(doc,'raw',None)is x.raw and getattr(doc,'a',None)==x.a and getattr(doc,'b',None)==x.b:continue
            # Exact source identity if the compact Tape has an
            # independent owned raw buffer. No hash-only inference.
            for (_,y),z in zip(doc,x):
                W.charge(1,A.fixed,'role_native_packet_source_identity')
                if y!=z:raise ValueError('actual same raw tape')
        if prefix is None:
            physical.admit(8*A.N+8*len(A.raw));U=[]
            for d,x in enumerate(A.raw):
                z=array('Q',(0,));s=0
                for i in range(len(x)):
                    W.charge(1,A.fixed,'role_native_packet_nll_prefix');s+=prefix_loss_upper(packet.pair(O[d]+i),bits)
                    if isinstance(z,array)and s>=1<<64:z=list(z)
                    z.append(s)
                U.append(z)
            A.U=tuple(U)
        else:
            if getattr(prefix,'packet',None)is not packet or getattr(prefix,'bits',None)!=bits:raise ValueError('actual packet-native certified prefix identity')
            U=tuple(prefix.docs)
            if len(U)!=len(A.raw)or any(len(x)!=len(d)+1 or x[0]for x,d in zip(U,A.raw)):raise ValueError('actual same packet prefix extent')
            A.U=U # trusted exact immutable packet-native prefix contract
        A.raw_upper=sum(x[-1]for x in A.U);return A
    def interval(self,d,i):
        k=self.interval_key(d,i);return endpoints(((k[0],k[1]),(k[2],k[3])))
    def interval_key(self,d,i):
        if hasattr(self,'packet'):
            (a,b),(c,e)=self.packet.pair(self.O[d]+i);return a,b,c,e
        P,E,Q,F0=self.P[d];return (P[i],E[i],Q[i],F0[i])
    def upper(self,d,i,j):return int(self.U[d][j])-int(self.U[d][i])
    def locate(self,t):
        d=bisect_right(self.O,t)-1;return d,t-self.O[d]
    def event(self,t):
        d,i=self.locate(t);l,c=self.tape.docs[d][i]
        return event(self.M,0,l,c)
    def guard_upper(self,positions):
        if isinstance(positions,range)and positions==range(self.N):
            return sum(self.upper(d,1,len(x))for d,x in enumerate(self.raw)if x)
        U=0;last=-1
        if len(positions)<=len(self.raw)*max(1,len(positions).bit_length()):
            for t in positions:
                d,i=self.locate(t)
                if d!=last:U+=self.upper(d,i+1,len(self.raw[d]));last=d
        else:
            for d,(a,b)in enumerate(zip(self.O,self.O[1:])):
                j=bisect_left(positions,a)
                if j<len(positions)and positions[j]<b:U+=self.upper(d,positions[j]-a+1,b-a)
        return U

class CrossOverlay:
    """XCO1 canonical generic-old XCL effect library. Its existing
    XCL structural suffix is stored once, without duplicating the
    public FNG CP already in DGR. Full same typed XCL registry.
    """
    def __init__(self,old_cp,instances,base_ticket=1):
        from cross_route_memory import Model,Registry
        from role_binder_program import xcl_loader
        self.base=old_definition(old_cp);self.old_cp=old_cp
        # Public law only for existing XCL event geometry; actual
        # raw reserve law is supplied by the real old reader below.
        self.X=Model(self.base.public.wire(),instances,base_ticket,Registry(xcl_loader))
    def wire(self):
        z=self.X.wire();h=b'XCL1'+blob(self.X.old_cp)
        if not self.X.I:return self.old_cp
        if not z.startswith(h):raise AssertionError('actual XCL structural prefix')
        return b'XCO1'+blob(self.old_cp)+blob(z[len(h):])
    @classmethod
    def read(cls,w):
        from cross_route_memory import Model,Registry
        from role_binder_program import xcl_loader
        R=Code(w)
        if R.raw(4)!=b'XCO1':raise ValueError('actual generic shared effect CP')
        old=R.blob();d=old_definition(old);z=R.blob()
        X=Model.read(b'XCL1'+blob(d.public.wire())+z,Registry(xcl_loader));Q=cls(old,X.I,X.b)
        finish(R,Q.wire());return Q
    def reader(self,resources=None):return CrossOnline(self,resources)

class CrossOnline:
    def __init__(self,M,R):
        self.M=M;self.old=M.base.reader(R);self.exact=self.old.exact;self.P=M.X.parameters();self.reset()
    def get(self,k):
        from dynamic_edit_compiler import ABSENT
        return self.P.get(k,ABSENT)
    def reset(self):
        from cross_route_memory import Mutable,start_all
        self.old.reset();self.D={};self.failed=True;A=Mutable(self.D);start_all(A,self.get);A.commit();self.failed=False
    def heads(self,A):
        from cross_route_memory import heads
        if self.failed:raise RuntimeError('reader invalid after refusal; reset/replay')
        # Existing CoverEngine.native_offer receives base only for
        # continuous STOP check; typed readout sees prefix/state/
        # explicit parameters, not B. This exact proper sentinel
        # is used ONLY for that check; actual reserve probabilities
        # always come from the real old reader, never the sentinel.
        B=Law(lambda c:F(1,256)if c<256 else F(0),positive=True)
        return heads(A,self.get,self.old.prefix(),B)
    def law(self):
        from cross_route_memory import Mutable
        b,H,z=self.heads(Mutable(self.D));V=self.old.weights();P=[]
        for y,(l,h)in enumerate(V):
            a=sum((w*q.prob(y)for w,q in H),F(0));P.append(((b*l+a)/z,(b*h+a)/z))
        P.append((F(0),F(0)));return tuple(x[0]for x in P)if self.exact else tuple(P)
    def greedy(self):
        A=self.law()[:256];return min(range(256),key=lambda i:(-A[i],i))if self.exact else exact_map(A)
    def observe_ratio(self,y):
        from cross_route_memory import Mutable,advance_all
        index(y,256);A=Mutable(self.D);b,H,z=self.heads(A);e=self.old.event(y)
        a=sum((w*q.prob(y)for w,q in H),F(0))
        try:
            l,h=self.old.observe(y);q=((b*l+a)/z,(b*h+a)/z);r=((b+a/h)/z,(b+a/l)/z)
            advance_all(A,self.get,e);A.commit();return q,r
        except BaseException:self.failed=True;raise
    def observe(self,y):
        q,r=self.observe_ratio(y);return q[0]if self.exact else q
    def close(self):self.old.close()
