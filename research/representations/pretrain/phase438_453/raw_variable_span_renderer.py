"""Proper variable-length raw span renderer over actual prior fields.

No parser, answer labels, semantic offsets or target-derived read
addresses. The owner writes each actual observed raw field once with
finite typed causal position values from its learned raw state program.
A query is the actual learned current finite value (e.g. a read-loop
result) before the target field. All donor bytes and annotations precede
that field; source-only target matching does not choose runtime starts.

Two explicit proper baseline geometries: (0) nonempty substring
occurrence (start weight remaining length, uniform end); (1) actual
uniform start INCLUDING field-end, then current-phase geometric STOP
before each byte and forced STOP at field end. The shared finite
start score multiplies the actual baseline start measure. Optional
learned local state tilts stop/continue at each declared decision.
No unpriced target-conditioned span selection.
Everything is a finite stopped raw word law, mixed with the actual
proper old whole-field law by explicit positive reserve.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from causal_native_package import Reader as Code,u,blob,finish,index
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from raw_finite_operations import STOP,nat,dims,values,extent,flat,unflat,vec,readvec,Op,MatchOp

BYTE=256
def _op(o):
    if type(o)not in(Op,MatchOp):raise ValueError("actual shared finite span operation")
    return bytes((int(type(o)is MatchOp),))+o.wire()
def _readop(R):return (Op,MatchOp)[index(R.raw(1)[0],2)].read(R)
def _phase(K,P):
    if type(P)is not tuple or any(not nat(j)or j>=K for j in P)or tuple(sorted(set(P)))!=P:raise ValueError("actual declared raw field phases")
    return P
def _limb(L,z):
    if L.bits is not None and (z.numerator.bit_length()>L.bits or z.denominator.bit_length()>L.bits):raise Refused("actual exact span rational limb cap")
    return z
def _int(L,z):
    if L.bits is not None and z.bit_length()>L.bits:raise Refused("actual positive span integer limb cap")
    return z
def _add(L,a,b):L.charge();return _int(L,a+b)
def _mul(L,a,b):
    L.charge()
    if L.bits is not None and a and b and a.bit_length()+b.bit_length()-1>L.bits:raise Refused("actual positive span integer product cap")
    return _int(L,a*b)

@dataclass(frozen=True)
class Policy:
    K:int
    query:tuple
    port:tuple
    donors:tuple
    predict:tuple
    start:object
    reserve:int=1
    ticket:int=1
    init:object=None
    step:object=None
    hazards:object=None # actual phase geometric STOP; None uniform endpoint
    def __post_init__(self):
        if not nat(self.K)or not self.K or not nat(self.reserve)or not self.reserve or not nat(self.ticket):raise ValueError("actual stopped raw span mixture")
        if self.hazards is not None and(type(self.hazards)is not tuple or len(self.hazards)!=self.K or any(not isinstance(h,F)or not 0<h<1 for h in self.hazards)):raise ValueError("actual positive phase geometric span hazard")
        dims(self.query);dims(self.port);_phase(self.K,self.donors);_phase(self.K,self.predict)
        if type(self.start)not in(Op,MatchOp)or self.start.ins!=self.query+self.port or len(self.start.outs)!=1:raise ValueError("actual learned span start weight")
        if(self.init is None)!=(self.step is None):raise ValueError("actual optional finite span continuation controller")
        if self.init is not None:
            if type(self.init)not in(Op,MatchOp)or type(self.step)not in(Op,MatchOp)or self.init.ins!=self.query+self.port:raise ValueError("actual learned span controller state")
            Z=self.init.outs
            if self.step.ins!=self.query+self.port+Z+self.port+(BYTE,)or self.step.outs[:-2]!=Z or len(self.step.outs)!=len(Z)+2:raise ValueError("actual learned span stop/continue controller")
    @property
    def state(self):return ()if self.init is None else self.init.outs
    def count(self,n):return n+int(self.hazards is not None)
    def factor(self,n,i):return 1 if self.hazards is not None else n-i
    def total(self,n):return n+1 if self.hazards is not None else n*(n+1)//2
    def wire(self):
        z=(b"RSV1"if self.hazards is None else b"RSV2")+u(self.K)+vec(self.query)+vec(self.port)+vec(self.donors)+vec(self.predict)+_op(self.start)+u(self.reserve)+u(self.ticket)+bytes((self.step is not None,))
        if self.step is not None:z+=_op(self.init)+_op(self.step)
        if self.hazards is not None:z+=b"".join(u(h.numerator)+u(h.denominator)for h in self.hazards)
        return z
    @classmethod
    def read(cls,w):
        R=Code(w)
        tag=R.raw(4)
        if tag not in(b"RSV1",b"RSV2"):raise ValueError("actual paid raw span operation")
        K=R.uint();Q,P,D,T=readvec(R),readvec(R),readvec(R),readvec(R);S=_readop(R);a,b=R.uint(),R.uint();f=R.raw(1)[0]
        if f not in(0,1):raise ValueError("actual span continuation flag")
        I,J=(_readop(R),_readop(R))if f else(None,None);H=tuple(F(R.uint(),R.uint())for _ in range(K))if tag==b"RSV2"else None
        M=cls(K,Q,P,D,T,S,a,b,I,J,H);finish(R,M.wire());return M
    @classmethod
    def uniform(cls,K,query,port,donors,predict,*,reserve=1,ticket=1):
        return cls(K,query,port,donors,predict,Op.constant(query+port,(2,),(1,)),reserve,ticket)
    @classmethod
    def geometric(cls,K,query,port,donors,predict,hazards,*,reserve=1,ticket=1):
        return cls(K,query,port,donors,predict,Op.constant(query+port,(2,),(1,)),reserve,ticket,None,None,tuple(map(F,hazards)))


@dataclass(frozen=True)
class PortTape:
    """Actual compact mixed-radix position code, contiguous bitstream.
    Zero bits when the entire finite type has one value. The raw
    owner never needs to retain a second tuple for each donor byte."""
    types:tuple
    n:int
    data:bytes
    @property
    def bits(self):return (extent(self.types)-1).bit_length()
    def __post_init__(self):
        dims(self.types)
        if not nat(self.n)or type(self.data)is not bytes or len(self.data)!=(self.n*self.bits+7)//8:raise ValueError("actual packed finite span port tape")
        if self.data and self.n*self.bits%8 and self.data[-1]>>(self.n*self.bits%8):raise ValueError("actual canonical packed port padding")
    def get(self,i):
        if not nat(i)or i>=self.n:raise ValueError("actual donor byte position")
        b=self.bits
        if not b:return unflat(self.types,0)
        p=i*b;j,r=divmod(p,8);k=(r+b+7)//8
        return unflat(self.types,(int.from_bytes(self.data[j:j+k],"little")>>r)&((1<<b)-1))
    def __iter__(self):
        for i in range(self.n):yield self.get(i)
    @classmethod
    def build(cls,T,n,ports,L,observe=None):
        b=(extent(T)-1).bit_length();D=bytearray();buf=used=0
        if not b and ports is None:
            z=unflat(T,0)
            if observe is not None:
                for i in range(n):L.charge();observe(i,z)
            return cls(T,n,b"")
        if ports is None:raise ValueError("actual nontrivial finite byte-aligned port source")
        I=iter(ports)
        for i in range(n):
            L.charge()
            try:v=next(I)
            except StopIteration:raise ValueError("actual complete byte-aligned port source")from None
            k=flat(T,v)
            if observe is not None:observe(i,v)
            buf|=k<<used;used+=b
            while used>=8:D.append(buf&255);buf>>=8;used-=8
        try:next(I)
        except StopIteration:pass
        else:raise ValueError("actual excess donor port values")
        if used:D.append(buf)
        return cls(T,n,bytes(D))

@dataclass(frozen=True)
class Field:
    phase:int
    raw:bytes
    ports:PortTape # actual packed typed causal value per byte
    hist:object=None # optional complete remaining-length measure

class Bank:
    """Actual chronological raw memory within public K-field reset.
    No future target, no gold spans. Actual owner writes observed
    complete field and per-byte learned finite causal ports.
    """
    def __init__(self,P,L,*,hist=False,owner_certified=False):
        if owner_certified is not True or not isinstance(P,Policy)or type(hist)is not bool:raise ValueError("actual causal raw span owner")
        self.P=P;self.L=L;self.hist=hist;self.H=Arena(L);self.fields=[];self.phase=0;self.revision=0;self.live=None;self.valid=True
    def close(self):
        if self.live is not None:self.live.close()
        self.valid=False;self.fields.clear();self.H.close()
    def prepare(self,q,*,mode="auto"):
        if not self.valid or self.live is not None:raise ValueError("actual unique pretarget span plan")
        P=Plan(self,values(self.P.query,q),mode=mode);self.live=P;return P
    def commit(self,raw,ports=None):
        if not self.valid or self.live is not None or type(raw)is not bytes:raise ValueError("actual completed raw field after closing prediction plan")
        j=self.phase;P=self.P
        try:
            if j in P.donors:
                bits=(extent(P.port)-1).bit_length();n=len(raw);m=P.count(n);self.H.add(4+n+(m*bits+7)//8)
                D={}
                def mark(k,v):
                    if v not in D:self.H.add(2+len(v))
                    D[v]=_add(self.L,D.get(v,0),P.factor(n,k))
                if not bits and ports is None and self.hist:
                    if m:
                        v=unflat(P.port,0);self.H.add(2+len(v));D[v]=_int(self.L,P.total(n))
                    T=PortTape.build(P.port,m,None,self.L)
                else:T=PortTape.build(P.port,m,ports,self.L,mark if self.hist else None)
                self.fields.append(Field(j,raw,T,tuple(sorted(D.items()))if self.hist else None))
            elif ports is not None:raise ValueError("actual nonretained field has no stored port tape")
            self.phase=(j+1)%P.K;self.revision+=1
            if not self.phase:self.fields.clear();self.H.close()
        except BaseException:self.close();raise
    def state_wire(self):
        """Complete span-bank state at actual field boundary. The
        old raw owner and recurrent state are separate, no hidden
        midfield frozen posterior. Histogram is derived, not a second
        physical state. Real frame boundary is canonical empty state.
        """
        if not self.valid or self.live is not None:raise ValueError("actual frozen-free raw span boundary")
        return b"RVS1"+u(self.phase)+u(len(self.fields))+b"".join(u(f.phase)+blob(f.raw)+blob(f.ports.data)for f in self.fields)
    @classmethod
    def restore(cls,P,w,L,*,hist=False,owner_certified=False):
        if owner_certified is not True:raise ValueError("actual owner-generated raw span state")
        R=Code(w)
        if R.raw(4)!=b"RVS1":raise ValueError("actual portable raw span bank")
        phase=R.uint()
        if phase>=P.K:raise ValueError("actual raw frame field boundary")
        rows=tuple((R.uint(),R.blob(),R.blob())for _ in range(R.uint()))
        if tuple(j for j,_,_ in rows)!=tuple(j for j in P.donors if j<phase):raise ValueError("actual complete prior retained fields")
        B=cls(P,L,hist=hist,owner_certified=True)
        try:
            D={j:(raw,T)for j,raw,T in rows}
            for j in range(phase):
                if j in D:
                    raw,T=D[j];A=PortTape(P.port,P.count(len(raw)),T)
                    B.commit(raw,None if not A.bits else iter(A))
                else:B.commit(b"")
            finish(R,B.state_wire());return B
        except BaseException:B.close();raise
    def receipt(self):
        if not self.valid:raise ValueError("actual live span memory")
        return dict(phase=self.phase,fields=len(self.fields),bytes=sum(len(f.raw)for f in self.fields),ports=sum(f.ports.n for f in self.fields),port_bytes=sum(len(f.ports.data)for f in self.fields),named=self.L.receipt(),scope="actual transient causal raw span bank; full old owner and learned state separate")

class Plan:
    """Pure frozen prior raw-span component; no target is needed to
    compute denominator. Direct raw scan and exact per-field histogram
    are same-law alternatives. Complete prefix/target mass may be
    obtained without enumerating all O(n²) possible substrings.
    """
    def __init__(self,B,q,*,mode="auto"):
        if mode not in("auto","direct","hist"):raise ValueError("actual span denominator route")
        self.B=B;self.P=B.P;self.L=B.L;self.q=q;self.hazard=None if self.P.hazards is None else self.P.hazards[B.phase];self.revision=B.revision;self.valid=True;self.Z=0;self.groups=0;self.positions=0;self.matches=0
        self.fields=tuple(B.fields)if B.phase in self.P.predict and self.P.ticket else()
        self._constant=None
        S=self.P.start
        # Input-independent of source port if actual coordinate-only
        # fallback reads only query (or a constant), no exceptions.
        if type(S)is Op and not S.rows:
            if S.coords is None:self._constant=S.default[0]
            elif not S.coords[0].kind:self._constant=S.coords[0].ref
            elif S.coords[0].ref<len(q):self._constant=q[S.coords[0].ref]
        self.mode=mode
        if mode=="hist"and any(f.hist is None for f in self.fields):raise ValueError("actual available complete span histogram")
        for f in self.fields:
            n=len(f.raw);m=self.P.count(n);self.positions+=m
            if self._constant is not None and mode=="auto":
                self.Z=_add(self.L,self.Z,_mul(self.L,self._constant,self.P.total(n)));continue
            use_hist=f.hist is not None and(mode=="hist"or mode=="auto"and len(f.hist)<m)
            if use_hist:
                for v,a in f.hist:self.groups+=1;self.Z=_add(self.L,self.Z,_mul(self.L,a,self.weight(v)))
            else:
                for i,v in enumerate(f.ports):self.Z=_add(self.L,self.Z,_mul(self.L,self.P.factor(n,i),self.weight(v)))
        a,b=self.P.reserve,self.P.ticket;self.old=F(a,a+b)if self.Z else F(1)
    def _check(self):
        if not self.valid or not self.B.valid or self.B.revision!=self.revision or self.B.live is not self:raise ValueError("actual immutable pretarget span plan")
    def close(self):
        if not self.valid:return
        self.valid=False
        if self.B.live is self:self.B.live=None
        self.fields=()
    def __enter__(self):self._check();return self
    def __exit__(self,*e):self.close()
    def weight(self,v):
        self.L.charge();return self.P.start.apply(self.q+v)[0]if self._constant is None else self._constant
    def _stops(self,f,i,m,complete):
        """Conditional surviving prefix/exact stopped probability of
        the actual matching raw donor at i. No target enters the
        local policy: its inputs are actual prior donor annotations,
        raw donor bytes and finite local controller state.
        """
        P=self.P;L=self.L;n=len(f.raw);length=n-i
        if P.step is None:return F(1,length)if complete else F(length-m+1,length)
        L.charge();v=f.ports.get(i);z=P.init.apply(self.q+v);a=F(1)
        # Before the last matched byte, survival is required. On a
        # nonstopped prefix the final continuation is integrated once.
        steps=m if complete else m-1
        for k in range(steps):
            j=i+k;remaining=n-j-1;L.charge();R=P.step.apply(self.q+v+z+f.ports.get(j)+(f.raw[j],));z=R[:-2];s,c=R[-2:]
            if not(s or c):s=c=1 # explicit uniform-end fallback row
            if not remaining:p=F(1)
            else:p=F(s,_add(L,s,_mul(L,c,remaining)))
            a=_limb(L,a*(p if complete and k+1==m else 1-p))
            if not a:break
        return a
    def _geometric_stops(self,f,i,m,complete):
        P=self.P;L=self.L;n=len(f.raw);h=self.hazard
        if P.step is None:return _limb(L,(1-h)**m*(h if complete and i+m<n else 1))
        v=f.ports.get(i);L.charge();z=P.init.apply(self.q+v);a=F(1)
        for k in range(m+int(complete)):
            j=i+k
            if j==n:p=F(1) # actual forced STOP, no unobserved donor byte
            else:
                L.charge();R=P.step.apply(self.q+v+z+f.ports.get(j)+(f.raw[j],));z=R[:-2];s,c=R[-2:]
                if not(s or c):s=c=1
                x=_mul(L,s,h.numerator);y=_mul(L,c,h.denominator-h.numerator);p=F(x,_add(L,x,y))
            a=_limb(L,a*(p if complete and k==m else 1-p))
            if not a:break
        return a
    def _hits(self,f,w):
        if not w:
            if self.hazard is not None:
                for i in range(len(f.raw)+1):self.L.charge();self.matches+=1;yield i
            return
        i=0
        while True:
            self.L.charge();j=f.raw.find(w,i)
            if j<0:return
            self.matches+=1;yield j;i=j+1 # overlapping occurrences
    def copy_mass(self,prefix):
        self._check();p=tuple(prefix)
        if any(not nat(y)or y>STOP for y in p):raise ValueError("actual raw span word prefix")
        if not self.Z:return F(0)
        if not p:return F(1)
        complete=p[-1]==STOP
        if STOP in p[:-1]:return F(0)
        w=bytes(p[:-1]if complete else p);m=len(w)
        if not m and self.hazard is None:return F(0) # nonempty geometry only
        if self.hazard is not None and self.P.step is None:
            a=b=0
            for f in self.fields:
                for i in self._hits(f,w):
                    v=self.weight(f.ports.get(i))
                    if complete and i+m<len(f.raw):a=_add(self.L,a,v)
                    else:b=_add(self.L,b,v)
            return _limb(self.L,(1-self.hazard)**m*(a*self.hazard+b)/self.Z)
        if self.P.step is None:
            # Exact cancellation of L_i in uniform end distribution.
            h=0
            for f in self.fields:
                n=len(f.raw)
                for i in self._hits(f,w):
                    k=1 if complete else n-i-m+1;h=_add(self.L,h,_mul(self.L,k,self.weight(f.ports.get(i))))
            return F(h,self.Z)
        h=F(0);stop=self._geometric_stops if self.hazard is not None else self._stops
        for f in self.fields:
            n=len(f.raw)
            for i in self._hits(f,w):
                a=_mul(self.L,self.P.factor(n,i),self.weight(f.ports.get(i)))
                if a:h=_limb(self.L,h+a*stop(f,i,m,complete))
        return _limb(self.L,h/self.Z)
    def mass(self,prefix):return _limb(self.L,(1-self.old)*self.copy_mass(prefix))
    def ratio(self,w,old_target):
        if type(w)is not bytes:raise ValueError("actual complete observed raw field")
        lo,hi=map(F,old_target)
        if not 0<lo<=hi<=1:raise ValueError("actual positive old whole-field interval")
        h=self.mass((*w,STOP));return _limb(self.L,self.old+h/hi),_limb(self.L,self.old+h/lo)
    def conditional(self,y,prefix,old_prefix,old_symbol):
        """Exact byte/STOP conditional of this frozen finite span
        specialist mixed with the actual proper old stopped law.
        The outer Reader advances its actual old shadow ONCE.
        """
        self._check()
        if not nat(y)or y>STOP:raise ValueError("actual raw target symbol")
        p=tuple(prefix);a,b=F(old_prefix),F(old_symbol)
        if STOP in p or not 0<a<=1 or not 0<b<=1:raise ValueError("actual live old raw prefix law")
        return _limb(self.L,(self.old*a*b+self.mass((*p,y)))/(self.old*a+self.mass(p)))
    def uniform_geometry(self,w):
        """Source learning coefficients for shared start weights with
        uniform end: exposure A_v=sum all unmatched+matched remaining
        lengths, target H_v=count every actual overlapping start
        rendering raw observed w. No gold start/end offset. Caller
        groups actual state classes after any exact merge."""
        self._check()
        if self.P.step is not None or self.hazard is not None or type(w)is not bytes:raise ValueError("actual uniform-end source coefficient panel")
        A={};H={}
        for f in self.fields:
            if f.hist is not None:
                for v,n in f.hist:A[v]=_add(self.L,A.get(v,0),n)
            else:
                for i,v in enumerate(f.ports):A[v]=_add(self.L,A.get(v,0),len(f.raw)-i)
            if w:
                for i in self._hits(f,w):
                    v=f.ports.get(i);H[v]=_add(self.L,H.get(v,0),1)
        return tuple(sorted(A.items())),tuple(sorted(H.items()))

    def geometric_geometry(self,w):
        """Actual Phase430-style uniform START+old phase hazard
        coefficient panel. For any shared start score a_v, the exact
        complete copy mass is (1-h)^len(w)*(h Σa Hn+Σa Ht)/Σa A.
        A counts ALL prior starts including end; Hn/Ht count actual
        complete raw matches ending nonterminal/terminal. No gold
        offsets. Same finite state quotient aggregates all three.
        """
        self._check()
        if self.hazard is None or self.P.step is not None or type(w)is not bytes:raise ValueError("actual geometric-start source coefficient panel")
        A={};H={};T={}
        for f in self.fields:
            if f.hist is not None:
                for v,n in f.hist:A[v]=_add(self.L,A.get(v,0),n)
            else:
                for v in f.ports:A[v]=_add(self.L,A.get(v,0),1)
            for i in self._hits(f,w):
                v=f.ports.get(i);D=T if i+len(w)==len(f.raw)else H;D[v]=_add(self.L,D.get(v,0),1)
        return tuple(sorted(A.items())),tuple(sorted(H.items())),tuple(sorted(T.items())),len(w),self.hazard

