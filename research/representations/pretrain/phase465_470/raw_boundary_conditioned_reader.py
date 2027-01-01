"""Actual RBC1 conditional raw endpoint branch in full RNS5 owner.

Physical code RBC1: start predicate port, end predicate port, rational
portion of the ORIGINAL RAW donor branch. Other old/segment/query
branches and actual state updates unchanged. If exact conditioned
normalizer is zero, retain original raw branch exactly. Resource
refusal is NOT semantic empty support.

One old observe remains in existing outer SpanReader/MultiSpan.
RawUnion is a finite donor-only cursor (no old shadow).
"""
from dataclasses import dataclass
from fractions import Fraction as F
from raw_substring_donor import Exact,Arena,Refused,STOP,nat,cells
from raw_interval_endpoint import rational
from raw_conditioned_endpoint import rhv_machine,provider,boundaries
from raw_interval_renderer import Component,Plan
from raw_prefix_hazard import Hazard as DecodedHazard
from phase453_natural_segment_reader import NaturalSegmentOnline,MultiSpan
from phase416_raw_gate_reader import KReader
from raw_fragment_query_reader import Frame
from causal_native_package import Reader as Wire,blob,finish
from recovered_source_base import u

PORT_MAX=515+257*256+256
def port(code,raw,i):
    """Actual Phase461 port code: wildcard, preceding/following raw
    byte (boundary sentinel256), or conjunction of both."""
    if not nat(code)or code>PORT_MAX or type(raw)is not bytes or not nat(i)or i>len(raw):raise ValueError("actual raw boundary predicate")
    if not code:return True
    a=raw[i-1]if i else STOP;b=raw[i]if i<len(raw)else STOP
    if code<258:return a==code-1
    if code<515:return b==code-258
    x,y=divmod(code-515,257);return a==x and b==y

@dataclass(frozen=True)
class Cut:
    start:int
    end:int
    gate:F
    def __post_init__(self):
        if not nat(self.start)or self.start>PORT_MAX or not nat(self.end)or self.end>PORT_MAX:
            raise ValueError("actual RBC1 predicate rows")
        z=rational(self.gate)
        if not 0<z<=1:raise ValueError("actual positive raw replacement portion")
        object.__setattr__(self,"gate",z)
    def wire(self):return b"RBC1"+u(self.start)+u(self.end)+u(self.gate.numerator)+u(self.gate.denominator)
    @classmethod
    def read(cls,z):
        R=Wire(z)
        if R.raw(4)!=b"RBC1":raise ValueError("actual paid RBC1 code")
        x=cls(R.uint(),R.uint(),F(R.uint(),R.uint()));finish(R,x.wire());return x


@dataclass(frozen=True)
class CutMixture:
    """Canonical primitive positive RBC2 raw mixture tickets.
    (0,0) is exact original RAW, not an additional old PPM branch."""
    rows:tuple
    def __post_init__(self):
        from math import gcd
        if type(self.rows)is not tuple or not self.rows:raise ValueError("actual complete RBC2 row mixture")
        last=None;d=0
        for q in self.rows:
            if type(q)is not tuple or len(q)!=3:raise ValueError("actual RBC2 row")
            a,b,w=q
            if not nat(a)or a>PORT_MAX or not nat(b)or b>PORT_MAX or not nat(w)or not w or last is not None and (a,b)<=last:
                raise ValueError("actual sorted distinct positive RBC2 row")
            last=a,b;d=gcd(d,w)
        if d!=1:raise ValueError("actual primitive RBC2 integer ticket ray")
    def wire(self):
        return b"RBC2"+u(len(self.rows))+b"".join(u(a)+u(b)+u(w)for a,b,w in self.rows)
    @classmethod
    def read(cls,z):
        R=Wire(z)
        if R.raw(4)!=b"RBC2":raise ValueError("actual RBC2 code")
        x=cls(tuple((R.uint(),R.uint(),R.uint())for _ in range(R.uint())));finish(R,x.wire());return x
    def rates(self):
        z=sum(w for a,b,w in self.rows)
        return tuple((a,b,F(w,z))for a,b,w in self.rows)

def read_cut(z):
    if z[:4]==b"RBC1":return Cut.read(z)
    if z[:4]==b"RBC2":return CutMixture.read(z)
    raise ValueError("actual paid raw boundary model")

def cut_rates(C):
    if type(C)is Cut:
        if (C.start,C.end)==(0,0):return ((0,0,F(1)),)
        R=((C.start,C.end,C.gate),)
        return ((0,0,1-C.gate),)+R if C.gate<1 else R
    if type(C)is CutMixture:return C.rates()
    raise ValueError("actual decoded boundary model")

@dataclass(frozen=True)
class Pick:
    owner:object
    revision:int
    y:int
    prob:F
    mass:F
    child:object
    switch:bool

class ConditionedBranch:
    """Normalized endpoint-only cursor compatible with actual raw
    Dynamic/SpanReader ABI. Optional child lease refusal migrates
    current observed prefix to exact direct renderer, no redraw."""
    def __init__(self,P,resources,*,mode="cursor",fallback=False,owner_certified=False):
        if owner_certified is not True or type(resources)is not tuple or mode not in("cursor","direct")or type(fallback)is not bool or not P.Z:
            raise ValueError("actual positive immutable conditioned provider")
        self.P=P;self.L=P.L;self.A=P.A;self.resources=resources;self.mode=mode;self.fallback=fallback
        self.H=Arena(P.L);self.Q=Arena(P.L);self.B=Arena(P.L);self.p=b"";self.mass=F(1);self.C=None;self.pending=None;self.cache=None;self.rev=0;self.live=True
        try:
            if mode=="cursor":
                try:self.C=P.cursor()
                except Refused:
                    if not fallback:raise
                    self.mode="direct"
        except BaseException:self.close();raise
    def check(self):
        self.P.check()
        if not self.live:raise ValueError("actual live conditioned raw branch")
    def _clear(self):
        if self.pending is not None and self.pending.child is not None:self.pending.child.close()
        self.pending=None;self.Q.close()
    def _row(self):
        self.check()
        if self.cache is None:
            t,R=self.C.row()if self.C is not None else self.P.row(self.p)
            if t+sum(v for y,v in R)!=self.mass:raise AssertionError("actual conditioned absolute prefix mass")
            V=t,dict(R)
            try:self.B.add(2+cells(t)+sum(2+cells(v)for y,v in R))
            except Refused:return V
            self.cache=V
        return self.cache
    def prepare(self,y):
        self.check()
        if not nat(y)or y>STOP:raise ValueError("actual raw byte+STOP")
        if self.pending is not None and self.pending.y==y:return self.pending
        self._clear();t,R=self._row();m=t if y==STOP else R.get(y,F(0));q=self.A.div(m,self.mass);C=None;switch=False
        try:
            if m and y!=STOP:
                self.Q.add(1) # actual retained raw byte for direct fallback
                if self.C is not None:
                    try:C=self.C.advance(y)
                    except Refused:
                        if not self.fallback:raise
                        switch=True
                    if C is not None and C.mass!=m:raise AssertionError("actual child prefix mass")
            self.pending=Pick(self,self.rev,y,q,m,C,switch);return self.pending
        except BaseException:
            if C is not None:C.close()
            self._clear();raise
    def probability(self,y):return self.prepare(y).prob
    def law(self):
        self.check();self._clear();t,R=self._row();Q=tuple(self.A.div(t if y==STOP else R.get(y,F(0)),self.mass)for y in range(257))
        if sum(Q)!=1:raise AssertionError("actual normalized conditioned donor")
        return Q
    def commit(self,y,P=None):
        self.check();P=self.prepare(y)if P is None else P
        if type(P)is not Pick or P is not self.pending or P.owner is not self or P.revision!=self.rev or P.y!=y:
            raise ValueError("actual same conditioned prefix observation")
        if y==STOP or not P.mass:self.close();return P.prob
        try:
            if self.C is not None:self.C.close()
            self.C=P.child;self.mode="direct"if P.switch else self.mode
            self.pending=None;self.H.n+=self.Q.n;self.Q.n=0;self.p+=bytes((y,));self.mass=P.mass;self.rev+=1;self.cache=None;self.B.close()
            return P.prob
        except BaseException:self.close();raise
    def close(self):
        if not self.live:return
        self.live=False;self._clear()
        if self.C is not None:self.C.close();self.C=None
        self.cache=None;self.p=b"";self.H.close();self.B.close()
        for x in self.resources:x.close()
        self.resources=()

@dataclass(frozen=True)
class UnionPick:
    owner:object
    revision:int
    y:int
    prob:F
    stages:tuple
    weights:tuple

class RawMixture:
    """Actual proper finite mixture of original raw and conditioned
    raw laws. One retained subbranch posterior, no old shadow.
    Shared resources close after every owned subcomponent."""
    def __init__(self,L,C,W,resources=(),*,owner_certified=False):
        if owner_certified is not True or type(C)is not tuple or not C or type(W)is not tuple or len(C)!=len(W)or type(resources)is not tuple:
            raise ValueError("actual complete raw subbranch mixture")
        self.L=L;self.A=A=Exact(L);self.w=tuple(A.f(rational(w))for w in W)
        if sum(self.w)!=1:raise ValueError("actual normalized raw subbranch weights")
        if any(w and c is None for w,c in zip(self.w,C)):raise ValueError("actual positive available raw branch")
        self.C=list(C);self.resources=resources;self.live=True;self.rev=0;self.pending=None;self.H=Arena(L);self.Q=Arena(L)
        self.wcells=sum(cells(w)for w in self.w);self.H.add(len(C)+self.wcells)
    def check(self):
        if not self.live:raise ValueError("actual live raw donor union")
    def prepare(self,y):
        self.check()
        if not nat(y)or y>STOP:raise ValueError("actual raw symbol")
        if self.pending is not None and self.pending.y==y:return self.pending
        self.pending=None;self.Q.close();A=self.A;R=[];W=[];z=F(0)
        for w,C in zip(self.w,self.C):
            P=None if C is None or not w else C.prepare(y);v=A.mul(w,P.prob)if P is not None else F(0);R.append(P);W.append(v);z=A.add(z,v)
        W=tuple(A.div(v,z)for v in W)if z else (F(0),)*len(W)
        self.Q.add(2+len(R)+cells(z)+sum(cells(v)for v in W));self.pending=UnionPick(self,self.rev,y,z,tuple(R),W);return self.pending
    def probability(self,y):return self.prepare(y).prob
    def law(self):
        self.check();self.pending=None;self.Q.close();A=self.A;R=[F(0)]*257
        for w,C in zip(self.w,self.C):
            if C is None or not w:continue
            Q=C.law()
            if len(Q)!=257 or sum(Q)!=1:raise ValueError("actual proper raw subcomponent")
            for y,q in enumerate(Q):
                if q:R[y]=A.add(R[y],A.mul(w,q))
        if sum(R)!=1:raise AssertionError("actual normalized raw donor union")
        return tuple(R)
    def commit(self,y,P=None):
        self.check();P=self.prepare(y)if P is None else P
        if type(P)is not UnionPick or P is not self.pending or P.owner is not self or P.revision!=self.rev or P.y!=y:
            raise ValueError("actual same prepared raw mixture observation")
        try:
            for i,(C,Q,w)in enumerate(zip(self.C,P.stages,P.weights)):
                if C is None:continue
                if w and C.commit(y,Q)!=Q.prob:raise ArithmeticError("actual raw subbranch parity")
                if y==STOP or not w:C.close();self.C[i]=None
            n=sum(cells(v)for v in P.weights)
            self.H.drop(self.wcells);self.Q.drop(self.Q.n-n);self.H.n+=self.Q.n;self.Q.n=0;self.wcells=n
            self.w=P.weights;self.pending=None;self.rev+=1
            if y==STOP or not P.prob:self.close()
            return P.prob
        except BaseException:self.close();raise
    def close(self):
        if not self.live:return
        self.live=False;self.pending=None
        for C in self.C:
            if C is not None:C.close()
        self.C=[];self.H.close();self.Q.close()
        for x in self.resources:x.close()
        self.resources=()

class RawUnion(RawMixture):
    """Historical two-component same-law convenience."""
    def __init__(self,L,old,new,gate,*,owner_certified=False):
        g=rational(gate)
        if not 0<g<=1:raise ValueError("actual positive replacement rate")
        super().__init__(L,(old,new),(1-g,g),owner_certified=owner_certified)

def conditioned_plan(L,fields,U,A,H,cut,*,route="backward",fallback=False,machine=None,owner_certified=False):
    """Actual complete prior fields and actual normalized old raw
    start overlay U + sparse A[(field,start)]. No target info.
    Returns exact Plan plus owned resources in close order."""
    if owner_certified is not True or type(fields)is not tuple or any(type(w)is not bytes for w in fields)or type(cut)is not Cut:
        raise ValueError("actual prior raw pointer/conditional gates")
    if type(A)is not dict or rational(U)<0:raise ValueError("actual old start overlay")
    for k,w in A.items():
        if type(k)is not tuple or len(k)!=2 or not nat(k[0])or k[0]>=len(fields)or not nat(k[1])or k[1]>len(fields[k[0]])or not rational(w)>0:
            raise ValueError("actual positive old start overlay entry")
    owned=machine is None;M=rhv_machine(L,H,owner_certified=True)if owned else machine
    M.check()
    if M.L is not L or M.rhv_wire!=H.wire()or M.rhv_default!=H.default:raise ValueError("actual same compiled hazard owner")
    P=None;V=[];Z=F(0)
    try:
        for f,w in enumerate(fields):
            old=tuple(F(U)+F(A.get((f,i),0))for i in range(len(w)+1));Z+=sum(old)
            a,b=boundaries(w,old,lambda s,i:int(port(cut.start,s,i)),lambda s,i:int(port(cut.end,s,i)),owner_certified=True)
            q=provider(L,w,M,a,b,mode=route,fallback=fallback,owner_certified=True);V.append(q)
        if Z!=1:raise ValueError("actual normalized old start overlay")
        P=Plan(L,tuple(Component(None,f,q)for f,q in enumerate(V)),owner_certified=True)
        if not 0<=P.Z<=1:raise AssertionError("actual old raw conditioning event probability")
        return P,(P,*V,M)if owned else (P,*V)
    except BaseException:
        if P is not None:P.close()
        for q in V:q.close()
        if owned:M.close()
        raise

class NaturalBoundaryOnline(NaturalSegmentOnline):
    """Only original raw response branch changed; exact existing
    NaturalSegmentOnline source/query/segment and observed writes."""
    def __init__(self,P,g,sc,h,rawptr,seg,segptr,rbc,limits,*,route="backward",cursor="cursor",fallback=False):
        self.cut=read_cut(rbc);self.rbccp=rbc;self.boundary_route=route;self.boundary_cursor=cursor;self.boundary_fallback=fallback
        super().__init__(P,g,sc,h,rawptr,seg,segptr,limits)
    def _start(self):
        super()._start()
        j=self.P.phase
        if self.span is None or not self.rates.get(j,F(0))or not self.prior:return
        old=self.span.raw if type(self.span)is MultiSpan else self.span.C
        if old is None:raise AssertionError("actual original raw donor launch")
        H=DecodedHazard(self.hw,self.P.M.h[j]);M=None;C=[];W=[];base=F(0)
        try:
            for a,b,w in cut_rates(self.cut):
                if (a,b)==(0,0):base+=w;continue
                if M is None:M=rhv_machine(self.limits,H,owner_certified=True)
                P,R=conditioned_plan(self.limits,tuple(self.prior),self.start_weight,self.start_extra,H,Cut(a,b,F(1)),
                    route=self.boundary_route,fallback=self.boundary_fallback,machine=M,owner_certified=True)
                if not P.Z:
                    for x in R:x.close()
                    base+=w;continue # exact per-row Z0 original RAW fallback
                X=None
                try:
                    X=ConditionedBranch(P,R,mode=self.boundary_cursor,fallback=self.boundary_fallback,owner_certified=True)
                    C.append(X);W.append(w)
                except BaseException:
                    if X is not None:X.close()
                    else:
                        for x in R:x.close()
                    raise
            if base+sum(W)!=1:raise AssertionError("actual complete raw mixture branches")
            if not C:
                if M is not None:M.close()
                return # every physical branch is original RAW
            Q=RawMixture(self.limits,(old,*C),(base,*W),(M,),owner_certified=True)
            if type(self.span)is MultiSpan:self.span.raw=Q
            else:self.span.C=Q
        except BaseException:
            # Before publication original raw remains owned by outer
            # span. Only newly prepared conditioned branches released.
            for X in C:X.close()
            if M is not None:M.close()
            raise

class NaturalBoundaryFull:
    """Portable RNS6: actual RNS5 state/code + paid RBC1 once.
    All local endpoint state resets at true complete frame boundary."""
    def __init__(self,P,g,sc,h,ptr,seg,segptr,qfc,rbc,limits,*,route="backward",cursor="cursor",fallback=False):
        self.base=NaturalBoundaryOnline(P,g,sc,h,ptr,seg,segptr,rbc,limits,route=route,cursor=cursor,fallback=fallback);self.qfc=qfc
        R=Wire(qfc)
        if R.raw(4)!=b"QFC1":raise ValueError("actual QFC1 code")
        v=F(R.uint(),R.uint());finish(R,qfc);K=len(P.M.h)
        if not 0<v<1 or K!=3:raise ValueError("actual RNS5 frame contract")
        G=self.base.old.gate;mr=max([G.default.get(1,F(0))]+[r for (j,k),r in G.over.items()if j==1])
        if not mr<1:raise ValueError("actual positive old query STOP floor")
        floor=(1-mr)*P.M.h[1]
        self.frame=Frame(limits,self.base,K,(self.base.delimiter.raw[0],),(0,),(0,v,0),(0,floor,0),mode="trie",
                owner_certified=True,verify=True,phase=lambda x:x.P.phase,at_boundary=lambda x:x.P.reset_boundary())
    @property
    def P(self):return self.base.P
    def probability(self,y):return self.frame.probability(y)
    def law(self):return self.frame.law()
    def observe(self,y):return self.frame.observe(y)
    def close(self):
        self.frame.close();self.base._close();self.base.valid=False
    def snapshot(self):
        if not self.frame.reset_boundary():raise ValueError("actual complete frame reset")
        B=self.base
        return b"RNS6"+blob(B.P.snapshot())+blob(B.gcp)+blob(B.scp)+blob(B.hw)+blob(B.ptrcp)+blob(B.segcp)+blob(B.segptrcp)+blob(self.qfc)+blob(B.rbccp)
    @classmethod
    def read(cls,z,limits,*,route="backward",cursor="cursor",fallback=False):
        R=Wire(z)
        if R.raw(4)!=b"RNS6":raise ValueError("actual RNS6 checkpoint")
        P=KReader.restore(R.blob());g,s,h,p,b,c,q,d=(R.blob()for _ in range(8))
        M=cls(P,g,s,h,p,b,c,q,d,limits,route=route,cursor=cursor,fallback=fallback);finish(R,M.snapshot());return M

