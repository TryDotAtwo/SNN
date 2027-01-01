"""Compact same-content direct predictive control (CDH1).

No typed stack, raw key lifetimes, hidden state, or carried numerical
axis. The physical head conditions only on the *previous observed*
pure public Code, or the actual public reset boundary (state 0).
Current Code is evaluated after observing y, using actual prebyte
features; therefore cannot see the predicted symbol in its own row.
Same strongest old byte+STOP law and strict old reserve. Constant Code
is the strongest corresponding ordinary boundary head control, not
a claimed latent memory mechanism. Physical Code/head/feature basis
charged once; neutral head collapses exactly to old checkpoint.
"""
from fractions import Fraction as F
from array import array
from causal_native_package import u,blob,Reader as Codec,finish
from latent_content_code import Code
from latent_stack_language import Type,Head,Emission
from raw_graph_language import Clock,Feature,STOP
from phase194_joint_local import read_jml
from learned_span_operations import SpanBank
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
import latent_stack_old as OLD


class Model:
    mode=0
    def __init__(self,old,code,head,reset,*,features=(),bank=None,segment_limit=0):
        self.old=bytes(old);self.code=code;self.features=tuple(features);self.reset=reset;self.segment_limit=segment_limit;self.bank=bank
        if not isinstance(code,Code)or not isinstance(head,Head)or any(type(x)is not int or x<0 for x in(reset,segment_limit)):raise ValueError('actual causal direct content model')
        p,_,g=read_jml(OLD.jml(self.old));self.G=g.G
        from jmr_online import PPMConfig
        if any(not a or not b for a,b in PPMConfig.read(p).length):raise ValueError('actual strict old positive raw byte+STOP hazard')
        if not self.features:
            # These fields cannot affect raw-only code or clock.
            self.bank=None;self.segment_limit=0
        else:
            if not isinstance(bank,SpanBank)or bank.G.wire()!=self.G.wire():raise ValueError('actual same public Feature source law')
            for j,f in enumerate(self.features):
                if not isinstance(f,Feature):raise ValueError('actual causal direct content Feature')
                if f.tag==7:
                    op,I=f.args
                    if any(i>=j for i in I)or not 0<=op<len(bank.ops)or bank.ops[op].arity!=len(I):raise ValueError('actual earlier feature call')
        code.check(len(self.features));self.labels=code.labels;self.index={x:i+1 for i,x in enumerate(self.labels)};self.types=(Type((len(self.labels)+1,)),);self.heads=(head,);head.check(self.types[0])
    def state(self,V,y,L):return self.index[self.code.value(V,y,L)]
    @property
    def neutral(self):return not self.heads[0].default.extra and all(not r.extra for i,r in self.heads[0].rows)
    def _wire(self):
        a=b'CDH1'+blob(self.old)+u(self.reset)
        if self.features:
            a+=bytes((1,))+blob(self.bank.wire())+u(self.segment_limit)+u(len(self.features))+b''.join(f.wire()for f in self.features)
        else:a+=bytes((0,))
        return a+self.code.wire()+self.heads[0].wire()
    def wire(self):return self.old if self.neutral else self._wire()
    @classmethod
    def from_content(cls,M):
        return cls(M.old,M.code,Head(Emission(1)),M.reset,features=M.features,bank=M.bank,segment_limit=M.segment_limit)
    @classmethod
    def read(cls,w):
        R=Codec(w)
        if R.raw(4)!=b'CDH1':raise ValueError('actual active direct content checkpoint')
        old=R.blob();reset=R.uint();tag=R.raw(1)[0];B=None;F=();z=0
        if tag==1:
            _,_,g=read_jml(OLD.jml(old));B=SpanBank.read(R.blob(),g.G);z=R.uint();F=tuple(Feature.read(R)for _ in range(R.uint()))
        elif tag!=0:raise ValueError('actual direct content feature layout')
        M=cls(old,Code.read(R),Head.read(R),reset,features=F,bank=B,segment_limit=z);finish(R,M.wire());return M
    def head(self,i):return dict(self.heads[0].rows).get(i,self.heads[0].default)
    def build(self,rows):
        Q={i:r for (j,i),r in rows.items()if j==0}
        if any(j!=0 for j,i in rows):raise ValueError('actual one typed direct head')
        A={Emission(1),*Q.values()}if len(Q)==self.types[0].dim else {Emission(1)}
        h=min((Head(x,tuple(sorted(Q.items())))for x in A),key=lambda x:(len(x.wire()),x.wire()))
        return Model(self.old,self.code,h,self.reset,features=self.features,bank=self.bank,segment_limit=self.segment_limit)


class Reader:
    def __init__(self,cp,old_limits,clock_limits,*,old=None,owner_certified_boundary=False):
        self.M=Model.read(cp);M=self.M;borrowed=old is not None;self.old,self.local=OLD.bind(M.old,old_limits,len(cp),old);self.valid=False
        try:
            n=self.local.R.fields
            if n and(not owner_certified_boundary or not M.reset or n%M.reset)or self.local.phase!=n%2:raise ValueError('actual initial/resetting direct boundary')
            self.clock=Clock(M,clock_limits);self.clock.fields=n;self.state=0;self.valid=True
        except BaseException:
            if borrowed:OLD.adjust_external(self.old,-len(cp),check=False)
            else:OLD.close(self.old)
            raise
    @property
    def phase(self):return self.local.phase
    def _ready(self):
        if not self.valid:raise Refused('actual direct content reader invalidated')
    def _q(self,b,y):
        r=self.M.head(self.state);z=r.total;L=self.old.L
        return L.add(L.mul(F(r.reserve,z),b),F(dict(r.extra).get(y,0),z))
    def probability(self,y):
        self._ready()
        if type(y)is not int or not 0<=y<=STOP:raise ValueError('actual byte/STOP target')
        return self._q(self.old.probability(y),y)
    def law(self):
        self._ready();Q=tuple(self._q(b,y)for y,b in enumerate(self.old.law()))
        if len(Q)!=STOP+1 or min(Q)<=0 or sum(Q)!=1:raise ArithmeticError('actual strict proper direct raw law')
        return Q
    def observe(self,y):
        self._ready()
        try:
            if type(y)is not int or not 0<=y<=STOP:raise ValueError('actual byte/STOP observation')
            b=self.old.probability(y);q=self._q(b,y)
            V=self.clock.features();a=self.M.state(V,y,self.clock.L);reset=self.clock.commit(y)
            self.state=0 if reset else a
            if self.old.observe(y)!=b or self.phase!=self.clock.phase:raise ArithmeticError('actual identical old/public causal clock')
            return q
        except BaseException:self.valid=False;raise
    def close(self):
        self.valid=False
        try:self.clock.close()
        finally:OLD.close(self.old)


def colors(P,M,*,owner_certified=False):
    """Actual complete chronological old y packet, state convention
    identical to Reader. Public feature mode reconstructs same actual
    clock from observed bytes. No target look-ahead.
    """
    import sys
    if owner_certified is not True or not P.valid or sys.byteorder!='little':raise ValueError('actual same complete direct source/old binding')
    H=Arena(P.L);H.add(2*P.N);C=Clock(M,P.L)
    try:
        A=array('I')
        if A.itemsize!=4:raise Refused('actual uint32 direct observation colors')
        s=0
        for y in P.y:
            y=int(y);P.W.charge(1,kind='actual previous public content direct source');A.append(s);z=M.state(C.features(),y,P.L);s=0 if C.commit(y)else z
        if len(A)!=P.N:raise ValueError('actual direct source extent')
        return A.tobytes()
    finally:C.close();H.close()


def fit(P,M,*,native=None,physical=None,owner_certified=False):
    """Use same exact sparse categorical row solver/physical search
    as latent model. Neutral same old collapse, charged active CP.
    Actual independent decoded source replay still required.
    """
    from sparse_relative_heads import ColorPanel,_price
    if not M.neutral:raise ValueError('actual neutral direct content fit base')
    B=colors(P,M,owner_certified=owner_certified)
    with ColorPanel(P)as C:
        A=C.ownership(M,B,owner_certified=True);V={};U=0
        for k,j in A.items():
            G=C.groups[j];V[k]=G.fit(native);U+=G.upper
        R=_price(M,V,U,P.S,physical,build=lambda m,r:m.build(r),fee_floor=8*P.S*(len(M._wire())-len(M.old)))
        return dict(R,colors=B)


def decoded_score(P,M,*,native=None,owner_certified=False):
    """Actual decoded independent direct state-color replay and exact
    all-source likelihood; same old target ledger. Owner can separately
    run Reader on real causal raw source for independent runtime parity.
    """
    from sparse_relative_heads import ColorPanel
    if M.neutral or Model.read(M.wire()).wire()!=M.wire():raise ValueError('actual active canonical direct content CP')
    N=M.build({});B=colors(P,N,owner_certified=owner_certified);S=P.S;lo=hi=0
    with ColorPanel(P)as C:
        A=C.ownership(N,B,owner_certified=True)
        for (t,i),j in A.items():
            G=C.groups[j];r=M.head(i);x=G.point(r)if native is None else native.point(G,r);lo+=x.raw[0];hi+=x.raw[1]
    cp=M.wire();d=8*S*(len(cp)-len(M.old));return dict(cp=cp,raw=(lo,hi),paid=(lo-d,hi-d),events=P.N,complete=True)
