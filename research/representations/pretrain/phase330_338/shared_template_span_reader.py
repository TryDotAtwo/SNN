"""Portable actual old shared finite template span law and exact prefix
posterior. Persistent training state is precisely existing old snapshot;
all new indexes are reconstructible within-field execution scratch.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from causal_native_package import Reader as Code,u,blob,finish
from causal_completed_span import Provider,STOP
from global_ppm_suffix import Model as Old,Reader as OldReader
from shared_template_span import Expert,Prefix

@dataclass(frozen=True)
class Model:
    old:bytes
    rate:F
    def __post_init__(self):
        if not 0<self.rate<1:raise ValueError('strict positive old reserve')
        Old.read(self.old)
    def wire(self):return b'STM1'+blob(self.old)+u(self.rate.numerator)+u(self.rate.denominator)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'STM1':raise ValueError('actual STM1 model')
        M=cls(R.blob(),F(R.uint(),R.uint()));finish(R,M.wire());return M
    def trained(self,old):return b'STT1'+blob(old)+u(self.rate.numerator)+u(self.rate.denominator)

class Reader:
    def __init__(self,M,L,old=None):
        self.M=M;self.L=L;self.old=old or OldReader(Old.read(M.old),L);self.valid=True;self.P=Provider(self.old.B.R.M.G,2);self.P.fields=self.old.B.R.fields;self.par=();self.outer=self.old.external+len(M.wire())-len(M.old)
        if self.old.offset or self.old.M.wire()!=M.old:raise ValueError('actual complete old field continuation')
        self.field();self.start()
    def field(self):
        self.E=None;self.F=None;self.old.external=self.outer;self.old._check();self.E=Expert(self.old.B.R.M,self.P.phase,self.P.D[self.P.phase],lambda n:self.L.check(n,0,'actual finite old template prefix'));self.F=Prefix(self.E,self.admit,self.L.q)
    def admit(self,n):
        # Named payload accounting, not Python allocator/RSS. Existing
        # old state and already live index/cache entries remain charged.
        if self.F is not None:self.old.external=self.outer+self.F.named+len(self.par);self.old._check()
        self.L.check(0,n,'actual additional derived prefix key')
    def start(self):self.par=();self.a=1-self.M.rate if self.E.normal else F(1);self.b=self.M.rate if self.E.normal else F(0);self.z=F(1)if self.E.normal else F(0)
    def prepare(self):
        if not self.valid:raise ValueError('actual fail-stop')
        # Named bounded reconstruction scratch separate from persistent state.
        size=self.F.named+len(self.par)
        self.old.external=self.outer+size;self.old._check()
    def _ratio(self,p,z):return self.L.div(self.L.add(self.L.mul(p,self.a),self.L.mul(self.b,z)),self.a+self.b*self.z)
    def probability(self,y):
        self.prepare();q=self._ratio(self.old.probability(y),self.F.mass(self.par+(y,)));self.prepare();return q
    def law(self):
        self.prepare()
        # Full proposal bank amortizes exact shared row index across all
        # children. Explicit quota check before materializing; direct
        # evaluated path remains available if projection not admissible.
        if not self.F.index:
            from jmr_online import Refused
            try:
                seen={};bound=0
                for R in self.E.rows.values():
                    for a,D in R.maps:
                        if a and id(D)not in seen:seen[id(D)]=D;bound+=sum((8+len(w))*len(w)for w in D)
                self.L.check(0,bound,'actual prefix projection preadmission');self.F.project()
            except Refused:
                # Only preadmission refusal can select unchanged direct path.
                if self.F.index or self.F.named!=8:raise
        self.prepare();Q=tuple(self._ratio(p,self.F.mass(self.par+(y,)))for y,p in enumerate(self.old.law()));assert min(Q)>0 and sum(Q)==1;self.prepare();return Q
    def observe(self,y):
        self.prepare()
        try:
            z=self.F.mass(self.par+(y,));self.prepare();p=self.old.observe(y);q=self._ratio(p,z);self.a=self.L.mul(self.a,p);self.z=z;self.par=self.par+(y,);E=self.P.push(y)
            if not z:self.a=F(1);self.b=F(0)
            if E is not None:
                if E.final:self.field()
                self.start()
            return q
        except BaseException:self.valid=False;raise
    def snapshot(self):self.prepare();return self.M.trained(self.old.snapshot())
    @classmethod
    def restore(cls,w,L):
        R=Code(w)
        if R.raw(4)!=b'STT1':raise ValueError('actual STT1')
        o=R.blob();rate=F(R.uint(),R.uint());old=OldReader.restore(o,L);M=Model(old.M.wire(),rate);finish(R,M.trained(o));return cls(M,L,old)
