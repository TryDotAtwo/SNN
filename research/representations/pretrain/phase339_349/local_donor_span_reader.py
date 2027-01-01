"""Portable direct root-detached local donor control. Current pair only.
One proper prior span branch over all prior observed linked target tuples
with old template/delimiter weights; no raw dictionary in stored model.
Exact complete span law; old STM branch and old observer shared once.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from causal_native_package import Reader as Code,u,blob,finish
from shared_template_span_reader import Model as STM,Reader as STMReader
from causal_completed_span import Provider,STOP
from phase333_shared_atom_span import valid_cut
from stopped_span_lexical import Table

@dataclass(frozen=True)
class Model:
    old:bytes
    rate:F
    def __post_init__(self):
        STM.read(self.old)
        if not 0<self.rate<1:raise ValueError('actual strict old reserve')
    def wire(self):return b'LDS1'+blob(self.old)+u(self.rate.numerator)+u(self.rate.denominator)
    def trained(self,old):return b'LDT1'+blob(old)+u(self.rate.numerator)+u(self.rate.denominator)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'LDS1':raise ValueError('actual LDS1')
        M=cls(R.blob(),F(R.uint(),R.uint()));finish(R,M.wire());return M

class Reader:
    def __init__(self,M,L,old=None):
        self.M=M;self.L=L;self.old=old or STMReader(STM.read(M.old),L);A=self.old.old.B.R.M;self.P=Provider(A.G,2);self.P.fields=self.old.P.fields;self.last=None;self.C=Counter();self.named=0;self.par=[];self.valid=True;self.outer=self.old.outer+len(M.wire())-len(M.old)
        if self.old.old.offset or self.P.fields%2 or self.old.M.wire()!=M.old:raise ValueError('actual complete local donor reset')
        self.start()
    def prepare(self):
        if not self.valid:raise ValueError('actual fail-stop')
        self.old.outer=self.outer+self.named+(self.T.named if self.T is not None else 0)+len(self.par);self.old.prepare()
    def start(self):
        self.T=None;self.p=None;self.par=[];self.prepare();A=self.old.old.B.R.M;p=A.next_field;T,K=A.rows[p];D=self.P.D[p];Q=Table()
        for (ns,V),n in self.C.items():
            for i,t in enumerate(A.G.templates):
                if tuple(t.namespaces)!=ns:continue
                w=t.anchors[0]+b''.join(v+a for v,a in zip(V,t.anchors[1:]));self.L.check(1+len(w),Q.named,'actual local finite donor render')
                for d,z in enumerate(K):
                    if valid_cut(D,w,d):
                        v=tuple(w)+(tuple(dict(D)[d])if d else(STOP,));self.L.check(1,Q.named+25*len(v),'actual render table insertion');Q.add(v,n*T[i]*z)
        self.T=Q;self.p=Q.root;self.c=self.M.rate/Q.root.count if Q.root.count else F(0);self.a=1-self.M.rate if Q.root.count else F(1);self.prepare()
    def _ratio(self,p,y):
        z=self.p.children.get(y)if self.p is not None else None
        return self.L.div(self.L.add(self.L.mul(self.a,p),self.c*(z.count if z else 0)),self.a+self.c*(self.p.count if self.p is not None else 0))
    def probability(self,y):self.prepare();q=self._ratio(self.old.probability(y),y);self.prepare();return q
    def law(self):
        self.prepare();Q=tuple(self._ratio(p,y)for y,p in enumerate(self.old.law()));assert min(Q)>0 and sum(Q)==1;self.prepare();return Q
    def observe(self,y):
        self.prepare()
        try:
            p=self.old.observe(y);q=self._ratio(p,y);self.a=self.L.mul(self.a,p);self.p=self.p.children.get(y)if self.p is not None else None;self.par.append(y);z=self.P.push(y)
            if self.p is None:self.a=F(1);self.c=F(0)
            if z is not None:
                ns=tuple(self.P.G.templates[z.template].namespaces);k=(ns,z.arguments)if ns else None
                if k is not None:
                    if self.last is not None:
                        if k not in self.C:
                            d=8+sum(4+len(w)for w in k[1]);self.L.check(0,d,'actual local capture key');self.named+=d
                        self.C[k]+=1
                    self.last=k
                if z.reset:self.C.clear();self.last=None;self.named=0
                self.start()
            return q
        except BaseException:self.valid=False;raise
    def snapshot(self):
        self.prepare()
        if self.par or self.P.fields%2 or self.C or self.last is not None:raise ValueError('actual local donor pair reset snapshot')
        return self.M.trained(self.old.snapshot())
    @classmethod
    def restore(cls,w,L):
        R=Code(w)
        if R.raw(4)!=b'LDT1':raise ValueError('actual LDT1')
        o=R.blob();rate=F(R.uint(),R.uint());old=STMReader.restore(o,L);M=Model(old.M.wire(),rate);finish(R,M.trained(o));return cls(M,L,old)
