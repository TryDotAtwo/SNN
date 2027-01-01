"""Proper direct convex combination of two actual within-pair donor
controls. Rooted transition and detached marginal share same raw renderer,
counts are not learned persistent state; old STM commits once.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from fractions import Fraction as F
from causal_native_package import Reader as Code,u,blob,finish
from shared_template_span_reader import Model as STM,Reader as STMReader
from causal_completed_span import Provider,STOP
from phase333_shared_atom_span import valid_cut
from stopped_span_lexical import Table

@dataclass(frozen=True)
class Model:
    old:bytes
    rates:tuple
    def __post_init__(self):
        STM.read(self.old)
        if len(self.rates)!=2 or any(r<0 for r in self.rates)or not 0<sum(self.rates)<1:raise ValueError('actual strict shared old reserve')
    def params(self):return b''.join(u(a.numerator)+u(a.denominator)for a in self.rates)
    def wire(self):return b'LDJ1'+blob(self.old)+self.params()
    def trained(self,old):return b'LJT1'+blob(old)+self.params()
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'LDJ1':raise ValueError('actual LDJ1')
        M=cls(R.blob(),tuple(F(R.uint(),R.uint())for _ in range(2)));finish(R,M.wire());return M

class Reader:
    def __init__(self,M,L,old=None):
        self.M=M;self.L=L;self.old=old or STMReader(STM.read(M.old),L);A=self.old.old.B.R.M;self.P=Provider(A.G,2);self.P.fields=self.old.P.fields;self.last=None;self.C=Counter();self.G=defaultdict(Counter);self.named=0;self.par=[];self.valid=True;self.outer=self.old.outer+len(M.wire())-len(M.old)
        if self.old.old.offset or self.P.fields%2 or self.old.M.wire()!=M.old:raise ValueError('actual complete local donor reset')
        self.start()
    def prepare(self):
        if not self.valid:raise ValueError('actual fail-stop')
        self.old.outer=self.outer+self.named+sum(t.named for t in self.T)+len(self.par);self.old.prepare()
    def start(self):
        self.T=();self.p=();self.par=[];self.prepare();A=self.old.old.B.R.M;p=A.next_field;T,K=A.rows[p];D=self.P.D[p];Q=(Table(),Table());R=self.G.get(self.last,{})
        for key,n in self.C.items():
            ns,V=key;m=R.get(key,0)
            for i,t in enumerate(A.G.templates):
                if tuple(t.namespaces)!=ns:continue
                w=t.anchors[0]+b''.join(v+a for v,a in zip(V,t.anchors[1:]));self.L.check(1+len(w),sum(t.named for t in Q),'actual local finite donor render')
                for d,z in enumerate(K):
                    if valid_cut(D,w,d):
                        v=tuple(w)+(tuple(dict(D)[d])if d else(STOP,));self.L.check(1,sum(t.named for t in Q)+50*len(v),'actual joint render table insertion');Q[1].add(v,n*T[i]*z)
                        if m:Q[0].add(v,m*T[i]*z)
        self.T=Q;self.p=tuple(t.root for t in Q);self.c=tuple(a/t.root.count if t.root.count else F(0)for a,t in zip(self.M.rates,Q));self.a=1-sum(a for a,t in zip(self.M.rates,Q)if t.root.count);self.prepare()
    def _ratio(self,p,y):
        z=tuple(t.children.get(y)if t is not None else None for t in self.p);return self.L.div(self.L.add(self.L.mul(self.a,p),sum(c*(t.count if t else 0)for c,t in zip(self.c,z))),self.a+sum(c*(t.count if t else 0)for c,t in zip(self.c,self.p)))
    def probability(self,y):self.prepare();q=self._ratio(self.old.probability(y),y);self.prepare();return q
    def law(self):
        self.prepare();Q=tuple(self._ratio(p,y)for y,p in enumerate(self.old.law()));assert min(Q)>0 and sum(Q)==1;self.prepare();return Q
    def observe(self,y):
        self.prepare()
        try:
            p=self.old.observe(y);q=self._ratio(p,y);self.a=self.L.mul(self.a,p);self.p=tuple(t.children.get(y)if t is not None else None for t in self.p);self.par.append(y);z=self.P.push(y)
            if all(t is None for t in self.p):self.a=F(1);self.c=(F(0),F(0))
            if z is not None:
                ns=tuple(self.P.G.templates[z.template].namespaces);k=(ns,z.arguments)if ns else None
                if k is not None:
                    if self.last is not None:
                        if k not in self.C:
                            d=8+sum(4+len(w)for w in k[1]);self.L.check(0,d,'actual target capture key');self.named+=d
                        if self.last not in self.G or k not in self.G[self.last]:
                            d=16+sum(4+len(w)for w in self.last[1])+sum(4+len(w)for w in k[1]);self.L.check(0,d,'actual rooted link record');self.named+=d
                        self.C[k]+=1;self.G[self.last][k]+=1
                    self.last=k
                if z.reset:self.C.clear();self.G.clear();self.last=None;self.named=0
                self.start()
            return q
        except BaseException:self.valid=False;raise
    def snapshot(self):
        self.prepare()
        if self.par or self.P.fields%2 or self.C or self.G or self.last is not None:raise ValueError('actual joint donor pair reset snapshot')
        return self.M.trained(self.old.snapshot())
    @classmethod
    def restore(cls,w,L):
        R=Code(w)
        if R.raw(4)!=b'LJT1':raise ValueError('actual LJT1')
        o=R.blob();rates=tuple(F(R.uint(),R.uint())for _ in range(2));old=STMReader.restore(o,L);M=Model(old.M.wire(),rates);finish(R,M.trained(o));return cls(M,L,old)
