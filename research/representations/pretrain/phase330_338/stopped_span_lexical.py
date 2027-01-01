"""Portable proper shared-old lexical stopped-span reuse, direct control.
No semantic entity claim. Old shadow always commits exactly once. Same
phase prefix-free completed words; exact sparse trie lookup and fallback.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from causal_native_package import Reader as Code,u,blob,finish
from causal_completed_span import Provider,STOP
from global_ppm_suffix import Model as Old,Reader as OldReader
from phase194_joint_local import read_jml
import zlib

@dataclass(frozen=True)
class Model:
    old:bytes
    rate:F
    reset:int
    def __post_init__(self):
        if type(self.old)is not bytes or not 0<self.rate<1 or type(self.reset)is not int or self.reset<=0:raise ValueError('positive strict reserve and actual reset')
        Old.read(self.old)
    @property
    def G(self):return read_jml(Old.read(self.old).jml)[2].G
    def wire(self):return b'SSL1'+blob(self.old)+u(self.rate.numerator)+u(self.rate.denominator)+u(self.reset)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'SSL1':raise ValueError('actual SSL1 model')
        M=cls(R.blob(),F(R.uint(),R.uint()),R.uint());finish(R,M.wire());return M

class Node:
    def __init__(self):self.count=0;self.children={}
class Table:
    def __init__(self):self.root=Node();self.words=Counter();self.nodes=1;self.named=16
    def add(self,w,n=1):
        if not w or n<=0:raise ValueError('actual positive stopped words')
        p=self.root;p.count+=n
        for y in w:
            if y not in p.children:p.children[y]=Node();self.nodes+=1;self.named+=16
            p=p.children[y];p.count+=n
        if w not in self.words:self.named+=8+len(w)
        self.words[w]+=n
    def wire(self):
        # Word entries use raw bytes plus explicit STOP final (no other
        # symbol 256); delimiter words include their actual final byte.
        return u(len(self.words))+b''.join(bytes((w[-1]==STOP,))+blob(bytes(w[:-1]if w[-1]==STOP else w))+u(n)for w,n in sorted(self.words.items()))
    @classmethod
    def read(cls,R,M,phase,L,G,prior):
        T=cls();prev=None
        for _ in range(R.uint()):
            stop=R.raw(1)[0];w=tuple(R.blob());n=R.uint()
            if stop not in (0,1):raise ValueError('actual stop tag')
            if stop:w+=STOP,
            if prev is not None and w<=prev:raise ValueError('canonical unique stopped words')
            prev=w;P=Provider(G,M.reset);P.fields=phase
            for i,y in enumerate(w):
                z=P.push(y)
                if (z is not None)!=(i==len(w)-1):raise ValueError('actual first cut word')
            L.check(len(w),prior+T.named+25*len(w)+len(R.z),'actual stopped table restore');T.add(w,n)
        return T

def state_wire(T):
    z=b'SSD1'+b''.join(t.wire()for t in T);q=b'SSZ1'+u(len(z))+zlib.compress(z)
    return min((z,q),key=lambda a:(len(a),a))
def state_read(w,M,L):
    z=w
    if w.startswith(b'SSZ1'):
        C=Code(w);C.raw(4);n=C.uint();L.check(0,len(w)+2*n,'actual stopped span state decompression');D=zlib.decompressobj();z=D.decompress(C.raw(len(w)-C.i),n+1)
        if len(z)!=n or not D.eof or D.unused_data or D.unconsumed_tail:raise ValueError('complete exact state')
    R=Code(z)
    if R.raw(4)!=b'SSD1':raise ValueError('actual lexical state')
    G=M.G;T=[]
    for i in range(2):T.append(Table.read(R,M,i,L,G,sum(t.named for t in T)))
    T=tuple(T);finish(R,b'SSD1'+b''.join(t.wire()for t in T))
    return T

def trained_wire(M,old_state,T):return b'SST1'+blob(M.wire())+blob(old_state)+blob(state_wire(T))

class Reader:
    def __init__(self,M,L,old=None,T=None):
        self.M=M;self.L=L;self.old=old or OldReader(Old.read(M.old),L);self.T=T or (Table(),Table());self.P=Provider(M.G,M.reset);self.P.fields=self.old.B.R.fields;self.word=[];self.valid=True;self.external=self.old.external
        if self.old.offset or self.P.fields%M.reset:raise ValueError('actual reset-cut initial continuation')
        self.start()
    def start(self):
        self.p=self.T[self.P.phase].root;n=self.p.count;self.c=self.M.rate/n if n else F(0);self.a=1-self.M.rate if n else F(1)
    def _cost(self):
        # Explicit live symbol table/trie estimate; not an exact allocator
        # RSS metric. Old limit accounts extra retained semantic entries.
        return sum(t.named for t in self.T)+2*len(self.word)+len(self.M.wire())-len(self.M.old)
    def _mass(self,p,y):
        c=self.p.children.get(y)if self.p else None;num=self.L.add(self.L.mul(self.a,p),self.c*(c.count if c else 0));den=self.a+self.c*(self.p.count if self.p else 0);return self.L.div(num,den)
    def prepare(self):
        if not self.valid:raise ValueError('actual fail-stop')
        self.old.external=self.external+self._cost();self.old._check()
    def probability(self,y):self.prepare();return self._mass(self.old.probability(y),y)
    def law(self):
        self.prepare();Q=tuple(self._mass(p,y)for y,p in enumerate(self.old.law()));assert min(Q)>0 and sum(Q)==1;return Q
    def observe(self,y):
        if not self.valid:raise ValueError('actual fail-stop')
        try:
            self.prepare();p=self.old.observe(y);q=self._mass(p,y);self.a=self.L.mul(self.a,p);self.p=self.p.children.get(y)if self.p else None;self.word.append(y);E=self.P.push(y)
            if self.p is None:self.a=F(1);self.c=F(0)
            if E is not None:
                w=tuple(self.word);assert self.P.render(E)==w;self.L.check(1,25*len(w)+16,'actual lexical table insertion');self.T[E.phase].add(w);self.word.clear();self.start()
            return q
        except BaseException:self.valid=False;raise
    def snapshot(self):
        self.prepare()
        if self.word or self.P.fields%self.M.reset:raise ValueError('actual complete reset cut')
        return trained_wire(self.M,self.old.snapshot(),self.T)
    @classmethod
    def restore(cls,w,L):
        R=Code(w)
        if R.raw(4)!=b'SST1':raise ValueError('actual trained span lexical state')
        M=Model.read(R.blob());o=R.blob();payload=R.blob();finish(R,b'SST1'+blob(M.wire())+blob(o)+blob(payload));old=OldReader.restore(o,L);T=state_read(payload,M,L)
        if old.M.wire()!=M.old:raise ValueError('actual same verified old continuation')
        obj=cls(M,L,old,T);obj.prepare();return obj
