"""CPU reference for the bytecoded tree. It transforms a proper causal segment-synchronous
raw-byte base. At every actual byte the base must also observe it, whether the tree acted or not."""
import math
from record_fold_deploy import ladd
from joint_raw_program_tree import feature
def decode(buf):
    def byte():
        nonlocal p
        if p>=len(buf):raise ValueError('truncated node')
        z=buf[p];p+=1;return z
    def var():
        n=s=0
        while True:
            z=byte();n|=(z&127)<<s
            if z<128:return n
            s+=7
    def block(n):
        nonlocal p
        if p+n>len(buf):raise ValueError('truncated span')
        z=buf[p:p+n];p+=n;return z
    def node():
        nonlocal p
        t=byte()
        if t in (1,2):
            j=byte();m=byte();k=var()
            if not j:raise ValueError('invalid rate')
            return(t,j,m,block(k) if t==1 else k)
        if t not in (3,4,5):raise ValueError('test kind')
        n=var();ch={}
        if not n:raise ValueError('empty split')
        for _ in range(n):
            off=p;present=byte()
            if present==1:
                byte()
                if t==3:block(var())
                elif t==4:
                    tag=byte()
                    if tag==2:var()
                    elif tag not in(0,1):raise ValueError('orbit key')
            elif present!=0:raise ValueError('bad tests')
            key=buf[off:p]
            if key in ch:raise ValueError('duplicate')
            ch[key]=node()
        return(t,ch)
    p=0
    if not buf:return None
    n=node()
    if p!=len(buf):raise ValueError('trailing bytecode')
    return n
class Decoder:
    def __init__(self,w,mask):
        self.tree=decode(w);self.mask=frozenset(mask);self.h=[];self.rec=[];self.buf=bytearray();self.nodeuses={};self.begin()
    def begin(self):
        n=self.tree;lag=0
        while n is not None and n[0]>2:
            m,children=n;n=children.get(feature(self.h,lag,m));lag+=1
        self.target=None;self.lb=0.;self.lc=-math.inf;self.at=0;self.active=None
        if n is None:return
        typ,j,x,val=n
        if x not in self.mask:raise ValueError('outside marker ABI')
        if typ==1:
            if any(a in self.mask for a in val):raise ValueError('literal contains delimiter')
            v=val
        elif val<len(self.rec):v=self.rec[val]
        else:return
        self.active=typ;self.nodeuses[typ]=self.nodeuses.get(typ,0)+1
        self.target=v+bytes([x]);self.lc=math.log(j/256);self.lb=math.log1p(-j/256)
    def logp(self,b,lp):
        q=self.lb+lp
        return ladd(q,self.lc) if self.target is not None and self.target[self.at]==b else q
    def observe(self,b,lp):
        p=self.logp(b,lp)
        if b in self.mask:
            w=bytes(self.buf);self.buf.clear();self.h.append((w,b))
            if w in self.rec:self.rec.remove(w)
            self.rec.insert(0,w);self.begin()
        else:
            self.buf.append(b)
            if self.target is not None and self.target[self.at]==b:
                self.lc-=p;self.lb+=lp-p;self.at+=1
            else:self.lc=-math.inf;self.lb=0.;self.target=None;self.at=0
        return p
