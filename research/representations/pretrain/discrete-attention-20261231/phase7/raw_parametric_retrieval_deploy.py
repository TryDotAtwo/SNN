"""Standalone deployment with any streaming positive raw-byte B. Optional wire b'' is no-op."""
import math,collections
from raw_parametric_retrieval import pairs_at,resolve
from record_fold_deploy import ladd
def readwire(w):
    if not w:return [],None,0.,{}
    if len(w)<7 or w[:3]!=b'PS1' or w[3]>2:raise ValueError('header')
    act=('literal','bound','copy')[w[3]];p=w[4];m=w[5]+1;z=6
    D=tuple(w[z:z+m]);z+=m;k=(p+7)//8
    if not 1<=p<=52 or len(w)<z+k+1 or len(set(D))!=len(D):raise ValueError('rate')
    n=int.from_bytes(w[z:z+k],'big');z+=k
    if not 0<n<2**p:raise ValueError('rate')
    def var():
        nonlocal z
        a=b=0
        while z<len(w):
            c=w[z];z+=1;a|=(c&127)<<b
            if c<128:return a
            b+=7
        raise ValueError('truncated')
    count=var();f={}
    for _ in range(count):
        L=var()
        if not L or z+L>len(w):raise ValueError('literal')
        word=w[z:z+L];z+=L;f[word]=1
    if z!=len(w) or len(f)!=count:raise ValueError('trailer')
    return frozenset(D),act,n/2**p,f
class Decoder:
    def __init__(self,w):
        self.mask,self.act,self.rate,self.f=readwire(w);self.h=[];self.width=0
        self.live={};self.buf=bytearray();self.lb=0.
    def boundary(self):
        offers=pairs_at(self.h,len(self.h),self.f);z=0 if self.act=='literal' else 1;src=resolve(offers,[z])[z]
        if self.act=='bound':src=[r for r in src if r[1]]
        self.live={};self.lb=0.;self.width=0
        if src:
            counts=collections.Counter(a+bytes([m]) for (a,m),_,_ in src);self.lb=math.log1p(-self.rate)
            for q,n in counts.items():self.live[q]=math.log(self.rate*n/len(src))
    def logp(self,b,lp):
        p=self.lb+lp
        for q,l in self.live.items():
            if q[self.width]==b:p=ladd(p,l)
        return p
    def observe(self,b,lp):
        p=self.logp(b,lp)
        if self.act:
            if b in self.mask:
                self.h.append((bytes(self.buf),b));self.buf.clear();self.boundary()
            else:
                self.buf.append(b);self.lb+=lp-p
                self.live={q:l-p for q,l in self.live.items() if q[self.width]==b}
                self.width+=1
        return p
