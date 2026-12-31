"""Portable exact causal dyadic attention; unbounded integers fallback.
IAC1 = framing of CGM1 raw decoder and IAT1 learned attention.
The kernel groups equivalent codes and does not require a dense 2^D table.
"""
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
import struct,sys,hashlib,json
import shared_decode as C

def pack(base,model):
    return b'IAC1'+struct.pack('<I',len(base))+base+model

class Decoder:
    def __init__(self,cp):
        assert cp[:4]==b'IAC1'
        n,=struct.unpack_from('<I',cp,4)
        root,group=C.parse(cp[8:8+n])
        self.ac,self.stats=C.compile_ac(root,group)
        m=cp[8+n:];assert m[:4]==b'IAT1'
        self.mode,self.g,p=m[4:7]
        K=len(self.ac['go'])+1;self.K=K
        if self.mode==2:
            assert p and len(m)==7+(K*p+7)//8
            self.d=p
            z=int.from_bytes(m[7:],'little');self.codes=[z>>(i*p)&((1<<p)-1) for i in range(K)]
        else:
            assert self.mode in (0,1) and len(m)==7
            self.e=p;self.codes=list(range(K)) if self.mode==1 else [0]*K
        self.reset()
    def reset(self):
        self.state=self.ac['root'];self.t=0;self.count=Counter();self.hist=defaultdict(Counter)
    def key(self):
        return self.codes[self.K-1 if self.t==0 else self.state]
    def raw(self):
        q=self.ac['bos'] if self.t==0 else self.ac['oq'][self.ac['out'][self.state]]
        return C.numerators(bytes(q))
    def wt(self,q,k):
        if self.mode==0:return 1
        if self.mode==1:return 1<<self.e if q==k else 1
        return 1<<(2*(self.d-(q^k).bit_count()))
    def exact(self):
        b=self.raw()
        if not self.t or not self.g:return b,1<<64
        q=self.key();z=0;a=[0]*256
        for k,n in self.count.items():
            w=self.wt(q,k);z+=n*w
            for y,c in self.hist[k].items():a[y]+=c*w
        assert z>0 and sum(a)==z
        D=z<<72
        v=[(256-self.g)*B*z+(self.g*A<<64) for B,A in zip(b,a)]
        assert sum(v)==D and min(v)>0
        return v,D
    def observe(self,y):
        q=self.key();self.count[q]+=1;self.hist[q][y]+=1
        self.state=int(self.ac['go'][self.state,y]);self.t+=1
    def next(self):
        a,d=self.exact();return [Fraction(x,d) for x in a]
    def step(self):
        a,_=self.exact();y=max(range(256),key=a.__getitem__);self.observe(y);return y
if __name__=='__main__':
    base=Path(sys.argv[1]).read_bytes();m=Path(sys.argv[2]).read_bytes()
    cp=pack(base,m);D=Decoder(cp)
    raw=Path(sys.argv[3]).read_bytes()
    # Bounded actual prefix only; exact full raw-byte normalization at each position.
    for y in raw[:256]:
        v,d=D.exact();assert sum(v)==d;D.observe(y)
    Path(sys.argv[4]).write_bytes(cp);print(json.dumps(dict(bytes=len(cp),sha=hashlib.sha256(cp).hexdigest(),checks=min(len(raw),256),states=D.K,distinct_codes=len(set(D.codes)))))
