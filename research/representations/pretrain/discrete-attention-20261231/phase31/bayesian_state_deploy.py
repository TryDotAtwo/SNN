"""Exact causal learned Dirichlet/finite state memory. Unbounded integer fallback."""
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
import struct,sys,json,hashlib
import shared_decode as C
from integer_attention_deploy import pack
class Decoder:
    def __init__(self,cp):
        assert cp[:4]==b'IAC1';n,=struct.unpack_from('<I',cp,4)
        r,G=C.parse(cp[8:8+n]);self.ac,self.stats=C.compile_ac(r,G)
        self.K=len(self.ac['go'])+1
        m=cp[8+n:];assert m[:4]==b'BAS1'
        e,k=struct.unpack_from('<hH',m,4);assert len(m)==8+4*k
        self.e=[e]*self.K;seen=set()
        for q,a in struct.iter_unpack('<Hh',m[8:]):
            assert q not in seen and q<self.K;seen.add(q);self.e[q]=a
        self.reset()
    def reset(self):
        self.state=self.ac['root'];self.t=0;self.count=Counter();self.hist=defaultdict(Counter)
    def key(self):
        return self.K-1 if self.t==0 else self.state
    def exact(self):
        k=self.key();b=C.numerators(bytes(self.ac['bos'] if not self.t else self.ac['oq'][self.ac['out'][self.state]]))
        e=self.e[k];a=1<<max(e,0);s=1<<max(-e,0);d=(a+s*self.count[k])<<64
        v=[a*B+(s*self.hist[k][y]<<64) for y,B in enumerate(b)]
        assert min(v)>0 and sum(v)==d
        return v,d
    def observe(self,y):
        k=self.key();self.count[k]+=1;self.hist[k][y]+=1;self.state=int(self.ac['go'][self.state,y]);self.t+=1
    def step(self):
        a,_=self.exact();y=max(range(256),key=a.__getitem__);self.observe(y);return y
if __name__=='__main__':
    b=Path(sys.argv[1]).read_bytes();m=Path(sys.argv[2]).read_bytes();cp=pack(b,m);D=Decoder(cp);raw=Path(sys.argv[3]).read_bytes()
    for y in raw[:256]:v,d=D.exact();D.observe(y)
    Path(sys.argv[4]).write_bytes(cp);print(json.dumps(dict(bytes=len(cp),sha=hashlib.sha256(cp).hexdigest(),checks=min(256,len(raw)),states=D.K)))
