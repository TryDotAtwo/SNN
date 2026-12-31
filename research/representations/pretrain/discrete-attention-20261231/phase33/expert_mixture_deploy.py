"""Exact projective per-causal-state latent program posterior over shared counts."""
from pathlib import Path
from collections import Counter,defaultdict
import math,struct,sys,json,hashlib
import shared_decode as C
from integer_attention_deploy import pack
class Decoder:
    def __init__(self,cp):
        assert cp[:4]==b'IAC1';n,=struct.unpack_from('<I',cp,4);r,G=C.parse(cp[8:8+n]);self.ac,self.stats=C.compile_ac(r,G);self.K=len(self.ac['go'])+1;m=cp[8+n:];assert m[:4]==b'AEX1';J,=struct.unpack_from('<H',m,4);p=6;self.E=[];self.prior=[]
        for _ in range(J):
            a,g=struct.unpack_from('<hB',m,p);p+=3;b=None
            if g:
                assert g==1;b,=struct.unpack_from('<h',m,p);p+=2
            k,=struct.unpack_from('<H',m,p);p+=2
            self.E.append((a,b));self.prior.append(k)
        assert p==len(m) and sum(self.prior)==256 and min(self.prior)>0
        self.reset()
    def reset(self):
        self.state=self.ac['root'];self.t=0;self.N=Counter();self.C=defaultdict(Counter);self.Y=Counter();self.W={};self.cached=None;self.maxbits=0
    def q(self):return self.K-1 if not self.t else self.state
    def laws(self):
        q=self.q();B=C.numerators(bytes(self.ac['bos'] if not self.t else self.ac['oq'][self.ac['out'][self.state]]));V=[];D=[]
        for a,b in self.E:
            s=max(0,-a,0 if b is None else -b);A=1<<(a+s);N=A+(self.N[q]<<s);v=[A*z+(self.C[q][y]<<(64+s))for y,z in enumerate(B)]
            if b is not None:
                N+=self.t<<(b+s)
                for y,x in self.Y.items():v[y]+=x<<(64+b+s)
            d=N<<64;assert sum(v)==d and min(v)>0;V.append(v);D.append(d)
        return q,V,D
    def exact(self):
        q,V,D=self.laws();W=self.W.get(q,self.prior);M=math.lcm(*D);scale=[w*(M//d)for w,d in zip(W,D)];v=[sum(a*b[y]for a,b in zip(scale,V))for y in range(256)];den=sum(W)*M;assert sum(v)==den and min(v)>0;self.cached=(q,V,D);return v,den
    def observe(self,y):
        q,V,D=self.cached if self.cached is not None else self.laws();assert q==self.q();w=self.W.get(q,self.prior);M=math.lcm(*D);v=[a*z[y]*(M//d)for a,z,d in zip(w,V,D)];g=math.gcd(*v);v=[x//g for x in v];self.W[q]=v;self.maxbits=max(self.maxbits,max(x.bit_length()for x in v));self.N[q]+=1;self.C[q][y]+=1;self.Y[y]+=1;self.state=int(self.ac['go'][self.state,y]);self.t+=1;self.cached=None
    def step(self):
        v,d=self.exact();y=max(range(256),key=v.__getitem__);self.observe(y);return y
if __name__=='__main__':
    b=Path(sys.argv[1]).read_bytes();m=Path(sys.argv[2]).read_bytes();cp=pack(b,m);D=Decoder(cp);raw=Path(sys.argv[3]).read_bytes()
    for y in raw[:256]:D.exact();D.observe(y)
    Path(sys.argv[4]).write_bytes(cp);print(json.dumps(dict(bytes=len(cp),sha=hashlib.sha256(cp).hexdigest(),states=D.K,experts=len(D.E),checks=min(256,len(raw)),posterior_max_bits=D.maxbits)))
