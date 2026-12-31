"""Portable exact causal AQM1 dyadic low-rank feature count attention."""
from collections import Counter,defaultdict
from pathlib import Path
from fractions import Fraction
import struct,sys,json,hashlib
import shared_decode as C
from integer_attention_deploy import pack
from additive_attention_fit import readbay
class Decoder:
    def __init__(self,cp):
        assert cp[:4]==b'IAC1';n,=struct.unpack_from('<I',cp,4);root,G=C.parse(cp[8:8+n]);self.ac,self.stats=C.compile_ac(root,G);self.K=len(self.ac['go'])+1
        m=cp[8+n:];self.F=[]
        if m[:4]==b'BAS1':self.e=readbay(m,self.K).tolist()
        else:
            assert m[:4]==b'AQM1';s,=struct.unpack_from('<H',m,4);self.e=readbay(m[6:6+s],self.K).tolist();p=6+s;nfeat,=struct.unpack_from('<H',m,p);p+=2
            def rd(p):
                a=m[p];p+=1
                if a==2:return frozenset(range(self.K)),p
                if a==1:
                    n=(self.K+7)//8;z=int.from_bytes(m[p:p+n],'little');return frozenset(i for i in range(self.K)if z>>i&1),p+n
                n,=struct.unpack_from('<H',m,p);p+=2
                S=frozenset(x[0]for x in struct.iter_unpack('<H',m[p:p+2*n]));assert len(S)==n and all(i<self.K for i in S)
                assert a in (0,3)
                return (frozenset(range(self.K))-S if a==3 else S),p+2*n
            for _ in range(nfeat):
                e,=struct.unpack_from('<h',m,p);p+=2;V,p=rd(p);U,p=rd(p);self.F.append((e,V,U))
            assert p==len(m)
        self.query=[[]for _ in range(self.K)];self.key=[[]for _ in range(self.K)]
        for j,(e,V,U)in enumerate(self.F):
            for q in U:self.query[q].append(j)
            for q in V:self.key[q].append(j)
        self.reset()
    def reset(self):
        self.state=self.ac['root'];self.t=0;self.N=Counter();self.C=defaultdict(Counter);self.Nf=[0]*len(self.F);self.Cf=[Counter()for _ in self.F]
    def q(self):return self.K-1 if self.t==0 else self.state
    def exact(self):
        q=self.q();B=C.numerators(bytes(self.ac['bos'] if not self.t else self.ac['oq'][self.ac['out'][self.state]]));e=int(self.e[q]);ids=self.query[q];shift=max([0,-e]+[-self.F[j][0]for j in ids]);a=1<<(e+shift)
        Z=a+(self.N[q]<<shift);v=[a*b+(self.C[q][y]<<(64+shift))for y,b in enumerate(B)]
        for j in ids:
            s=self.F[j][0]+shift;Z+=self.Nf[j]<<s
            for y,c in self.Cf[j].items():v[y]+=c<<(64+s)
        d=Z<<64;assert sum(v)==d and min(v)>0;return v,d
    def observe(self,y):
        q=self.q();self.N[q]+=1;self.C[q][y]+=1
        for j in self.key[q]:self.Nf[j]+=1;self.Cf[j][y]+=1
        self.state=int(self.ac['go'][self.state,y]);self.t+=1
    def step(self):
        v,d=self.exact();y=max(range(256),key=v.__getitem__);self.observe(y);return y
if __name__=='__main__':
 b=Path(sys.argv[1]).read_bytes();m=Path(sys.argv[2]).read_bytes();cp=pack(b,m);D=Decoder(cp);raw=Path(sys.argv[3]).read_bytes()
 for y in raw[:256]:D.exact();D.observe(y)
 Path(sys.argv[4]).write_bytes(cp);print(json.dumps(dict(bytes=len(cp),sha=hashlib.sha256(cp).hexdigest(),states=D.K,features=len(D.F),checks=min(256,len(raw)))))
