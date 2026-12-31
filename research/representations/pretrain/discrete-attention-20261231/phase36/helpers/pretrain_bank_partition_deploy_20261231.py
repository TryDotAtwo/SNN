"""Independent exact ABK1(APQ1) decoder, immutable raw Moore route."""
import struct
from fractions import Fraction as F
from collections import Counter
from bank_partition import decode,groups_of,project
import shared_decode as C
from program_mixture_deploy import PPM
DEN=1<<64
def base_model(cp):
    assert cp[:4]==b'IAC1';n,=struct.unpack_from('<I',cp,4)
    b=cp[8:8+n];m=cp[8+n:];r,G=C.parse(b);A,meta=C.compile_ac(r,G);K=len(A['go'])+1
    cls=tuple(map(int,A['out']))+(len(A['oq']),)
    assert len(cls)==K and m[:4]==b'APQ1'
    D,J=struct.unpack_from('<HH',m,4);p=8;E=[];prior=[]
    for j in range(J):
        a,g=struct.unpack_from('<hB',m,p);p+=3;beta=None
        if g==1:beta,=struct.unpack_from('<h',m,p);p+=2
        if g==2:beta,=struct.unpack_from('<I',m,p);p+=4
        assert g in (0,1,2)
        k,=struct.unpack_from('<H',m,p);p+=2;E.append((a,g,beta));prior.append(k)
    assert p==len(m) and sum(prior)==D and min(prior)>0
    return A,meta,cls,E,tuple(prior),D
class Decoder:
    def __init__(self,wire):
        self.wire=wire
        if wire.startswith(b'ABK1'):n,=struct.unpack_from('<I',wire,4);cp=wire[8:8+n]
        else:cp=wire
        self.A,self.meta,self.cls,self.E,self.prior,self.D=base_model(cp)
        p,G=decode(wire,self.cls);assert p==cp
        self.groups=G;K=len(self.cls)
        self.mode=wire[8+len(cp)]if wire.startswith(b'ABK1')else -1;self.mapping=None
        if all(len(g)==1 for g in G):self.bank_count=K;self.address=lambda q:q;self.mapping_width=0
        elif len(G)==1:self.bank_count=1;self.address=lambda q:0;self.mapping_width=0
        elif G==groups_of(self.cls):
            self.bank_count=max(self.cls)+1;self.address=self.cls.__getitem__;self.mapping_width=0
        else:
            map0=[0]*K
            for j,g in enumerate(G):
                for q in g:map0[q]=j
            self.mapping=tuple(map0);self.address=self.mapping.__getitem__;self.bank_count=len(G)
            self.mapping_width=max(1,((len(G)-1).bit_length()+7)//8)
        self.reset()
    def reset(self):
        self.q=len(self.cls)-1;self.t=0;self.N=Counter();self.C={};self.W={};self.Y=Counter()
        self.P={j:PPM(a,b)for j,(a,g,b)in enumerate(self.E)if g==2};self.cache=None
    def B(self):
        A=self.A;q=self.q;return tuple(F(int(x),DEN)for x in C.numerators(bytes(A['bos']if not self.t else A['oq'][A['out'][q]])))
    def laws(self):
        if self.cache is not None:return self.cache
        B=self.B();s=self.address(self.q);n=self.N[s];c=self.C.get(s,Counter());W=self.W.get(s,self.prior);V=[]
        for j,(a,g,b)in enumerate(self.E):
            if g==2:u,d=self.P[j].law();v=tuple(F(x,d)for x in u)
            else:
                A=F(2)**a;beta=F(2)**b if g==1 else F(0);d=A+n+beta*self.t
                v=tuple((A*x+c[y]+beta*self.Y[y])/d for y,x in enumerate(B))
            assert min(v)>0 and sum(v)==1;V.append(v)
        v=tuple(sum(W[j]*r[y]for j,r in enumerate(V))/self.D for y in range(256))
        assert min(v)>0 and sum(v)==1;self.cache=(s,V,W,v);return self.cache
    def observe(self,y):
        s,V,W,v=self.laws();f=[W[j]*p[y]for j,p in enumerate(V)]
        self.W[s]=project(f,self.D);self.N[s]+=1;self.C.setdefault(s,Counter())[y]+=1;self.Y[y]+=1
        for p in self.P.values():p.observe(y)
        A=self.A;self.q=int(A['go'][A['root']if not self.t else self.q,y]);self.t+=1;self.cache=None
        return v[y]
    def exact(self):return self.laws()[3]
    def greedy(self):
        v=self.exact();y=max(range(256),key=v.__getitem__);return y,self.observe(y)
    def events(self,y):
        s,V,W,v=self.laws();b=self.B()[y];ext=tuple(V[j][y]for j,e in enumerate(self.E)if e[1]==2)
        return (0,self.q,y,b,self.t,self.Y[y],ext)
