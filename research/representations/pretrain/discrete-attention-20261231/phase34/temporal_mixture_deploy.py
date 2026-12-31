"""Portable exact APX1 mixture of native memory programs, including causal PPM-C.
Reference Python arena semantics match packed C++ record accounting, not its RAM.
"""
from collections import Counter,defaultdict,deque
from fractions import Fraction as Q
from pathlib import Path
import struct,math,sys,json,hashlib
import shared_decode as C
from integer_attention_deploy import pack
class PPM:
    def __init__(self,order,slots):
        self.D=order;self.cap=slots;assert slots>2;self.reset()
    def reset(self):self.r=[[0,0,0],[0,0,0]];self.h=deque(maxlen=self.D)
    def alloc(self,v):
        if len(self.r)>=self.cap:return 0
        self.r.append(v);return len(self.r)-1
    def child(self,p,y,make):
        i=self.r[p][0]
        while i:
            a,b,c=self.r[i]
            if c==y:return b
            i=a
        if not make or len(self.r)+2>self.cap:return 0
        c=self.alloc([0,0,0]);i=self.alloc([self.r[p][0],c,y]);self.r[p][0]=i;return c
    def update(self,p,y):
        i=self.r[p][1]
        while i:
            a,b,c=self.r[i]
            if c==y:self.r[i][1]+=1;self.r[p][2]+=1;return
            i=a
        i=self.alloc([self.r[p][1],1,y])
        if i:self.r[p][1]=i;self.r[p][2]+=1
    def path(self):
        p=[1]
        for y in reversed(self.h):
            i=self.child(p[-1],y,False)
            if not i:break
            p.append(i)
        return p
    def law(self):
        v=[Q(0)]*256;live=set(range(256));R=Q(1)
        for p in reversed(self.path()):
            i=self.r[p][1];z={}
            while i:
                a,b,c=self.r[i]
                if c in live:z[c]=b
                i=a
            if not z:continue
            d=len(z);n=sum(z.values());D=n+(0 if d==len(live)else d)
            for y,c in z.items():v[y]=R*Q(c,D)
            live.difference_update(z)
            if not live:break
            R*=Q(d,D)
        if live:
            for y in live:v[y]=R/len(live)
        assert min(v)>0 and sum(v)==1
        d=math.lcm(*(x.denominator for x in v));return [x.numerator*(d//x.denominator)for x in v],d
    def observe(self,y):
        p=1;self.update(p,y)
        for k in reversed(self.h):
            p=self.child(p,k,True)
            if not p:break
            self.update(p,y)
        self.h.append(y)
class Decoder:
    def __init__(self,cp):
        assert cp[:4]==b'IAC1';n,=struct.unpack_from('<I',cp,4);r,G=C.parse(cp[8:8+n]);self.ac,self.stats=C.compile_ac(r,G);self.K=len(self.ac['go'])+1;m=cp[8+n:];assert m[:4]==b'APX1';J,=struct.unpack_from('<H',m,4);p=6;self.E=[];self.prior=[]
        for _ in range(J):
            a,g=struct.unpack_from('<hB',m,p);p+=3;b=None
            if g==1:b,=struct.unpack_from('<h',m,p);p+=2
            elif g in (2,3):b,=struct.unpack_from('<I',m,p);p+=4
            else:assert g==0
            k,=struct.unpack_from('<H',m,p);p+=2;self.E.append((a,g,b));self.prior.append(k)
        assert p==len(m) and sum(self.prior)==256 and min(self.prior)>0
        self.reset()
    def reset(self):
        self.state=self.ac['root'];self.t=0;self.N=Counter();self.C=defaultdict(Counter);self.Y=Counter();self.W={};self.P={j:PPM(a,b)for j,(a,g,b)in enumerate(self.E)if g==2};self.cached=None;self.maxbits=0;self.Win={b:(Counter(),defaultdict(Counter),deque())for a,g,b in self.E if g==3}
    def q(self):return self.K-1 if not self.t else self.state
    def laws(self):
        q=self.q();B=C.numerators(bytes(self.ac['bos'] if not self.t else self.ac['oq'][self.ac['out'][self.state]]));V=[];D=[]
        for j,(a,g,b)in enumerate(self.E):
            if g==2:v,d=self.P[j].law();V.append(v);D.append(d);continue
            s=max(0,-a,(-b if g==1 else 0));A=1<<(a+s)
            n,c=(self.Win[b][0],self.Win[b][1]) if g==3 else (self.N,self.C)
            N=A+(n[q]<<s);v=[A*z+(c[q][y]<<(64+s))for y,z in enumerate(B)]
            if g==1:
                N+=self.t<<(b+s)
                for y,x in self.Y.items():v[y]+=x<<(64+b+s)
            d=N<<64;assert sum(v)==d and min(v)>0;V.append(v);D.append(d)
        return q,V,D
    def exact(self):
        q,V,D=self.laws();w=self.W.get(q,self.prior);M=math.lcm(*D);scale=[a*(M//d)for a,d in zip(w,D)];v=[sum(a*x[y]for a,x in zip(scale,V))for y in range(256)];d=sum(w)*M;assert sum(v)==d and min(v)>0;self.cached=(q,V,D);return v,d
    def observe(self,y):
        q,V,D=self.cached if self.cached is not None else self.laws();assert q==self.q();w=self.W.get(q,self.prior);M=math.lcm(*D);z=[a*x[y]*(M//d)for a,x,d in zip(w,V,D)];g=math.gcd(*z);z=[x//g for x in z];self.W[q]=z;self.maxbits=max(self.maxbits,max(x.bit_length()for x in z));self.N[q]+=1;self.C[q][y]+=1;self.Y[y]+=1
        for p in self.P.values():p.observe(y)
        for W,(n,c,h) in self.Win.items():
            n[q]+=1;c[q][y]+=1;h.append((q,y))
            if len(h)>W:
                k,z=h.popleft();n[k]-=1;c[k][z]-=1
        self.state=int(self.ac['go'][self.state,y]);self.t+=1;self.cached=None
    def step(self):
        v,d=self.exact();y=max(range(256),key=v.__getitem__);self.observe(y);return y
if __name__=='__main__':
 b=Path(sys.argv[1]).read_bytes();m=Path(sys.argv[2]).read_bytes();cp=pack(b,m);D=Decoder(cp);raw=Path(sys.argv[3]).read_bytes()
 for y in raw[:256]:D.exact();D.observe(y)
 Path(sys.argv[4]).write_bytes(cp);print(json.dumps(dict(bytes=len(cp),sha=hashlib.sha256(cp).hexdigest(),states=D.K,experts=len(D.E),checks=min(256,len(raw)),posterior_max_bits=D.maxbits,ppm_slots={str(j):len(p.r)for j,p in D.P.items()})))
