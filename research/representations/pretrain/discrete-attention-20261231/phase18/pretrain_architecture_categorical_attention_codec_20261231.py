"""CAT1 normalized discrete softmax program and integer predictor. Source FWA1 supplied separately."""
import math
from fractions import Fraction
def var(n):
    a=[]
    while n>=128:a.append(128|(n&127));n>>=7
    return bytes(a+[n])
def sig(e):return var(2*e if e>=0 else -2*e-1)
def indices(A):
    A=set(map(int,A));M=set(range(257))
    def seq(t,l):return bytes([t])+var(len(l))+b''.join(var(i) for i in sorted(l))
    bm=sum(1<<i for i in A).to_bytes(33,'little')
    return min((seq(0,A),seq(1,M-A),bytes([2])+bm),key=lambda s:(len(s),s))
def pack(t,diag,rec,val):
    if not t:return b''
    out=b'CAT1'+bytes([t])+sig(diag)+var(len(rec))
    for Q,K,e in rec:out+=indices(Q)+indices(K)+sig(e)
    out+=var(len(val))
    for v,row in sorted(val.items()):
        pairs=[(i,int(t)) for i,t in enumerate(row) if t]
        assert sum(t for i,t in pairs)==255
        out+=bytes([v])+var(len(pairs))+b''.join(bytes([i,t]) for i,t in pairs)
    return out
def unpack(b):
    if not b:return 0,0,[],{}
    if b[:4]!=b'CAT1':raise ValueError('magic')
    i=4
    def byte():
        nonlocal i
        if i>=len(b):raise ValueError('truncated')
        c=b[i];i+=1;return c
    def ui():
        a=0;j=0
        while True:
            x=byte();a|=(x&127)<<j
            if x<128:return a
            j+=7
    def si():
        e=ui();return (e//2 if not e%2 else -(e//2)-1)
    def ids():
        k=byte()
        if k==2:
            s=int.from_bytes(bytes(byte() for _ in range(33)),'little')
            if s>>257:raise ValueError('mask')
            return {i for i in range(257) if (s>>i)&1}
        if k>1:raise ValueError('mask tag')
        z={ui() for _ in range(ui())}
        if not z<=set(range(257)):raise ValueError('index')
        return z if not k else set(range(257))-z
    t=byte();e=si();r=[(ids(),ids(),si()) for _ in range(ui())];v={}
    for _ in range(ui()):
        k=byte();z=[0]*256
        for _ in range(ui()):x=byte();z[x]=byte()
        if sum(z)!=255:raise ValueError('tickets')
        v[k]=z
    if i!=len(b):raise ValueError('trailing')
    return t,e,r,v
def matrix(diag,rec):
    w=[]
    for q in range(257):
        E=[diag*int(q==k)+sum(e for Q,K,e in rec if q in Q and k in K) for k in range(257)]
        lo=min(E);w.append(tuple(1<<(e-lo) for e in E)) # Row gauge cancels exactly
    return w
class CatLM:
 def __init__(self,source,wire):
    self.B=source;self.t,e,r,self.v=unpack(wire)
    # Distinct normalized query rows are interchangeable at inference.
    rows=matrix(e,r) if self.t else [(1,)*257]*257;idx={};self.qid=[idx.setdefault(z,len(idx)) for z in rows]
    self.w=list(idx);self.n=len(idx);self.reset()
 def reset(self):
    self.B.reset();self.q=256;self.h=[[0]*256 for _ in range(self.n)];self.d=[0]*self.n;self.length=0
 def raw(self,y):
    p=self.B.mass(y);j=self.qid[self.q];z=self.d[j]
    if not self.t or not z:return p,65536
    return (256-self.t)*p*255*z+self.t*65536*self.h[j][y],256*65536*255*z
 def dist(self):return [Fraction(*self.raw(y)) for y in range(256)]
 def observe(self,y):
    if self.t:
        col=self.v.get(y);v=[(a,c) for a,c in enumerate(col) if c] if col is not None else [(y,255)]
        for j,w in enumerate(self.w):
            n=w[self.q];self.d[j]+=n
            for a,c in v:self.h[j][a]+=n*c
    self.B.observe(y);self.q=y;self.length+=1

class FactoredCatLM:
 """Implicit equality correction instead of materializing all equality-distinct rows.
 q-class histograms + one exact map per historically observed raw key if diagonal active.
 """
 def __init__(self,source,wire):
    self.B=source;self.t,diag,rec,val=unpack(wire);self.dig=diag
    self.l=1<<max(0,-diag);self.delta=(1<<max(0,diag))-self.l
    rows=matrix(0,rec) if self.t else [(1,)*257]*257;idx={};self.qid=[idx.setdefault(z,len(idx)) for z in rows];self.w=list(idx)
    self.v={i:[(y,t) for y,t in enumerate(r) if t] for i,r in val.items()};self.reset()
 def reset(self):
    self.B.reset();self.q=256;self.h=[[0]*256 for z in self.w];self.d=[0]*len(self.w);self.rawh={};self.rawd={};self.length=0
 def raw(self,y):
    p=self.B.mass(y);q=self.q;j=self.qid[q];kk=self.delta*self.w[j][q]
    z=self.l*self.d[j]+kk*self.rawd.get(q,0)
    if not z or not self.t:return p,65536
    n=self.l*self.h[j][y]+kk*self.rawh.get(q,{}).get(y,0)
    return (256-self.t)*p*255*z+self.t*65536*n,256*65536*255*z
 def dist(self):return [Fraction(*self.raw(y)) for y in range(256)]
 def observe(self,y):
    if self.t:
        q=self.q;v=self.v.get(y,((y,255),))
        if self.dig:
            r=self.rawh.setdefault(q,{});self.rawd[q]=self.rawd.get(q,0)+1
            for a,c in v:r[a]=r.get(a,0)+c
        for j,w in enumerate(self.w):
            n=w[q];self.d[j]+=n
            for a,c in v:self.h[j][a]+=n*c
    self.B.observe(y);self.q=y;self.length+=1
