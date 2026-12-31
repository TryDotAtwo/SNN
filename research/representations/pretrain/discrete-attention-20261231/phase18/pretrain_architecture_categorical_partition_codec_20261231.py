"""CPA1 portable normalized categorical softmax; predecessor-symbol abstraction learned, not fixed words."""
from fractions import Fraction
def var(n):
    z=bytearray()
    while n>=128:z.append(128|(n&127));n>>=7
    z.append(n);return bytes(z)
def group(g):
    g=list(sorted(g));k=len(g)
    if k<=1:return b''
    a=b's'+var(k)+b''.join(var(x) for x in g);b=b'b'+sum(1<<x for x in g).to_bytes(33,'little')
    return min((a,b),key=lambda w:(len(w),w))
def groupcost(parts):
    p=[g for g in parts if len(g)>1];return len(var(len(p)))+sum(len(group(g)) for g in p)
def pack_part(t,e,K,V):
    if not t:return b''
    w=b'CPA1'+bytes([t,(e+128)])
    for part in (K,V):
        groups=sorted((tuple(sorted(g)) for g in part if len(g)>1),key=lambda g:g[0])
        w+=var(len(groups))+b''.join(group(g) for g in groups)
    return w
def unpack_part(b):
    if not b:return 0,0,[],[]
    if b[:4]!=b'CPA1':raise ValueError('format')
    n=6
    def byte():
        nonlocal n
        if n>=len(b):raise ValueError('truncated')
        z=b[n];n+=1;return z
    def ui():
        v=0;k=0
        while True:
            x=byte();v|=(x&127)<<k
            if x<128:return v
            k+=7
    parts=[]
    for maxv in (257,256):
        prev=set();groups=[]
        for _ in range(ui()):
            tag=byte()
            if tag==ord('s'):u=[ui() for _ in range(ui())]
            elif tag==ord('b'):
                h=int.from_bytes(bytes(byte() for _ in range(33)),'little');u=[i for i in range(h.bit_length()) if h&(1<<i)]
            else:raise ValueError('group tag')
            z=set(u)
            if len(z)<2 or len(u)!=len(z) or not z<=set(range(maxv)) or prev&z:raise ValueError('partition')
            prev|=z;groups.append(z)
        parts.append(groups)
    if n!=len(b):raise ValueError('trailing')
    return b[4],b[5]-128,*parts
def labels(part,N):
    z=list(range(N))
    for g in part:
        a=min(g)
        for u in g:z[u]=a
    return z
class PartLM:
 def __init__(self,source,wire):
    self.B=source;self.t,e,k,v=unpack_part(wire);self.K=labels(k,257);self.V=labels(v,256)
    self.l=1<<max(-e,0);self.delta=(1<<max(e,0))-self.l
    self.G=[]
    for row in source.e:
        z=[0]*256
        for y,w in enumerate(row):z[self.V[y]]+=1+256*w
        self.G.append(z)
    self.reset()
 def reset(self):
    self.B.reset();self.q=256;self.n=0;self.cc={};self.g={};self.v={}
 def raw(self,y):
    b=self.B.mass(y)
    if not self.t or not self.n:return b,65536
    k=self.K[self.q];v=self.V[y];d=self.l*self.n+self.delta*self.cc.get(k,0)
    n=self.l*self.v.get(v,0)+self.delta*self.g.get(k,{}).get(v,0);p=self.G[self.B.state][v]
    return (256-self.t)*b*d*p+self.t*65536*n*b,256*65536*d*p
 def dist(self):return [Fraction(*self.raw(y)) for y in range(256)]
 def observe(self,y):
    if self.t:
        k=self.K[self.q];v=self.V[y];self.cc[k]=self.cc.get(k,0)+1;self.v[v]=self.v.get(v,0)+1
        g=self.g.setdefault(k,{});g[v]=g.get(v,0)+1
    self.B.observe(y);self.q=y;self.n+=1
