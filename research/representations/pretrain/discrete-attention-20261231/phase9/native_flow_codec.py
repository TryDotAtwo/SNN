"""Portable raw native-flow LM: complete WB counts, marker set, dyadic base rate, sparse arbiter and raw-prefix memory rules. No raw corpus."""
import struct,zlib,random,collections,json,base64
from collections import defaultdict,Counter
def wire(mode,entries):
    if not entries:return b''
    op={'base':1,'cache':2,'pair':3}[mode]
    return bytes([op])+len(entries).to_bytes(2,'big')+b''.join(int(k).to_bytes(2 if mode=='pair' else 1,'big')+bytes([v]) for k,v in sorted(entries.items()))
def exact_back(rows,h):
    n,_,c=rows[()];v=[2*c[x]+1 for x in range(256)];d=sum(v)
    for key in (h[-1:],h):
        if key in rows:
            n,k,c=rows[key];v=[d*c[x]+k*b for x,b in enumerate(v)];d*=n+k
    return tuple(v),d
def next_counts(tab,s):
    c=Counter()
    for (word,m),n in tab.items():
        if word.startswith(s):c[word[len(s)] if len(word)>len(s) else m]+=n
    return c
def var(n):
 out=bytearray()
 while n>=128:out.append((n&127)|128);n>>=7
 out.append(n);return bytes(out)
def pack(B,D,r,mode,entries):
 b=bytearray(b'NFT1');b+=bytes([r]);b+=var(len(D))+bytes(sorted(D));b+=var(len(B))
 for ctx,(n,k,c) in sorted(B.items()):
    b+=bytes([len(ctx)]);b+=b''.join(var(x) for x in ctx)+var(k)
    for x,a in sorted(c.items()):b+=bytes([x])+var(a)
 W=wire(mode,entries) if entries else b''
 return zlib.compress(bytes(b)+var(len(W))+W)
def unpack(blob):
 a=memoryview(zlib.decompress(blob));assert bytes(a[:4])==b'NFT1';pos=4
 def octet():
    nonlocal pos
    v=int(a[pos]);pos+=1;return v
 def varint():
    x=0;i=0
    while True:
        v=octet();x|=(v&127)<<i
        if v<128:return x
        i+=7
 r=octet();D=set(octet() for _ in range(varint()));B={}
 for _ in range(varint()):
    h=tuple(varint() for _ in range(octet()));c=Counter()
    for _ in range(varint()):
        x=octet();c[x]=varint()
    B[h]=sum(c.values()),len(c),c
 n=varint();mode='off';entries={}
 if n:
    end=pos+n;mode={1:'base',2:'cache',3:'pair'}[octet()];l=octet()*256+octet()
    for _ in range(l):
        j=octet();j=(j*256+octet()) if mode=='pair' else j;entries[j]=octet()
    assert pos==end
 assert pos==len(a)
 return B,D,r,mode,entries
def drawint(counts,total,rng):
 v=rng.randrange(total)
 for x,n in counts:
    v-=n
    if v<0:return x
 raise AssertionError('bad mass')
class LM:
 def __init__(self,blob):
    self.B,self.D,self.r,self.mode,self.entries=unpack(blob);self.bgs={};self.reset()
 def reset(self):
    self.h=(256,256);self.s=b'';self.prev=None;self.tab=defaultdict(Counter)
 def base(self):
    if self.h not in self.bgs:self.bgs[self.h]=exact_back(self.B,self.h)
    return self.bgs[self.h]
 def cache(self):
    return next_counts(self.tab.get(self.prev,{}),self.s) if self.prev is not None else {}
 def sources(self):return self.base(),self.cache()
 def sample(self,rng):
    C=self.cache()
    def P():
        w,d=self.base();return drawint(enumerate(w),d,rng)
    if not C:return P()
    z=sum(C.values());c=lambda:drawint(C.items(),z,rng)
    if self.mode=='off':return c() if rng.randrange(256)<self.r else P()
    if self.mode=='base':
        x=P();return c() if rng.randrange(256)<self.entries.get(x,self.r) else x
    if self.mode=='cache':
        y=c();return y if rng.randrange(256)<self.entries.get(y,self.r) else P()
    x=P();y=c();return y if rng.randrange(256)<self.entries.get(x*256+y,self.r) else x
 def probabilities(self):
    (w,d),C=self.sources();p=[n/d for n in w];q=p[:];z=sum(C.values())
    if z:
        # Transparent slow independent full-pair probability reference serving all arbiter modes.
        for i,pi in enumerate(p):
            for j,n in C.items():
                if i==j:continue
                k=i if self.mode=='base' else (j if self.mode=='cache' else i*256+j)
                a=pi*(n/z)*self.entries.get(k,self.r)/256;q[i]-=a;q[j]+=a
    return q
 def observe(self,x):
    if x in self.D:
        if self.s:
            if self.prev is not None:self.tab[self.prev][self.s,x]+=1
            self.prev=self.s
        self.s=b''
    else:self.s+=bytes([x])
    self.h=(self.h[-1],x)

 def sample_compiled(self,rng):
    """Cache-indexed checkpoint only: exact compiled gates; returns sample and (P draws,C draws,cache lookups).
    CPU table lookups/history do not disappear when C draws drop. Other arbiter forms retain explicit fallback.
    """
    if self.mode!='cache':raise ValueError('cache-only compiler requires that mode')
    def P():
        w,d=self.base();return drawint(enumerate(w),d,rng)
    if self.prev not in self.tab:return P(),(1,0,0)
    # One gate uniform, shared between inexpensive guard stages and the final acceptance.
    u=rng.randrange(256);G=max([self.r,*self.entries.values()])
    if u>=G:return P(),(1,0,0)
    C=self.cache()
    if not C or u>=max(self.entries.get(j,self.r) for j in C):return P(),(1,0,1)
    y=drawint(C.items(),sum(C.values()),rng)
    if u<self.entries.get(y,self.r):return y,(0,1,1)
    return P(),(1,1,1)
