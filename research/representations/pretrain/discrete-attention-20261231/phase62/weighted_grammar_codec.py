"""Portable raw weighted phrase grammar (WGR1), exact WGT1 derived table.
Source-only. Hard disjoint learned byte typing is a compact admitted route,
not a restriction on the general rational emission grammar.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from collections import Counter
from math import gcd
from functools import reduce,lru_cache
import struct
from binary_composition_learning import Model,uv,readuv,normalize
from weighted_composition_chart import Weighted
from weighted_grammar_renewal import Grammar

@dataclass
class RawGrammar:
 W:Weighted
 types:tuple
 tickets:tuple
 lengths:dict
 gate:tuple
 def pack(self):
    C=len(self.W.model.symbols)
    assert len(self.types)==len(self.tickets)==256 and set(self.types)==set(range(C)) and min(self.tickets)>0
    # Actual bit-packed type assignment for every byte. Tickets reduced
    # inside each type; all supports jointly cover the full raw alphabet.
    width=(C-1).bit_length();v=sum(x<<(width*i)for i,x in enumerate(self.types))
    T=list(self.tickets)
    for c in range(C):
      ix=[i for i,x in enumerate(self.types)if x==c];g=reduce(gcd,(T[i]for i in ix))
      for i in ix:T[i]//=g
    a,b=self.gate;g=gcd(a,b);assert a>0 and b>0
    h=reduce(gcd,self.lengths.values());assert min(self.lengths)>0 and min(self.lengths.values())>0
    w=self.W.wire();return b'WGR1'+uv(len(w))+w+v.to_bytes((256*width+7)//8,'little')+b''.join(uv(x)for x in T)+uv(len(self.lengths))+b''.join(uv(k)+uv(n//h)for k,n in sorted(self.lengths.items()))+uv(a//g)+uv(b//g)
 @classmethod
 def read(cls,z):
    if z[:4]!=b'WGR1':raise ValueError('magic')
    n,p=readuv(z,4);W=Weighted.read(z[p:p+n]);p+=n;C=len(W.model.symbols);width=(C-1).bit_length()
    n=(width*256+7)//8;v=int.from_bytes(z[p:p+n],'little');p+=n;types=tuple((v>>(width*i))&((1<<width)-1)for i in range(256));T=[]
    for i in range(256):x,p=readuv(z,p);T.append(x)
    n,p=readuv(z,p);L={}
    for _ in range(n):k,p=readuv(z,p);x,p=readuv(z,p);assert k not in L;L[k]=x
    a,p=readuv(z,p);b,p=readuv(z,p);A=cls(W,types,tuple(T),L,(a,b))
    if p!=len(z)or A.pack()!=z:raise ValueError('noncanonical')
    return A
 def emission(self):
    S=Counter()
    for c,n in zip(self.types,self.tickets):S[c]+=n
    return tuple(F(n,S[c])for c,n in zip(self.types,self.tickets))

def mant(q,up):
    q=F(q)
    if q==0:return (0,0)
    if q<0:raise ValueError('positive law')
    n,d=q.numerator,q.denominator;e=n.bit_length()-d.bit_length()-63
    if e>=0:a,b=n,d<<e
    else:a,b=n<<(-e),d
    m,r=divmod(a,b)
    while m<1<<63:e-=1;a*=2;m,r=divmod(a,b)
    if up and r:m+=1
    if m==1<<64:m=1<<63;e+=1
    assert 1<<63<=m<1<<64
    return m,e
def enc(q):
    a,e=mant(q,False);b,f=mant(q,True);return struct.pack('<QqQq',a,e,b,f)
def compile_table(A,byte_cap):
    A=RawGrammar.read(A.pack());C=len(A.W.model.symbols);K=max(A.lengths)
    size=4+32+256*40+64*sum(C**k for k in range(1,K+1))
    if size>byte_cap:return None,dict(route='table refusal',needed=size,cap=byte_cap)
    # Identity emissions over types. General base/latent emission grammar
    # can use the same recurrence with arbitrary proper emission rows.
    M=A.W.model;root=[F(1,C)]*C;h={k:F(n,sum(A.lengths.values()))for k,n in A.lengths.items()}
    T=tuple(tuple(tuple(F(2)**A.W.exponents.get((a,b),0)*v for v in M.law(a,b))for b in range(C))for a in range(C))
    @lru_cache(None)
    def inside(w):
      if len(w)==1:return tuple(F(1)if w[0]<0 else F(int(w[0]==j))for j in range(C))
      z=[F(0)]*C
      for i in range(1,len(w)):
        X,Y=inside(w[:i]),inside(w[i:])
        for a in range(C):
          for b in range(C):
            q=X[a]*Y[b]
            if q:
              for j,v in enumerate(T[a][b]):z[j]+=q*v
      return tuple(z)
    def mass(w):return sum(a*b for a,b in zip(root,inside(tuple(w))))
    Z={n:mass((-1,)*n)for n in h};a,b=A.gate
    out=bytearray(b'WGT1'+struct.pack('<QQQQ',C,K,a,b))
    for t,e in zip(A.types,A.emission()):out+=struct.pack('<Q',t)+enc(e)
    for k in range(1,K+1):
      for w in product(range(C),repeat=k):
        c=h[k]*mass(w)/Z[k]if k in h else F(0)
        p=sum(h[n]*mass(w+(-1,)*(n-k))/Z[n]for n in h if n>k)
        out+=enc(c)+enc(p)
    assert len(out)==size
    return bytes(out),dict(route='complete compiled type phrase table',bytes=size,memo_cells=inside.cache_info().currsize)
if __name__=='__main__':
 W=Weighted(Model((b'0',b'1'),normalize((1,1)),{(1,0):(0,2,(0,3))}),{(0,1):2,(1,0):-1})
 A=RawGrammar(W,tuple(i%2 for i in range(256)),tuple(1+(i%5)for i in range(256)),{2:1,3:2},(3,2))
 X=RawGrammar.read(A.pack());assert X.pack()==A.pack()
 z,s=compile_table(X,100000);print(s);assert z
