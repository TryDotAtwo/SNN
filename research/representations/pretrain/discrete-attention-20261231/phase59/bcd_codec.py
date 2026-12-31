"""BCD1/BCS1 proper finite composition rules with shared categorical
probability codebook. BCA2 spike/dense plus genuine sparse proper
base+multi-spike. Actual canonical occupancy reference tail."""
from fractions import Fraction as F
from collections import Counter
from math import gcd,lcm,comb,prod
from functools import reduce
from dataclasses import dataclass
from ctw_dict_codec import width,nbytes,encode_tail,decode_tail,layout
from ctw_mdl import uv,vi,ul
SPK,DENSE,SPARSE,REF=0,1,2,3

def proper(q,C=None):
 q=tuple(map(F,q))
 if C is not None and len(q)!=C or not q or min(q)<=0 or sum(q)!=1:raise ValueError("proper categorical row")
 return q
def reduced(q):
 d=1
 for a in q:d=lcm(d,a.denominator)
 z=[int(a*d)for a in q];g=reduce(gcd,z);return tuple(a//g for a in z)
def dyadic(x):
 d=1
 for a in x:d=lcm(d,F(a).denominator)
 return d.bit_length()-1 if not d&(d-1)else None
def support_rank(S):
 return sum(comb(x,j)for j,x in enumerate(S,1))
def support_unrank(C,s,r):
 if not 0<=s<=C or not 0<=r<comb(C,s):raise ValueError("support rank")
 V=[0]*s;h=C
 for i in range(s,0,-1):
  l=i-1;u=h
  while l+1<u:
   m=(l+u)//2
   if comb(m,i)<=r:l=m
   else:u=m
  V[i-1]=l;r-=comb(l,i);h=l
 assert not r;return tuple(V)
def pack_bits(t,k):
 if any(type(x)!=int or not 0<=x<1<<k for x in t):raise ValueError("ticket width")
 z=sum(x<<(k*j)for j,x in enumerate(t));return z.to_bytes(nbytes(len(t)*k),"little")
def read_bits(w,i,n,k):
 B=nbytes(n*k)
 if i+B>len(w):raise ValueError("ticket field")
 x=int.from_bytes(w[i:i+B],"little")
 if x>>(n*k):raise ValueError("ticket padding")
 return tuple((x>>(k*j))&((1<<k)-1)for j in range(n)),i+B
def dense_fee(C,k):return 1+ul(k)+nbytes((C-1)*k)
def spike_fee(C,k,y):return 1+ul(k)+ul(y)+nbytes(k)
def sparse_fee(C,k,s):return 1+ul(k)+ul(s)+nbytes(width(comb(C,s)))+nbytes(s*k)
def row_law(base,mode,k,t):
 C=len(base);D=1<<k
 if k<1:raise ValueError("precision")
 if mode==DENSE:
  if len(t)!=C or any(type(x)!=int or x<=0 for x in t)or sum(t)!=D:raise ValueError("dense tickets")
  return tuple(F(x,D)for x in t)
 if mode==SPK:S=(t[0],);V=(t[1],)
 elif mode==SPARSE:S,V=t
 else:raise ValueError("mode")
 if len(S)!=len(V)or not 1<=len(S)<C or tuple(S)!=tuple(sorted(set(S)))or any(type(y)!=int or not 0<=y<C for y in S)or any(type(v)!=int or v<=0 for v in V)or sum(V)>=D:raise ValueError("sparse tickets")
 if mode==SPARSE and len(S)<2:raise ValueError("multi-spike support")
 u=D-sum(V);q=[F(u,D)*x for x in base]
 for y,v in zip(S,V):q[y]+=F(v,D)
 return tuple(q)
def row_serial(mode,k,t,C):
 out=bytearray(bytes([mode])+uv(k))
 if mode==DENSE:out+=pack_bits(t[:-1],k)
 elif mode==SPK:out+=uv(t[0])+pack_bits((t[1],),k)
 elif mode==SPARSE:
  S,V=t;s=len(S);out+=uv(s)+support_rank(S).to_bytes(nbytes(width(comb(C,s))),"little")+pack_bits(V,k)
 else:raise ValueError("mode")
 return bytes(out)
def row_wire(base,q):
 q=proper(q,len(base));C=len(base)
 if q==base:return b""
 R=[];k=dyadic(q)
 if k is not None and k>=1:
  t=tuple(int(x*(1<<k))for x in q);R.append(row_serial(DENSE,k,t,C))
 # Proper sparse support implies unique base mass min_y q_y/B_y,
 # because at least one output category receives zero added ticket.
 a=min(x/b for x,b in zip(q,base));z=tuple(x-a*b for x,b in zip(q,base));S=tuple(i for i,x in enumerate(z)if x)
 k=dyadic((a,*z))
 if k is not None and k>=1 and 0<a<1 and 1<=len(S)<C:
  V=tuple(int(z[y]*(1<<k))for y in S)
  R.append(row_serial(SPK,k,(S[0],V[0]),C)if len(S)==1 else row_serial(SPARSE,k,(S,V),C))
 if not R:raise ValueError("row not in declared dyadic/sparse codec")
 return min(R,key=lambda x:(len(x),x))
def read_row(w,i,base):
 start=i;C=len(base)
 if i>=len(w):raise ValueError("row")
 m=w[i];i+=1;k,i=vi(w,i)
 if k<1:raise ValueError("precision")
 if m==DENSE:
  t,i=read_bits(w,i,C-1,k);t=t+((1<<k)-sum(t),)
 elif m==SPK:
  y,i=vi(w,i);v,i=read_bits(w,i,1,k);t=(y,v[0])
 elif m==SPARSE:
  s,i=vi(w,i)
  if not 2<=s<C:raise ValueError("support")
  B=nbytes(width(comb(C,s)))
  if i+B>len(w):raise ValueError("support field")
  S=support_unrank(C,s,int.from_bytes(w[i:i+B],"little"));i+=B;V,i=read_bits(w,i,s,k);t=(S,V)
 else:raise ValueError("row mode")
 q=row_law(base,m,k,t)
 if row_wire(base,q)!=w[start:i]:raise ValueError("noncanonical row")
 return q,i
def common(symbols,base,magic):
 C=len(symbols);out=bytearray(magic+uv(C))
 if C<2 or len(set(symbols))!=C or any(type(s)!=bytes for s in symbols):raise ValueError("symbols")
 for s in symbols:out+=uv(len(s))+s
 for x in reduced(proper(base,C)):out+=uv(x)
 return bytes(out)
def price(common_bytes,entry_fees,m,active,local):
 if len(entry_fees)!=len(m)or any(c<0 for c in m)or active<sum(m):raise ValueError("code state")
 V=[(f,c)for f,c in zip(entry_fees,m)if c];B=common_bytes+ul(active)+local
 if V:B+=ul(len(V))+1+sum(f for f,c in V)+layout(tuple(c for f,c in V))[1]
 return B
@dataclass
class Model:
 symbols:tuple
 base:tuple
 entries:tuple
 inline:dict # pair id -> proper row
 refs:dict # pair id -> shared ref id
 def law_id(self,p):
  if p in self.refs:return self.entries[self.refs[p]]
  return self.inline.get(p,self.base)
 def law(self,a,b):return self.law_id(a*len(self.symbols)+b)
 def probability(self,o):
  return sum(w*self.law(*p)[o.y]for p,w in o.pairs)
 def compose(self,a,b):
  C=len(self.symbols);a=tuple(map(F,a));b=tuple(map(F,b))
  if len(a)!=C or len(b)!=C or min(a)<0 or min(b)<0 or sum(a)!=1 or sum(b)!=1:raise ValueError("input distributions")
  q=list(self.base)
  for p in self.inline.keys()|self.refs.keys():
   x,y=divmod(p,C);u=a[x]*b[y]
   if u:
    for z,v in enumerate(self.law_id(p)):q[z]+=u*(v-self.base[z])
  assert min(q)>0 and sum(q)==1
  return tuple(q)
 def wire(self):return pack(self.symbols,self.base,self.entries,self.inline,self.refs)
def pack(symbols,base,entries,inline,refs):
 C=len(symbols);base=proper(base,C);E=tuple(proper(w,C)for w in entries)
 if set(inline)&set(refs)or any(type(p)!=int or not 0<=p<C*C for p in inline.keys()|refs.keys()):raise ValueError("pair ids")
 I={p:proper(q,C)for p,q in inline.items()};I={p:q for p,q in I.items()if q!=base};R={}
 for p,j in refs.items():
  if type(j)!=int or not 0<=j<len(E):raise ValueError("reference")
  if E[j]!=base:R[p]=E[j]
 V=tuple(sorted(set(R.values())));J={q:j for j,q in enumerate(V)};R={p:J[q]for p,q in R.items()};mode=0;tail=b"";seq=tuple(R[p]for p in sorted(R))
 m=tuple(Counter(seq)[j]for j in range(len(V)))
 out=bytearray(common(symbols,base,b"BCD1"if V else b"BCS1"));H=len(out)
 if V:
  mode,tail=encode_tail(seq,m);out+=uv(len(V))+bytes([mode])
  for q in V:out+=row_wire(base,q)
 P=I.keys()|R.keys();out+=uv(len(P));local=0
 for p in sorted(P):
  q=uv(p)+(bytes([REF])if p in R else row_wire(base,I[p]));out+=q;local+=len(q)
 out+=tail
 assert len(out)==price(H,tuple(len(row_wire(base,q))for q in V),m,len(P),local)
 return bytes(out)
def unpack(w):
 if w[:4]not in(b"BCD1",b"BCS1"):raise ValueError("magic")
 C,i=vi(w,4);S=[];B=[]
 for _ in range(C):
  n,i=vi(w,i)
  if i+n>len(w):raise ValueError("symbol")
  S.append(w[i:i+n]);i+=n
 for _ in range(C):x,i=vi(w,i);B.append(x)
 if C<2 or min(B)<=0 or reduce(gcd,B)!=1 or len(set(S))!=C:raise ValueError("base/symbols")
 base=tuple(F(x,sum(B))for x in B);E=[];mode=0
 if w[:4]==b"BCD1":
  D,i=vi(w,i)
  if D<1 or i>=len(w):raise ValueError("dictionary")
  mode=w[i];i+=1
  for _ in range(D):q,i=read_row(w,i,base);E.append(q)
  if E!=sorted(set(E)):raise ValueError("dictionary order")
 n,i=vi(w,i);I={};R={};j=-1
 for _ in range(n):
  p,i=vi(w,i)
  if not j<p<C*C or i>=len(w):raise ValueError("pair ids")
  j=p
  if w[i]==REF:
   if not E:raise ValueError("reference without dictionary")
   R[p]=len(R);i+=1
  else:q,i=read_row(w,i,base);I[p]=q
 if E:
  seq,m=decode_tail(w[i:],len(R),len(E),mode);R={p:seq[j]for p,j in R.items()}
 elif i!=len(w):raise ValueError("trailing")
 return Model(tuple(S),base,tuple(E),I,R)
def from_bca(M):
 C=len(M.symbols);return unpack(pack(M.symbols,tuple(M.base),(),{a*C+b:M.rowlaw(z)for(a,b),z in M.rows.items()},{}))

