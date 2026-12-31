"""Portable exact raw-prefix decoder of RLP1/RGT1, ETR1 and EMP1 providers.
No tactic, labels, source metadata or target lengths; shared CGM1 byte law.
External framing resets documents; FF begins provided source-conditioned target,
FE closes that target. Native source only sees raw past bytes.
"""
from fractions import Fraction as F
from pathlib import Path
import struct,collections,sys,math
import lean_source_abi as S
import shared_decode as B
D,C,I,R,T,J=range(6)
Z=1<<64
def unpack(cp):
 if cp[:4]!=b'LER1':return cp,b''
 a,b=struct.unpack_from('<II',cp,4);assert len(cp)==12+a+b
 return cp[12:12+a],cp[12+a:]
def readedit(cp):
 assert cp[:4]==b'ETR1';g,f,j=cp[4:7];assert g and f&1==j and j<2 and f<4
 n=struct.unpack_from('<H',cp,7)[0]
 def row(p):
  a=[k for v in cp[p:p+3]for k in (1+(v&15),1+(v>>4))]
  if not j:a[J]=0
  return a,p+3
 default,p=row(9);e=cp[p];p+=1;end=[0,0,1+(e&15),0,1+(e>>4),0];over={}
 if f&2:
  for _ in range(n):
   k=cp[p]or 256;p+=1;r,p=row(p)
   for b in cp[p:p+k]:assert b not in over;over[b]=r
   p+=k
 else:
  for _ in range(n):
   b=cp[p];assert b not in over;r,p=row(p+1);over[b]=r
 assert p==len(cp)
 return g,default,end,over
class Base:
 def __init__(self,cp):
  r,g=B.parse(cp);self.m,_=B.compile_ac(r,g);self.best={};self.reset()
 def reset(self):self.state=self.m['root'];self.bos=True
 def row(self):return self.m['bos'] if self.bos else self.m['oq'][self.m['out'][self.state]]
 def num(self,y):
  q=self.row();n=1
  for k,b in B.PATH[y]:
   c=int(q[k]);n*=c if b else 256-c
  return n
 def vec(self):return [F(v,Z)for v in B.numerators(bytes(self.row()))]
 def argmax(self):
  k=-1 if self.bos else int(self.m['out'][self.state])
  if k not in self.best:
   v=B.numerators(bytes(self.row()));self.best[k]=max(range(256),key=lambda y:(v[y],-y))
  return self.best[k]
 def observe(self,y):self.state=int(self.m['go'][self.state,y]);self.bos=False
class Raw:
 def prob(self,b,y):return b
 def vec(self,B):return B[:]
 def advance(self,b,y):pass
class Literal:
 def __init__(self,text):assert text and text[-1]==254 and 254 not in text[:-1];self.text=text;self.at=0
 def prob(self,b,y):return F(int(self.at<len(self.text)and y==self.text[self.at]))
 def vec(self,B):
  assert self.at<len(self.text);p=[F(0)]*256;p[self.text[self.at]]=F(1);return p
 def advance(self,b,y):assert self.prob(b,y);self.at+=1
class Local:
 def __init__(self,x,tree):
  self.source=S.Source(x);self.tree=tree
 def state(self):
  f,C=self.source.info();return F(S.gate(self.tree,f),256),C
 def prob(self,b,y):
  g,C=self.state();return (1-g)*b+g*F(C.get(y,0),sum(C.values()))
 def vec(self,B):
  g,C=self.state();den=sum(C.values());return [(1-g)*b+g*F(C.get(y,0),den)for y,b in enumerate(B)]
 def advance(self,b,y):self.source.observe(y)
class Edit:
 def __init__(self,x,df,end,ov):
  assert all(b<254 for b in x);self.x=x;self.m=len(x)
  self.r=[tuple(F(v,sum(row))for v in row)for row in [ov.get(b,df)for b in x]+[end]]
  self.p=[F(1)]+[F(0)]*self.m
 def closure(self):
  u=self.p[:]
  for i in range(self.m):u[i+1]+=u[i]*self.r[i][D]
  return u
 def law(self):
  u=self.closure();A=sum(v*(r[I]+r[R])for v,r in zip(u,self.r));B=collections.defaultdict(F)
  for j,b in enumerate(self.x):B[b]+=u[j]*(self.r[j][C]+self.r[j][J])
  B[254]+=sum(v*r[T]for v,r in zip(u,self.r));assert A+sum(B.values())==1
  return A,B,u
 def prob(self,b,y):
  A,B,u=self.law();return A*b+B.get(y,0)
 def vec(self,B):
  A,C,u=self.law();return [A*b+C.get(y,0)for y,b in enumerate(B)]
 def advance(self,b,y):
  if y==254:return
  A,H,u=self.law();v=[F(0)]*(self.m+1);j=F(0);occ=[]
  for i,r in enumerate(self.r):
   v[i]+=u[i]*r[I]*b
   if i<self.m:
    v[i+1]+=u[i]*r[R]*b
    if self.x[i]==y:occ.append(i+1);v[i+1]+=u[i]*r[C];j+=u[i]*r[J]
  if j:
   assert occ
   for i in occ:v[i]+=j/len(occ)
  q=A*b+H.get(y,0);assert sum(v)==q and q>0;self.p=[v0/q for v0 in v]
class Mix:
 def __init__(self,models,weights):self.m=models;self.w=list(weights);assert all(v>=0 for v in self.w)and sum(self.w)==1
 def prob(self,b,y):return sum(w*m.prob(b,y)for w,m in zip(self.w,self.m)if w)
 def vec(self,B):
  out=[F(0)]*256
  for w,m in zip(self.w,self.m):
   if w:
    v=m.vec(B)
    for y,p in enumerate(v):out[y]+=w*p
  return out
 def advance(self,b,y):
  p=[w*m.prob(b,y)if w else F(0)for w,m in zip(self.w,self.m)];s=sum(p);assert s>0
  for w,m in zip(p,self.m):
   if w:m.advance(b,y)
  self.w=[v/s for v in p]
def native(source,w):
 if not w:return Raw()
 if w[:4]in(b'RLP1',b'RGT1'):
  t,b,y=S.readwire(w);local=Local(source,t)
  return Mix([local,Literal(y)],[1-F(b,256),F(b,256)])if b else local
 if w[:4]==b'ETR1':
  # Invalid source framing gets the full original positive raw law.
  if any(v>=254 for v in source):return Raw()
  g,df,end,ov=readedit(w);return Mix([Raw(),Edit(source,df,end,ov)],[1-F(g,256),F(g,256)])
 if w[:4]==b'EMP1':
  if any(v>=254 for v in source):return native(source,w[9:9+struct.unpack_from('<H',w,5)[0]])
  g=w[4];a,b=struct.unpack_from('<HH',w,5);p=w[9:9+a];q=w[9+a:];assert len(q)==b
  _,df,end,ov=readedit(q);return Mix([native(source,p),Edit(source,df,end,ov)],[1-F(g,256),F(g,256)])
 raise ValueError('native checkpoint')
def affine(m):
 # Exact additive positive law a*B + sparse point masses, independent of B.
 if isinstance(m,Raw):return F(1),{}
 if isinstance(m,Literal):return F(0),{m.text[m.at]:F(1)}
 if isinstance(m,Local):
  g,c=m.state();n=sum(c.values());return 1-g,{y:g*F(v,n)for y,v in c.items()if g}
 if isinstance(m,Edit):
  a,c,_=m.law();return a,c
 if isinstance(m,Mix):
  a=F(0);c=collections.defaultdict(F)
  for w,z in zip(m.w,m.m):
   if w:
    b,h=affine(z);a+=w*b
    for y,v in h.items():c[y]+=w*v
  return a,c
 raise ValueError('unknown native positive law')
class Decoder:
 def __init__(self,cp):
  b,p=unpack(cp);self.B=Base(b);self.provider=p;self.reset()
 def reset(self):self.B.reset();self.phase=0;self.input=bytearray();self.model=None
 def prob(self,y):
  assert self.phase<2;b=F(self.B.num(y),Z)
  return b if not self.phase else self.model.prob(b,y)
 def vector(self):
  assert self.phase<2;b=self.B.vec();v=b if not self.phase else self.model.vec(b)
  assert min(v)>0 and sum(v)==1
  return v
 def observe(self,y):
  assert self.phase<2;b=F(self.B.num(y),Z)
  if not self.phase:
   p=b
   if y==255:self.phase=1;self.model=native(bytes(self.input),self.provider)
   else:self.input.append(y)
  else:
   p=self.model.prob(b,y);self.model.advance(b,y)
   if y==254:self.phase=2
  self.B.observe(y);return p
 def greedy(self):
  b=self.B.argmax()
  if not self.phase:return b
  a,c=affine(self.model);S=set(c);S.add(b);S.add(0)
  return max(S,key=lambda y:(a*F(self.B.num(y),Z)+c.get(y,0),-y))
def fresh(cp,source):
 d=Decoder(cp)
 for y in source+b'\xff':d.observe(y)
 return d

