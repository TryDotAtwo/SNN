"""Exact portable WGA1/WQB1 logic for one raw table and question.
No per-query labels, supplied SQL, external executor or prior answers.
"""
from fractions import Fraction as Q
from collections import defaultdict,Counter
import struct,heapq,hashlib,json,math
from pathlib import Path
from wtq_grouped_attention import Table,tokens,FEATURES
class Cursor:
 def __init__(self,b):self.b=bytes(b);self.i=0
 def take(self,n):a=self.b[self.i:self.i+n];assert len(a)==n;self.i+=n;return a
 def u(self,n):return int.from_bytes(self.take(n),'little')
 def done(self):assert self.i==len(self.b)
class RawBase:
 def __init__(self,b):
  c=Cursor(b);assert c.take(4)==b'WQB1';self.C=[];self.N=[];self.cache={}
  for j in range(257):
   D={c.u(2):c.u(4)for _ in range(c.u(2))};assert all(k<=256 and n>0 for k,n in D.items());self.C.append(D);self.N.append(2*sum(D.values())+257)
  c.done();self._mode=None
 def token(self,p,y):return Q(2*self.C[p].get(y,0)+1,self.N[p])
 def p(self,s):
  if s not in self.cache:
   a=Q(1);p=256
   for x in tuple(s)+(256,):a*=self.token(p,x);p=x
   self.cache[s]=a
  return self.cache[s]
 def mode(self):
  if self._mode is not None:return self._mode
  # All transitions ≤1, exact max-product Dijkstra; no repeated state's cycle
  # can improve a path, EOS is state257. Strict ties retain prior path.
  B=[Q(0)]*258;B[256]=Q(1);P=[None]*258;H=[(-Q(1),256)]
  while H:
   a,u=heapq.heappop(H);a=-a
   if a!=B[u]:continue
   if u==257:break
   for y in range(257):
    v=257 if y==256 else y;z=a*self.token(u,y)
    if z>B[v]:B[v]=z;P[v]=(u,y);heapq.heappush(H,(-z,v))
  z=[];v=257
  while v!=256:
   u,y=P[v]
   if y!=256:z.append(y)
   v=u
  self._mode=bytes(z[::-1]);return self._mode
class Model:
 def __init__(self,base,model):
  self.B=RawBase(base);r=Cursor(model);assert r.take(4)==b'WGA1';H,F=r.u(1),r.u(1);assert H==2 and F==len(FEATURES);a=r.take((H*F+1)//2);z=[]
  for x in a:z.extend((x&15,(x>>4)&15))
  z=[x-7 for x in z[:H*F]];assert all(-7<=x<=7 for x in z);self.heads=[z[h*F:(h+1)*F]for h in range(H)];P=r.u(1);self.k=[r.u(2)];self.programs=[]
  for _ in range(P):
   h,n=r.u(1),r.u(1);p=(h,)+tuple(divmod(r.u(1),H)for j in range(n));assert h<H and all(t<3 and j<H for t,j in p[1:]);self.programs.append(p);self.k.append(r.u(2))
  assert sum(self.k)==256 and self.k[0]>0;self.features=[]
  for _ in range(r.u(4)):
   w=r.take(r.u(2)).decode();j,s=r.u(1),r.u(1);assert j<len(self.k)and s in (0,1);self.features.append((w,j,1 if s else -1))
  r.done()
 def prior(self,Qwords):
  e=[0]*len(self.k)
  for w,j,s in self.features:
   if w in Qwords:e[j]+=s
  m=min(e);a=[k<<(x-m)for k,x in zip(self.k,e)];z=sum(a);return [Q(x,z)for x in a]
 def setup(self,table,q):
  T=Table(table);F,W=T.features(q);s=[[sum(x*y for x,y in zip(f,h))for f in F]for h in self.heads];groups=[[[r*T.C+c for c in range(T.C)]for r in range(T.R)],[[r*T.C+c for r in range(T.R)]for c in range(T.C)],[[]for _ in range(T.E)]]
  for i,g in enumerate(T.eq):groups[2][g].append(i)
  return T,s,groups,self.prior(W)
 @staticmethod
 def normalized(s,G):
  a=[Q(0)]*len(s)
  for g in G:
   e=min(s[i]for i in g);w=[1<<(s[i]-e)for i in g];z=sum(w)
   for i,x in zip(g,w):a[i]=Q(x,z)
  return a
 def native(self,T,s,G):
  N=len(T.val);W={};M={}
  def weights(h,r):
   if (h,r)not in W:W[h,r]=self.normalized(s[h],[list(range(N))]if r<0 else G[r])
   return W[h,r]
  def mass(p):
   if p in M:return M[p]
   if len(p)==1:m=weights(p[0],-1)
   else:
    r,h=p[-1];x=mass(p[:-1]);w=weights(h,r);m=[Q(0)]*N
    for a in G[r]:
     z=sum(x[i]for i in a)
     for i in a:m[i]=z*w[i]
   assert sum(m)==1;M[p]=m;return m
  return [mass(p)for p in self.programs]
 def exact(self,table,q):
  T,s,G,a=self.setup(table,q);M=self.native(T,s,G);P=defaultdict(Q)
  for i,y in enumerate(T.val):P[y]+=sum(w*m[i]for w,m in zip(a[1:],M))
  assert sum(P.values())+a[0]==1
  return P,a[0]
 def probability(self,table,q,y):P,b=self.exact(table,q);return P[y]+b*self.B.p(y)
 def predict(self,table,q):
  P,b=self.exact(table,q);P.setdefault(self.B.mode(),Q(0));return max(sorted(P),key=lambda s:P[s]+b*self.B.p(s))
 def interval(self,table,q,y,S):
  T,s,G,a=self.setup(table,q);Y=[i for i,x in enumerate(T.val)if x==y];base=a[0]*self.B.p(y)
  if not Y:return base,base
  N=len(T.val);W={};M={}
  def weights(h,r):
   if (h,r)not in W:
    x=s[h];G0=[list(range(N))]if r<0 else G[r];lo=[0]*N;hi=[0]*N
    for g in G0:
     e=min(x[i]for i in g);v=[1<<(x[i]-e)for i in g];z=sum(v)
     for i,n in zip(g,v):lo[i]=S*n//z;hi[i]=(S*n+z-1)//z
    W[h,r]=(lo,hi)
   return W[h,r]
  def mass(p):
   if p in M:return M[p]
   if len(p)==1:m=weights(p[0],-1)
   else:
    r,h=p[-1];l,u=mass(p[:-1]);wl,wu=weights(h,r);x=[0]*N;z=[0]*N
    for g in G[r]:
     A=sum(l[i]for i in g);B=sum(u[i]for i in g)
     for i in g:x[i]=A*wl[i]//S;z[i]=(B*wu[i]+S-1)//S
    m=x,z
   M[p]=m;return m
  a0=a1=base
  for p,w in zip(self.programs,a[1:]):
   l,u=mass(p);a0+=w*Q(sum(l[i]for i in Y),S);a1+=w*Q(sum(u[i]for i in Y),S)
  return a0,min(Q(1),a1)
def pack(base,module):return b'WGT1'+struct.pack('<II',len(base),len(module))+base+module
def load(cp):
 assert cp[:4]==b'WGT1';a,b=struct.unpack_from('<II',cp,4);assert 12+a+b==len(cp);return Model(cp[12:12+a],cp[12+a:])
