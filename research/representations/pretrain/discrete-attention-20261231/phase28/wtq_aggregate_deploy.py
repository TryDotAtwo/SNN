"""Exact WGA2 portable aggregate program output distribution and MAP."""
from fractions import Fraction as Q
from collections import defaultdict
from wtq_grouped_deploy import Model as Copy,RawBase,Cursor,pack
from wtq_grouped_attention import FEATURES
from wtq_aggregate import emit_vectors
import struct
class Model(Copy):
 def __init__(self,base,model):
  self.B=RawBase(base);r=Cursor(model);assert r.take(4)==b'WGA2';H,F=r.u(1),r.u(1);assert H==2 and F==len(FEATURES);a=r.take((H*F+1)//2);z=[]
  for x in a:z.extend((x&15,(x>>4)&15))
  z=[x-7 for x in z[:H*F]];assert all(-7<=x<=7 for x in z);self.heads=[z[h*F:(h+1)*F]for h in range(H)];P=r.u(1);self.k=[r.u(2)];self.programs=[];self.em=[]
  for _ in range(P):
   h,n=r.u(1),r.u(1);p=(h,)+tuple(divmod(r.u(1),H)for j in range(n));e=r.u(1);assert e<33 and h<H and all(t<3 and j<H for t,j in p[1:]);self.programs.append(p);self.em.append(e);self.k.append(r.u(2))
  assert sum(self.k)==256 and self.k[0]>0;self.features=[]
  for _ in range(r.u(4)):
   w=r.take(r.u(2)).decode();j,s=r.u(1),r.u(1);assert j<len(self.k)and s in(0,1);self.features.append((w,j,1 if s else -1))
  r.done()
 def exact(self,table,q):
  T,s,G,a=self.setup(table,q);M=self.native(T,s,G);V=emit_vectors(T);P=defaultdict(Q)
  for j,m in enumerate(M):
   for y,p in zip(V[self.em[j]],m):P[y]+=a[j+1]*p
  assert sum(P.values())+a[0]==1;return P,a[0]
 def interval(self,table,q,y,S):
  T,s,G,a=self.setup(table,q);V=emit_vectors(T);base=a[0]*self.B.p(y);N=len(T.val);W={};M={}
  def weights(h,r):
   if (h,r)not in W:
    q=s[h];groups=[list(range(N))]if r<0 else G[r];l=[0]*N;u=[0]*N
    for g in groups:
     e=min(q[i]for i in g);x=[1<<(q[i]-e)for i in g];z=sum(x)
     for i,v in zip(g,x):l[i]=S*v//z;u[i]=(S*v+z-1)//z
    W[h,r]=l,u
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
  for p,e,w in zip(self.programs,self.em,a[1:]):
   Y=[i for i,x in enumerate(V[e])if x==y]
   if not Y:continue
   l,u=mass(p);a0+=w*Q(sum(l[i]for i in Y),S);a1+=w*Q(sum(u[i]for i in Y),S)
  return a0,min(Q(1),a1)
def load(cp):
 assert cp[:4]==b'WGT1';a,b=struct.unpack_from('<II',cp,4);assert 12+a+b==len(cp);return Model(cp[12:12+a],cp[12+a:])
