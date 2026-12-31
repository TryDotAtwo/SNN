"""Portable exact WMP1/WMT1 input-only span-role program decoder."""
from fractions import Fraction as Q
from collections import defaultdict
import struct,math
from wtq_grouped_deploy import RawBase,Cursor
from native_span_roles import spans,role_sets,terms,exact_pointer
class Model:
 def __init__(self,base,module):
  self.B=RawBase(base);r=Cursor(module);assert r.take(4)==b'WMP1';self.noise=r.u(1);z=[]
  for x in r.take(18):z.extend((x&15,(x>>4)&15))
  z=[v-7 for v in z];assert len(z)==36 and all(-7<=v<=7 for v in z);self.theta=[z[9*i:9*i+9]for i in range(4)];n=r.u(2);self.k=[r.u(2)];self.P=[]
  for _ in range(n):
   typ=r.u(1)
   if typ==0:
    p=tuple(r.take(3));assert p[0]<2 and 2<=p[1]<4 and p[2]<8;self.P.append(p)
   elif typ==1:self.P.append(('L',r.take(r.u(2))))
   else:raise ValueError('native opcode')
   self.k.append(r.u(2))
  assert sum(self.k)==256;self.F=[]
  for _ in range(r.u(4)):
   w=r.take(r.u(2)).decode();j,s=r.u(2),r.u(1);assert j<len(self.k)and s in (0,1);self.F.append((w,j,1 if s else -1))
  r.done()
 def prior(self,q):
  w=set(terms(q));a=[0]*len(self.k)
  for s,j,x in self.F:
   if s in w:a[j]+=x
  m=min(a);b=[v<<(x-m)for v,x in zip(self.k,a)];Z=sum(b);return [Q(x,Z)for x in b]
 def world(self,q,table):
  T=[r.split(b'\t')for r in table.splitlines()];R=len(T);C=len(T[0]);assert R and C and all(len(r)==C for r in T);V=[x for r in T for x in r];rr=[i//C for i in range(R*C)];cc=[i%C for i in range(R*C)];H=[i<C for i in range(R*C)];S=spans(q,V,rr,cc,H);X=role_sets(S,rr,cc,H);A=[exact_pointer(S,X,r,self.theta[r],R,C)for r in range(4)];G=[]
  for p in self.P:
   out=defaultdict(Q)
   if p[0]=='L':out[p[1]]=Q(1)
   else:
    r,c,e=p;a,b=A[r],A[c]
    if e in (1,2):out.update({str(n).encode():v for n,v in (a if e==1 else b)[1].items()})
    elif e==3:
     for n,v in a[1].items():
      for m,w in b[1].items():out[str(n*m).encode()]+=v*w
    else:
     x=a[2]if e==4 else a[3]if e==5 else a[0];y=b[2]if e==6 else b[3]if e==7 else b[0]
     for i,v in enumerate(V):out[v]+=x[rr[i]]*y[cc[i]]
   assert sum(out.values())==1;G.append(out)
  return G
 def distribution(self,q,table):
  a=self.prior(q);G=self.world(q,table);out=defaultdict(Q);b=a[0]
  for p,d in zip(a[1:],G):
   b+=p*Q(256-self.noise,256)
   for s,v in d.items():out[s]+=p*Q(self.noise,256)*v
  assert b+sum(out.values())==1;return out,b
 def probability(self,q,table,y):P,b=self.distribution(q,table);return P[y]+b*self.B.p(y)
 def predict(self,q,table):P,b=self.distribution(q,table);P.setdefault(self.B.mode(),Q(0));return max(sorted(P),key=lambda x:P[x]+b*self.B.p(x))
 def prefix(self,q,table,x):
  P,b=self.distribution(q,table);a=Q(1);h=256
  for y in x:a*=self.B.token(h,y);h=y
  return b*a+sum(v for s,v in P.items()if s.startswith(x))
 def next(self,q,table,x):
  # Complete raw conditional law for next byte or EOS given prefix x.
  P,b=self.distribution(q,table);a=Q(1);h=256
  for y in x:a*=self.B.token(h,y);h=y
  z=b*a+sum(v for s,v in P.items()if s.startswith(x));assert z>0;v=[b*a*self.B.token(h,y)for y in range(257)]
  for s,p in P.items():
   if s.startswith(x):v[s[len(x)]if len(s)>len(x)else 256]+=p
  v=[p/z for p in v];assert sum(v)==1;return v
 def joint_probability(self,q,worlds):
  a=self.prior(q);m=[Q(1)]*len(a)
  for T,y in worlds:
   b=self.B.p(y);G=self.world(q,T);m[0]*=b
   for j,g in enumerate(G):m[j+1]*=Q(self.noise,256)*g.get(y,Q(0))+Q(256-self.noise,256)*b
  return sum(x*y for x,y in zip(a,m))
def pack(base,module):return b'WMT1'+struct.pack('<II',len(base),len(module))+base+module
def load(x):
 assert x[:4]==b'WMT1';a,b=struct.unpack_from('<II',x,4);assert 12+a+b==len(x);return Model(x[12:12+a],x[12+a:])
