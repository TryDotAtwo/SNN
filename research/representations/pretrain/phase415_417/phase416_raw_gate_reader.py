"""Portable exact raw K-field PPM + learned local associative read gate.
Generic ordered raw field clock; no source grammar or semantic labels.
Same observed post-symbol PPM/local writes; actual finite prior whole
field donor posterior only where selected direct control is active.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from causal_native_package import Reader,finish,blob
from recovered_source_base import u
from recovered_ppm_reader import Reader as OldReader,STOP
from recovered_portable_role_checkpoint import advance
from phase412_raw_field_direct import frontrow
from pathlib import Path

class KModel:
 def __init__(self,d,cap,h):
  self.d=d;self.cap=cap;self.h=tuple(h);assert self.h and all(0<x<1 for x in h)and d>=0 and cap//12>2
 def wire(self):return b'JPK1'+u(len(self.h))+u(self.d)+u(self.cap)+b''.join(u(q.numerator)+u(q.denominator-q.numerator)for q in self.h)
 @classmethod
 def read(cls,z):
  R=Reader(z);assert R.raw(4)==b'JPK1';K=R.uint();d=R.uint();cap=R.uint();H=[]
  for i in range(K):a,b=R.uint(),R.uint();H.append(F(a,a+b))
  M=cls(d,cap,H);finish(R,M.wire());return M
class KReader(OldReader):
 @property
 def phase(self):return self.fields%len(self.M.h)
 def snapshot(self):
  assert self.valid;b=bytearray(b'JKT1'+blob(self.M.wire())+u(self.fields)+u(self.offset)+blob(self.last)+u(self.used)+u(self.dropped)+u(len(self.C)))
  for k,C in sorted(self.C.items(),key=lambda x:(len(x[0]),x[0])):b.extend(blob(k)+u(len(C))+b''.join(bytes((y,))+u(n)for y,n in sorted(C.items())))
  return bytes(b)
 @classmethod
 def restore(cls,z):
  R=Reader(z);assert R.raw(4)==b'JKT1';P=cls(KModel.read(R.blob()));P.fields=R.uint();P.offset=R.uint();P.last=R.blob();P.used=R.uint();P.dropped=R.uint();P.C={}
  for _ in range(R.uint()):
   k=R.blob();C={}
   for _ in range(R.uint()):
    y=R.raw(1)[0];n=R.uint();assert y not in C and 0<n<=2**32-1;C[y]=n
   assert k not in P.C and len(k)<=P.M.d and sum(C.values())<=2**32-1 and(not k or k[:-1]in P.C);P.C[k]=Counter(C)
  assert b''in P.C and len(P.last)<=P.M.d and P.used==2+2*(len(P.C)-1)+sum(len(c)for c in P.C.values())<=P.M.cap//12;finish(R,P.snapshot());return P

def read_direct(cp,st,M):
 R=Reader(cp);assert R.raw(4)==b'JFD1'and R.blob()==M.wire();K=R.uint();assert K==len(M.h);A=tuple(R.raw(1)[0]for _ in range(K));assert all(x in (0,1)for x in A);finish(R,cp);Q=Reader(st);assert Q.raw(4)==b'JFS1'and Q.uint()==K;V=[]
 for active in A:
  w=Q.blob();C=Counter()
  if active:
   r=Reader(w);prior=b'';n=r.uint()
   for _ in range(n):
    k=r.uint();assert k<=len(prior);v=prior[:k]+r.blob();c=r.uint();assert c>0 and v not in C;C[v]=c;prior=v
   finish(r,frontrow(C))
  else:assert not w
  V.append(C)
 finish(Q,st);return A,V

def direct_state(A,V):return b'JFS1'+u(len(A))+b''.join(blob(frontrow(C)if a else b'')for a,C in zip(A,V))
class Gate:
 def __init__(self,d,default,over):self.d=d;self.default=default;self.over=over
 def rate(self,j,k):return self.over.get((j,k),self.default.get(j,F(0)))
 @classmethod
 def read(cls,z,K):
  R=Reader(z);assert R.raw(4)==b'JLG1';d=R.uint();assert R.raw(4)==bytes((1,1,1,1));D={};O={}
  for _ in range(R.uint()):
   j=R.uint();a,b=R.uint(),R.uint();assert j<K and j not in D and 0<=a<=b and b;D[j]=F(a,b)
  for _ in range(R.uint()):
   j=R.uint();k=R.blob();a,b=R.uint(),R.uint();assert j<K and (j,k)not in O and len(k)%2==0 and len(k)<=2*d and all(int.from_bytes(k[i:i+2],'little')<=256 for i in range(0,len(k),2))and 0<=a<=b and b;O[j,k]=F(a,b)
  finish(R,z);return cls(d,D,O)
class Online:
 def __init__(self,P,dcp,ds,gcp):
  self.P=P;self.dcp=dcp;self.gcp=gcp;self.A,self.C=read_direct(dcp,ds,P.M);self.gate=Gate.read(gcp,len(P.M.h));self.valid=True;assert P.reset_boundary();self.local={};self.hist=[];self._start()
 def _start(self):
  j=self.P.phase;self.j=j;self.raw=bytearray()
  if j==0:self.local={};self.hist=[]
  if self.A[j]:
   n=sum(self.C[j].values());self.old_mass=F(1,n+1);self.donors=[(w,F(c,n+1))for w,c in self.C[j].items()]
  else:self.old_mass=F(1);self.donors=[]
 def keys(self):
  z=len(self.hist);return tuple(b''.join(y.to_bytes(2,'little')for y in self.hist[z-k:])for k in range(0,min(z,self.gate.d)+1))
 def prepare(self):
  K=self.keys();k=next((x for x in reversed(K)if x in self.local),None);C=self.local.get(k,Counter());n=sum(C.values());r=self.gate.rate(self.j,k)if n else F(0);return K,C,n,r
 def _q(self,y,p,C,n,r):return (1-r)*p+r*(p+C[y])/(n+1)
 def probability(self,y):
  assert self.valid and type(y)is int and 0<=y<=256;K,C,n,r=self.prepare();q=self._q(y,self.P.probability(y),C,n,r);p=self.old_mass*q
  for w,m in self.donors:
   if (not w and y==256)or(w and y==w[0]):p+=m
  assert p>0;return p
 def law(self):
  assert self.valid;K,C,n,r=self.prepare();P=self.P.law();R=[self.old_mass*self._q(y,p,C,n,r)for y,p in enumerate(P)]
  for w,m in self.donors:R[w[0]if w else 256]+=m
  assert sum(R)==1 and min(R)>0;return tuple(R)
 def observe(self,y):
  assert self.valid and type(y)is int and 0<=y<=256
  try:
   K,C,n,r=self.prepare();old=self.P.probability(y);q=self._q(y,old,C,n,r);p=self.old_mass*q;D=[]
   for w,m in self.donors:
    if (not w and y==256)or(w and y==w[0]):p+=m;D.append((w[1:],m))
   assert p>0 and self.P.observe(y)==old
   for k in K:self.local.setdefault(k,Counter())[y]+=1
   if self.gate.d:self.hist.append(y);self.hist=self.hist[-self.gate.d:]
   if y==256:
    if self.A[self.j]:self.C[self.j][bytes(self.raw)]+=1
    self._start()
   else:self.raw.append(y);self.old_mass=self.old_mass*q/p;self.donors=[(w,m/p)for w,m in D];assert self.old_mass+sum(m for w,m in self.donors)==1
   return p
  except BaseException:self.valid=False;raise
 def snapshot(self):
  assert self.valid and self.P.reset_boundary()and not self.raw and not self.local and not self.hist;return b'RLG1'+blob(self.P.snapshot())+blob(self.dcp)+blob(direct_state(self.A,self.C))+blob(self.gcp)
 @classmethod
 def read(cls,z):
  R=Reader(z);assert R.raw(4)==b'RLG1';P=KReader.restore(R.blob());d=R.blob();s=R.blob();g=R.blob();Q=cls(P,d,s,g);finish(R,Q.snapshot());return Q
