"""KAT1 proper online generation, exact directed native and bounded replay."""
import ctypes as C,sys
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
from semantic_shared_renewal_io import R,U,Z,structure,Unresolved
from semantic_online_generation import ExactPPM,parse_base
from phase79_context_attention_model import ContextAttention

class Stats(C.Structure):
 _fields_=[(k,U)for k in ("bytes","queries","ambiguous","peak_copy","S_payload","S_nodes","S_ring","S_index_queries","S_scan_queries","S_scan_bytes","S_updates","S_drops",
 "ppm_used","ppm_dropped","context_queries","context_scans","context_scan_upper","occ_named","occ_peak","failed")]
assert C.sizeof(Stats)==160

class OnlineKAT:
 def __init__(self,lib,checkpoint,horizon,memory,route="auto"):
  self.cp=bytes(checkpoint);ContextAttention.read(self.cp)
  if type(horizon)is not int or not 0<horizon<1<<32 or type(memory)is not int or not 0<memory<1<<64:raise ValueError("resource horizon")
  self.lib=C.CDLL(str(Path(lib).resolve()));self.h=None
  self.lib.kat_new.restype=Z;self.lib.kat_new.argtypes=[Z,U,U,U,C.c_int,Z]
  self.lib.kat_free.argtypes=[Z];self.lib.kat_free.restype=None
  for k,a in [("kat_weights",[Z,Z]),("kat_greedy",[Z,Z]),("kat_observe",[Z,C.c_uint,Z]),("kat_mass",[Z,Z]),("kat_counts",[Z,U,C.c_uint,Z]),("kat_stats",[Z,Z])]:
   f=getattr(self.lib,k);f.restype=C.c_int;f.argtypes=a
  rc=C.c_int();mode={"auto":0,"direct":1,"indexed":2}[route]
  self.h=self.lib.kat_new(C.c_char_p(self.cp),len(self.cp),horizon,memory,mode,C.byref(rc))
  if not self.h:raise Unresolved(("KAT online prepare",rc.value))
 def call(self,k,*a):
  if not self.h:raise Unresolved("closed")
  rc=getattr(self.lib,k)(self.h,*a)
  if rc:raise Unresolved((k,rc))
 def weights(self):
  z=(R*256)();self.call("kat_weights",z);return tuple(x.pair()for x in z)
 def greedy(self):
  z=C.c_int();self.call("kat_greedy",C.byref(z));return z.value
 def observe(self,c):
  if type(c)is not int or not 0<=c<256:raise ValueError("byte")
  z=R();self.call("kat_observe",c,C.byref(z));return z.pair()
 def mass(self):
  z=(R*2)();self.call("kat_mass",z);return tuple(x.pair()for x in z)
 def counts(self,age,c):
  if type(age)is not int or not 0<=age<1<<64 or type(c)is not int or not 0<=c<256:raise ValueError("donor query")
  z=(U*5)();self.call("kat_counts",age,c,z);return tuple(map(int,z))
 def stats(self):
  z=Stats();self.call("kat_stats",C.byref(z));return structure(z)
 def certified_greedy(self,committed_history,exact_memory,seconds):
  """No guess on overlapping intervals. Causal exact replay only of caller's
  already committed bytes; history identity/provenance belongs to caller.
  """
  c=self.greedy()
  if c>=0:return c,"native_unique"
  h=bytes(committed_history)
  if len(h)!=self.stats()["bytes"]:raise ValueError("history length")
  E=ExactKAT(self.cp,exact_memory,seconds)
  for b in h:E.observe(b)
  z=E.weights();return min(range(256),key=lambda c:(-z[c],c)),"exact_replay"
 def close(self):
  if self.h:self.lib.kat_free(self.h);self.h=None
 def __del__(self):
  try:self.close()
  except Exception:pass

class ExactKAT:
 """Independent direct rational donor enumeration, explicit bounded replay.
 No source index/candidate model change; raw history retained by reference.
 """
 def __init__(self,cp,memory,seconds):
  m=ContextAttention.read(bytes(cp));d,cap,K,a,b=parse_base(m.base)
  if memory<=0 or seconds<=0:raise ValueError("exact replay resource")
  self.ppm=ExactPPM(d,cap);self.K=K;self.a=a;self.b=b;self.d=m.depth;self.u=m.ticket
  self.raw=bytearray();self.A=self.T=self.base_mass=F(1);self.P={};self.memory=memory;self.deadline=perf_counter()+seconds
 def check(self,extra=()):
  V=(self.A,self.T,self.base_mass,*self.P.values(),*extra)
  named=sys.getsizeof(self.raw)+self.ppm.named+sys.getsizeof(self.P)+sum(sys.getsizeof(v)+sys.getsizeof(v.numerator)+sys.getsizeof(v.denominator)for v in V)
  if perf_counter()>self.deadline or named>self.memory:raise Unresolved("exact KAT replay resource")
 def same(self,p,i):
  d=self.d;return p>=d and i>=d and self.raw[p-d:p]==self.raw[i-d:i]
 def denom(self):
  i=len(self.raw);d=self.d
  z=0
  for p in range(d,i):
   if self.same(p,i):z+=min(self.K,i-p)
   if (p&4095)==0:self.check()
  return z
 def allcounts(self,age):
  t=len(self.raw);i=t-age;d=age+1;Z=[[0,0,0,0]for _ in range(256)]
  if age>=self.K or age>t:return Z
  prefix=self.raw[i:]if age else b""
  for p in range(max(0,i-d+1)):
   if age and self.raw[p:p+age]!=prefix:continue
   c=self.raw[p+age];h=min(self.K,i-p)-age
   Z[c][0]+=1;Z[c][1]+=h
   if self.same(p,i):Z[c][2]+=1;Z[c][3]+=h
   if (p&4095)==0:self.check()
  return Z
 def counts(self,age,c):return (*self.allcounts(age)[c],self.denom())
 def branches(self):
  i=len(self.raw);lit=self.A*(F(self.a,self.a+self.b)if i else 1);P=dict(self.P)
  if i and self.b:
   k=min(i,self.K);D0=k*i-k*(k-1)//2;D=D0+self.u*self.denom()
   P[0]=self.A*F(self.b,(self.a+self.b)*D)
  return lit,P
 def weights(self):
  self.check();lit,P=self.branches();Z=[x*lit for x in self.ppm.vec(self.raw)]
  for age,v in P.items():
   for c,(_,n,_,m)in enumerate(self.allcounts(age)):
    if n:Z[c]+=v*(n+self.u*m)
   self.check(Z)
  assert sum(Z)==self.T;return Z
 def observe(self,c):
  self.check();lit,P=self.branches();base=self.ppm.vec(self.raw)[c];a=t=lit*base;Q={}
  for age,v in P.items():
   n,z,m,w=self.allcounts(age)[c];x=n+self.u*m;y=z+self.u*w
   a+=v*x;t+=v*y
   if y>x:Q[age+1]=v
  assert 0<a<=t;p=t/self.T;self.A=a;self.T=t;self.P=Q;self.base_mass*=base
  self.ppm.update(self.raw,c);self.raw.append(c);self.check();return p
