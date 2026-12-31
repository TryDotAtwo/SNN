"""RKT1 / d1 KAT1 / STK1 native online causal directional COPY.
Generic Kernel rows are a compiled representation, not a free checkpoint:
all source-derived rows must be charged by the caller's actual portable CP.
"""
import ctypes as C,sys
from pathlib import Path
from dataclasses import dataclass
from fractions import Fraction as F
from time import perf_counter
from semantic_shared_renewal_io import R,U,Z,structure,Unresolved
from semantic_online_generation import ExactPPM,parse_base
from phase79_context_attention_model import ContextAttention
from phase83_split_model import TicketSplit
from phase84_rectangle_model import Rectangle

@dataclass(frozen=True)
class Kernel:
 base:bytes
 rows:tuple
 def __post_init__(self):
  parse_base(self.base)
  if len(self.rows)!=256:raise ValueError("256 ordered preceding-byte query rows")
  for row in self.rows:
   if row!=tuple(sorted(row))or len(set(d for d,u in row))!=len(row)or any(type(d)is not int or not 0<=d<256 or type(u)is not int or not 0<u<1<<128 for d,u in row):raise ValueError("canonical sparse pair weights")
 @classmethod
 def build(cls,base,pairs):
  D=[{}for _ in range(256)]
  for q,d,u in pairs:
   if type(q)is not int or type(d)is not int or type(u)is not int or not 0<=q<256 or not 0<=d<256 or not 0<=u<1<<128:raise ValueError("pair weight")
   if u:D[q][d]=D[q].get(d,0)+u
  return cls(bytes(base),tuple(tuple(sorted(x.items()))for x in D))
 @classmethod
 def read(cls,cp):
  cp=bytes(cp);tag=cp[:4]
  if tag==b'RKT1':
   m=Rectangle.read(cp)
   return cls.build(m.base,[(q,q,m.old_ticket)for q in range(256)]+[(q,d,m.ticket)for q in m.query for d in m.donor])
  if tag==b'KAT1':
   m=ContextAttention.read(cp)
   if m.depth!=1:raise ValueError("preceding-byte kernel only; generic depth uses OnlineKAT")
   return cls.build(m.base,((q,q,m.ticket)for q in range(256)))
  if tag==b'STK1':
   m=TicketSplit.read(cp);return cls.build(m.base,((q,q,m.effective_ticket(q))for q in range(256)))
  if tag==b'AIPC':return cls.build(cp,())
  raise ValueError("unsupported charged checkpoint")
 def lookup(self,q,d):
  if q is None or d is None:return 0
  return next((u for j,u in self.rows[q]if j==d),0)

class Entry(C.Structure):
 _fields_=[("donor",U),("lo",U),("hi",U)]
class Stats(C.Structure):
 _fields_=[(k,U)for k in ("bytes","queries","ambiguous","peak_copy","S_payload","S_nodes","S_ring","S_index_queries","S_scan_queries","S_scan_bytes","S_updates","S_drops",
 "ppm_used","ppm_dropped","pairs","maxrow","head_snapshot","head_scan","head_scan_bytes","head_alive","peak_head_alive","cache_named","occ_named","occ_peak","named","failed")]
assert C.sizeof(Entry)==24 and C.sizeof(Stats)==208

class OnlineDirectional:
 def __init__(self,lib,checkpoint,horizon,memory,route="auto"):
  self.cp=checkpoint if isinstance(checkpoint,Kernel)else bytes(checkpoint)
  self.M=checkpoint if isinstance(checkpoint,Kernel)else Kernel.read(self.cp)
  if type(horizon)is not int or not 0<horizon<(1<<32)-1 or type(memory)is not int or not 0<memory<1<<64:raise ValueError("resource horizon")
  self.lib=C.CDLL(str(Path(lib).resolve()));self.h=None
  self.lib.mk_new.restype=Z;self.lib.mk_new.argtypes=[Z,U,Z,U,Z,U,U,C.c_int,Z]
  self.lib.mk_free.argtypes=[Z];self.lib.mk_free.restype=None
  for k,a in [("mk_weights",[Z,Z]),("mk_greedy",[Z,Z]),("mk_observe",[Z,C.c_uint,Z]),("mk_mass",[Z,Z]),("mk_counts",[Z,U,C.c_uint,Z]),("mk_stats",[Z,Z])]:
   f=getattr(self.lib,k);f.restype=C.c_int;f.argtypes=a
  off=[0];entries=[]
  for row in self.M.rows:
   entries.extend(Entry(d,u&((1<<64)-1),u>>64)for d,u in row);off.append(len(entries))
  named=8*257+24*len(entries)+len(self.M.base)
  if named>memory:raise Unresolved("directional compiled row packet")
  O=(U*257)(*off);E=(Entry*len(entries))(*entries);rc=C.c_int();mode={"auto":0,"direct":1,"indexed":2}[route]
  self.h=self.lib.mk_new(C.c_char_p(self.M.base),len(self.M.base),O,len(entries),E,horizon,memory,mode,C.byref(rc))
  if not self.h:raise Unresolved(("directional online prepare",rc.value))
 def call(self,k,*a):
  if not self.h:raise Unresolved("closed")
  rc=getattr(self.lib,k)(self.h,*a)
  if rc:raise Unresolved((k,rc))
 def weights(self):
  z=(R*256)();self.call("mk_weights",z);return tuple(x.pair()for x in z)
 def greedy(self):
  z=C.c_int();self.call("mk_greedy",C.byref(z));return z.value
 def observe(self,c):
  if type(c)is not int or not 0<=c<256:raise ValueError("byte")
  z=R();self.call("mk_observe",c,C.byref(z));return z.pair()
 def mass(self):
  z=(R*2)();self.call("mk_mass",z);return tuple(x.pair()for x in z)
 def counts(self,age,c):
  """Exact weighted count,total,current launch denominator. At positive
  ages lacking an actual pending component, explicitly unresolved
  (cache need not hold hypothetical dead launch)."""
  if type(age)is not int or not 0<=age<1<<64 or type(c)is not int or not 0<=c<256:raise ValueError("donor query")
  z=(U*9)();self.call("mk_counts",age,c,z);return tuple(sum(int(z[j+k])<<(64*k)for k in range(3))for j in (0,3,6))
 def stats(self):
  z=Stats();self.call("mk_stats",C.byref(z));return structure(z)
 def certified_greedy(self,committed_history,exact_memory,seconds):
  c=self.greedy()
  if c>=0:return c,"native_unique"
  h=bytes(committed_history)
  if len(h)!=self.stats()["bytes"]:raise ValueError("history length")
  E=ExactDirectional(self.M,exact_memory,seconds)
  for b in h:E.observe(b)
  z=E.weights();return min(range(256),key=lambda c:(-z[c],c)),"exact_replay"
 def close(self):
  if self.h:self.lib.mk_free(self.h);self.h=None
 def __del__(self):
  try:self.close()
  except Exception:pass

class ExactDirectional:
 """Independent direct rational donor enumeration with bounded replay."""
 def __init__(self,cp,memory,seconds):
  self.M=cp if isinstance(cp,Kernel)else Kernel.read(cp);d,cap,K,a,b=parse_base(self.M.base)
  if memory<=0 or seconds<=0:raise ValueError("exact replay resource")
  self.ppm=ExactPPM(d,cap);self.K=K;self.a=a;self.b=b;self.raw=bytearray()
  self.rows=tuple(dict(x)for x in self.M.rows)
  self.rowbytes=sum(sys.getsizeof(x)+sum(sys.getsizeof(k)+sys.getsizeof(v)for k,v in x.items())for x in self.rows)
  self.A=self.T=self.base_mass=F(1);self.P={};self.memory=memory;self.deadline=perf_counter()+seconds
 def check(self,extra=()):
  V=(self.A,self.T,self.base_mass,*self.P.values(),*extra)
  named=sys.getsizeof(self.raw)+self.ppm.named+sys.getsizeof(self.P)+self.rowbytes+sum(sys.getsizeof(v)+sys.getsizeof(v.numerator)+sys.getsizeof(v.denominator)for v in V)
  if perf_counter()>self.deadline or named>self.memory:raise Unresolved("exact directional replay resource")
 def weight(self,p,i):
  return 1+(self.rows[self.raw[i-1]].get(self.raw[p-1],0)if p and i else 0)
 def denom(self):
  i=len(self.raw);z=0
  for p in range(i):
   z+=self.weight(p,i)*min(self.K,i-p)
   if (p&4095)==0:self.check()
  return z
 def allcounts(self,age):
  t=len(self.raw);i=t-age;r=age+1;Z=[[0,0]for _ in range(256)]
  if age>=self.K or age>t:return Z
  prefix=self.raw[i:]if age else b""
  for p in range(max(0,i-r+1)):
   if age and self.raw[p:p+age]!=prefix:continue
   c=self.raw[p+age];h=min(self.K,i-p)-age;w=self.weight(p,i)
   Z[c][0]+=w;Z[c][1]+=w*h
   if (p&4095)==0:self.check()
  return Z
 def counts(self,age,c):return (*self.allcounts(age)[c],self.denom())
 def branches(self):
  i=len(self.raw);lit=self.A*(F(self.a,self.a+self.b)if i else 1);P=dict(self.P)
  if i and self.b:P[0]=self.A*F(self.b,(self.a+self.b)*self.denom())
  return lit,P
 def weights(self):
  self.check();lit,P=self.branches();Z=[x*lit for x in self.ppm.vec(self.raw)]
  for age,v in P.items():
   for c,(_,n)in enumerate(self.allcounts(age)):
    if n:Z[c]+=v*n
   self.check(Z)
  assert sum(Z)==self.T;return Z
 def observe(self,c):
  self.check();lit,P=self.branches();base=self.ppm.vec(self.raw)[c];a=t=lit*base;Q={}
  for age,v in P.items():
   n,z=self.allcounts(age)[c];a+=v*n;t+=v*z
   if z>n:Q[age+1]=v
  assert 0<a<=t;p=t/self.T;self.A=a;self.T=t;self.P=Q;self.base_mass*=base
  self.ppm.update(self.raw,c);self.raw.append(c);self.check();return p
