"""Native online NCL1/NCL2. No raw history retained.
Interval route certifies probabilities/MAP or refuses; exact route
keeps a common arbitrary-integer gauge and gives exact MAP/sampling.
"""
import ctypes as C
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
from frozen_context_native import NativeFrozen,ExactFrozen,u
from semantic_shared_renewal_io import R,U,Z,structure,Unresolved
from phase100_neutral_lift import read
class Word(C.Structure):_fields_=[(k,U)for k in ("offset","length","odds")]
class Stats(C.Structure):
 _fields_=[(k,U)for k in ("route","bytes","state","leaf","nodes","words","duration","pending","shadow","cache_route","cache_cells","cache_hits","cache_misses","potential_edges","queries","greedy","unresolved","samples","exact_bits","named","base_named")]+[(k,C.c_double)for k in ("prepare","query_seconds","update_seconds","map_seconds","sample_seconds")]
assert C.sizeof(Word)==24 and C.sizeof(Stats)==208
def byte(c):
 if type(c)is not int or not 0<=c<256:raise ValueError("byte")
 return c
def base_bits(base):
 q=ExactFrozen(base);b=[8]
 for j in range(1,len(q.rows)):b.append(b[q.parent[j]]+q.rows[j][2].bit_length())
 return max(b)
def horizon_bits(base,tickets,den,words,v2,horizon):
 # Conservative proposed cap from actual word/row widths and declared
 # horizon, not a probability or observed quality threshold. Native
 # checks all exact results/limbs; failure remains unresolved.
 B=base_bits(base);T=sum(tickets);C=T*den+sum((T if v2 else tickets[len(w)])*x for w,x in words.items())
 z=B*sum(map(len,words))+max(1,C.bit_length())+2
 E=sum(map(len,words));S=len(set(c for w in words for c in w))
 return max(B,1+horizon*(2*z+(len(tickets)+max(map(len,words),default=0)+3).bit_length()+2)+(2*E+2*S+10)*(z+B+2)+64)
class NativeNCL:
 def __init__(self,lib,cp,memory,seconds,horizon=0,cache_bytes=0,route="auto",exact_sampling=False,bit_cap=None,seed=0):
  t=perf_counter();self.h=None;self.model=None;self.cp=bytes(cp);base,tickets,den,words=read(self.cp);v2=self.cp[:4]==b"NCL2"
  if route=="auto":route="exact"if exact_sampling else"interval"
  if route not in ("interval","exact")or exact_sampling and route!="exact":raise ValueError("NCL consumer route")
  self.route=route;horizon=u(horizon);self.memory=u(memory)
  if bit_cap is None:
   if route=="exact" and not horizon:raise ValueError("exact unbounded stream requires explicit bit_cap")
   bit_cap=horizon_bits(base,tickets,den,words,v2,horizon)if route=="exact"else base_bits(base)
  self.bit_cap=u(bit_cap)
  self.model=NativeFrozen(lib,base,memory,seconds-(perf_counter()-t));self.lib=self.model.lib
  for k,r,a in [
   ("ncl_online_new",Z,[Z,Z,U,U,Z,U,Z,U,C.c_int,U,U,U,C.c_double,U,U,C.c_int,Z,Z]),
   ("ncl_online_free",None,[Z]),("ncl_online_reset",C.c_int,[Z]),
   ("ncl_online_probability",C.c_int,[Z,C.c_uint,C.c_double,Z]),
   ("ncl_online_weights",C.c_int,[Z,C.c_double,Z]),("ncl_online_map",C.c_int,[Z,C.c_double,Z]),
   ("ncl_online_sample",C.c_int,[Z,C.c_double,Z]),("ncl_online_observe",C.c_int,[Z,C.c_uint,C.c_double,Z]),
   ("ncl_online_stats",C.c_int,[Z,Z]),("ncl_online_exact",C.c_int,[Z,C.c_uint,C.c_double,Z,U,Z,Z,U,Z])]:
   f=getattr(self.lib,k);f.restype=r;f.argtypes=a
  bank=bytearray();W=[]
  for w,x in words.items():W.append(Word(len(bank),len(w),u(x)));bank.extend(w)
  D=(U*len(tickets))(*map(u,tickets));A=(Word*len(W))(*W);B=bytes(bank);out=Stats();rc=C.c_int()
  remain=seconds-(perf_counter()-t)
  if remain<=0:raise Unresolved("NCL checkpoint packet deadline")
  self.h=self.lib.ncl_online_new(self.model.h,D,len(tickets)-1,u(den),C.c_char_p(B),len(B),A,len(W),int(v2),memory,self.bit_cap,u(seed),remain,horizon,u(cache_bytes),int(route=="exact"),C.byref(out),C.byref(rc))
  if not self.h:raise Unresolved(("NCL observer preparation",rc.value))
  self.model.sessions+=1;self.preparation=dict(structure(out),base_preparation=self.model.preparation,full_seconds=perf_counter()-t,packet_bytes=8*len(tickets)+len(B)+24*len(W),bit_cap=self.bit_cap)
 def call(self,k,*a):
  if not self.h:raise Unresolved("NCL observer closed")
  rc=getattr(self.lib,k)(self.h,*a)
  if rc:raise Unresolved((k,rc))
 def reset(self):self.call("ncl_online_reset")
 def probability(self,c,seconds=10):
  z=R();self.call("ncl_online_probability",byte(c),seconds,C.byref(z));return z.pair()
 def weights(self,seconds=10):
  P=(R*256)();self.call("ncl_online_weights",seconds,P);return tuple(x.pair()for x in P)
 def greedy(self,seconds=10):
  z=C.c_int();self.call("ncl_online_map",seconds,C.byref(z));return None if z.value<0 else z.value
 def sample(self,seconds=10):
  """Exact complete sample in exact route (or neutral no-boost law).
  Refusal is not permission to redraw until success."""
  z=C.c_uint();self.call("ncl_online_sample",seconds,C.byref(z));return z.value
 def observe(self,c,seconds=10):
  z=R();self.call("ncl_online_observe",byte(c),seconds,C.byref(z));return z.pair()
 def exact_probability(self,c,seconds=10):
  if self.route!="exact":raise ValueError("exact state route required")
  t=perf_counter();a=U();b=U();c=byte(c)
  self.call("ncl_online_exact",c,seconds,None,0,C.byref(a),None,0,C.byref(b))
  A=C.create_string_buffer(a.value);B=C.create_string_buffer(b.value)
  self.call("ncl_online_exact",c,seconds-(perf_counter()-t),A,a.value,C.byref(a),B,b.value,C.byref(b))
  return F(int.from_bytes(A.raw,"big"),int.from_bytes(B.raw,"big"))
 def stats(self):
  o=Stats();self.call("ncl_online_stats",C.byref(o));return structure(o)
 def close(self):
  if self.h:self.lib.ncl_online_free(self.h);self.h=None;self.model.sessions-=1
  if self.model is not None:self.model.close();self.model=None
 def __del__(self):
  try:self.close()
  except Exception:pass

