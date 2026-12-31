"""Matched native one-call FNG/NCL replay and free generation."""
import ctypes as C
from time import perf_counter
from ncl_online import NativeNCL,base_bits,byte
from frozen_context_native import NativeFrozen,u
from semantic_shared_renewal_io import R,U,Z,structure,Unresolved
class ReplayStats(C.Structure):
 _fields_=[("product",R)]+[(k,U)for k in ("requested","bytes","product_bytes","docs","attempted","resolved","correct","mode","reason","route","named","base_named")]+[(k,C.c_double)for k in ("seconds","map_seconds","observe_seconds","product_seconds")]
assert C.sizeof(ReplayStats)==160
def result(s,t):
 q=structure(s);q["full_seconds"]=perf_counter()-t;q["complete"]=q["reason"]==0 and q["bytes"]==q["requested"]==q["product_bytes"];return q
def packet(raw,offsets):
 raw=bytes(raw);off=tuple(map(u,offsets))
 if len(off)<2 or off[0]or off[-1]!=len(raw)or any(a>b for a,b in zip(off,off[1:])):raise ValueError("actual independent doc framing")
 return raw,(U*len(off))(*off)
class NativeNCLReplay(NativeNCL):
 def __init__(self,*a,**k):
  super().__init__(*a,**k)
  for name,args in [("ncl_online_replay",[Z,Z,U,Z,U,C.c_int,C.c_double,Z]),("ncl_online_generate",[Z,Z,U,C.c_int,C.c_double,Z])]:
   f=getattr(self.lib,name);f.restype=C.c_int;f.argtypes=args
 def replay(self,raw,offsets,seconds,greedy=False):
  t=perf_counter();raw,off=packet(raw,offsets);z=ReplayStats()
  self.call("ncl_online_replay",C.c_char_p(raw),len(raw),off,len(off)-1,int(bool(greedy)),seconds-(perf_counter()-t),C.byref(z));return result(z,t)
 def generate(self,max_bytes,seconds,mode="greedy"):
  """Generate from currently committed state, no implicit reset. Free
  greedy prefix stops at unresolved MAP; exact sample refusal stops.
  Reason 0 full horizon,1 unresolved MAP,2 resource/other refusal.
  A partial sample is not license to redraw until success.
  """
  t=perf_counter();n=u(max_bytes)
  if mode not in ("greedy","sample")or n>self.memory:raise ValueError("generation request")
  b=(C.c_uint8*n)();z=ReplayStats();self.call("ncl_online_generate",b,n,int(mode=="sample"),seconds-(perf_counter()-t),C.byref(z))
  q=result(z,t);return bytes(b[:q["bytes"]]),q
class NativeFNGReplay:
 def __init__(self,lib,cp,memory,seconds,seed=0,bit_cap=None):
  t=perf_counter();self.model=NativeFrozen(lib,cp,memory,seconds);self.lib=self.model.lib;self.memory=memory;self.session=None
  self.bits=u(base_bits(cp)if bit_cap is None else bit_cap);self.session=self.model.session(seed)
  for name,args in [("ncl_fng_replay",[Z,Z,U,Z,U,C.c_int,U,C.c_double,Z]),("ncl_fng_generate",[Z,Z,U,C.c_int,U,C.c_double,Z])]:
   f=getattr(self.lib,name);f.restype=C.c_int;f.argtypes=args
  self.preparation=dict(base_preparation=self.model.preparation,full_seconds=perf_counter()-t,bit_cap=self.bits)
 def call(self,k,*a):
  if self.session is None or not self.session.h:raise Unresolved("FNG replay closed")
  if getattr(self.lib,k)(self.session.h,*a):raise Unresolved(k)
 def reset(self):self.session.reset()
 def probability(self,c,seconds=10):return self.session.probability(byte(c))
 def observe(self,c,seconds=10):return self.session.observe(byte(c))
 def greedy(self,seconds=10):
  q=self.session.greedy(self.bits,seconds);return None if q<0 else q
 def sample(self,seconds=10):return self.session.sample()
 def replay(self,raw,offsets,seconds,greedy=False):
  t=perf_counter();raw,off=packet(raw,offsets);z=ReplayStats();self.call("ncl_fng_replay",C.c_char_p(raw),len(raw),off,len(off)-1,int(bool(greedy)),self.bits,seconds-(perf_counter()-t),C.byref(z));return result(z,t)
 def generate(self,max_bytes,seconds,mode="greedy"):
  t=perf_counter();n=u(max_bytes)
  if mode not in ("greedy","sample")or n>self.memory:raise ValueError("generation request")
  b=(C.c_uint8*n)();z=ReplayStats();self.call("ncl_fng_generate",b,n,int(mode=="sample"),self.bits,seconds-(perf_counter()-t),C.byref(z));q=result(z,t);return bytes(b[:q["bytes"]]),q
 def stats(self):return self.session.stats()
 def close(self):
  if self.session is not None:self.session.close();self.session=None
  if self.model is not None:self.model.close();self.model=None
 def __del__(self):
  try:self.close()
  except Exception:pass

