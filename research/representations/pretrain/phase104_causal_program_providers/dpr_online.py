"""DPR1 native causal latest-key dynamic provider. No raw history.
Same one-call consumer ABI as NCL/FNG; immutable suffix recipes.
"""
import ctypes as C
from time import perf_counter
from pathlib import Path
from ncl_online import NativeNCL,Stats,base_bits
from ncl_online_replay import NativeNCLReplay
from frozen_context_native import NativeFrozen,ExactFrozen,u
from semantic_shared_renewal_io import U,Z,R,structure,Unresolved
from phase102_causal_provider import provider_read
class Program(C.Structure):_fields_=[("id",U),("odds",U)]
class ProviderStats(C.Structure):
 _fields_=[(k,U)for k in ("suffix_nodes","recipe_words","original_bytes","maxword","key_slots","programs","active","peak_active","launches","offers","tracker_updates","retired","pending","peak_pending","merged","cache_entries","cache_capacity","provider_named","cache_named","named")]+[(k,C.c_double)for k in ("prepare","tracker_seconds")]
assert C.sizeof(ProviderStats)==176 and C.sizeof(Program)==16
def exact_bound(base,den,programs,horizon):
 B=base_bits(base);L=max(map(len,ExactFrozen(base).contexts),default=0);P=len(programs);z=B*L*P+max(1,(den+sum(programs.values())).bit_length())+2
 # Resource proposal from actual CP and declared horizon. Native guards
 # actual every result; no uniform fixed-width promise.
 return max(B,1+horizon*(2*z+(P*L+3).bit_length()+2)+(4*P*(L+1)+10)*(z+B+2)+64)
class NativeDPRReplay(NativeNCLReplay):
 def __init__(self,lib,cp,memory,seconds,horizon=0,cache_bytes=0,route="auto",exact_sampling=False,bit_cap=None,seed=0):
  t=perf_counter();self.h=None;self.model=None;self.cp=bytes(cp);base,den,programs=provider_read(self.cp);self.memory=u(memory)
  if route=="auto":route="exact"if exact_sampling else"interval"
  if route not in ("interval","exact")or exact_sampling and route!="exact":raise ValueError("DPR consumer route")
  self.route=route
  if bit_cap is None:
   if route=="exact"and not horizon:raise ValueError("exact unbounded stream requires bit_cap")
   bit_cap=exact_bound(base,den,programs,u(horizon))if route=="exact"else base_bits(base)
  self.bit_cap=u(bit_cap);self.model=NativeFrozen(lib,base,memory,seconds-(perf_counter()-t));self.lib=self.model.lib
  for k,r,a in [
   ("dpr_online_new",Z,[Z,Z,U,U,U,U,U,C.c_double,U,C.c_int,Z,Z,Z]),
   ("dpr_online_stats",C.c_int,[Z,Z]),
   ("ncl_online_free",None,[Z]),("ncl_online_reset",C.c_int,[Z]),
   ("ncl_online_probability",C.c_int,[Z,C.c_uint,C.c_double,Z]),
   ("ncl_online_weights",C.c_int,[Z,C.c_double,Z]),("ncl_online_map",C.c_int,[Z,C.c_double,Z]),
   ("ncl_online_sample",C.c_int,[Z,C.c_double,Z]),("ncl_online_observe",C.c_int,[Z,C.c_uint,C.c_double,Z]),
   ("ncl_online_stats",C.c_int,[Z,Z]),("ncl_online_exact",C.c_int,[Z,C.c_uint,C.c_double,Z,U,Z,Z,U,Z]),
   ("ncl_online_replay",C.c_int,[Z,Z,U,Z,U,C.c_int,C.c_double,Z]),("ncl_online_generate",C.c_int,[Z,Z,U,C.c_int,C.c_double,Z])]:
   f=getattr(self.lib,k);f.restype=r;f.argtypes=a
  A=(Program*len(programs))(*(Program(u(j),u(v))for j,v in sorted(programs.items())));s=Stats();p=ProviderStats();rc=C.c_int()
  remain=seconds-(perf_counter()-t)
  if remain<=0:raise Unresolved("DPR checkpoint packet deadline")
  self.h=self.lib.dpr_online_new(self.model.h,A,len(A),u(den),memory,self.bit_cap,u(seed),remain,u(cache_bytes),int(route=="exact"),C.byref(s),C.byref(p),C.byref(rc))
  if not self.h:raise Unresolved(("DPR observer preparation",rc.value))
  self.model.sessions+=1;self.preparation=dict(structure(s),provider=structure(p),base_preparation=self.model.preparation,full_seconds=perf_counter()-t,packet_bytes=16*len(A),bit_cap=self.bit_cap)
 def provider_stats(self):
  o=ProviderStats();self.call("dpr_online_stats",C.byref(o));return structure(o)

