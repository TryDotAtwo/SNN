"""DGR1 causal direct+relative deterministic provider. Absolute
immutable pending suffix mass merges both launch branches exactly.
DPR1 is supported as the zero-direct quotient, one provider only.
No raw history is stored; same one-call online/replay ABI.
"""
import ctypes as C
from time import perf_counter
from pathlib import Path
from ncl_online import NativeNCL,Stats,base_bits
from ncl_online_replay import NativeNCLReplay
from frozen_context_native import NativeFrozen,ExactFrozen,u
from semantic_shared_renewal_io import U,Z,R,structure,Unresolved
from phase102_causal_provider import provider_read
from phase109_direct_provider import direct_read
class Program(C.Structure):_fields_=[("id",U),("odds",U)]
class ProviderStats(C.Structure):
 _fields_=[(k,U)for k in ("suffix_nodes","recipe_words","original_bytes","maxword","key_slots","programs","active","peak_active","launches","offers","tracker_updates","retired","pending","peak_pending","merged","cache_entries","cache_capacity","provider_named","cache_named","named")]+[(k,C.c_double)for k in ("prepare","tracker_seconds")]
assert C.sizeof(ProviderStats)==176 and C.sizeof(Program)==16
class GStats(C.Structure):
 _fields_=[("provider",ProviderStats)]+[(k,U)for k in ("available","absolute_launches","empty_resets","integer_updates","exact_peak_bits")]
assert C.sizeof(GStats)==216
def exact_bound(base,den,programs,dn,dd,horizon):
 B=base_bits(base);L=max(map(len,ExactFrozen(base).contexts),default=0);P=len(programs);z=B*L*P+B+max(1,(den*dd+dd*sum(programs.values())+den*dn).bit_length())+2
 # Resource proposal from actual CP and declared horizon. Native guards
 # actual every result; no uniform fixed-width promise.
 return max(B,1+horizon*(2*z+(P*L+3).bit_length()+2)+(4*P*(L+1)+10)*(z+B+2)+64)
class NativeDGRReplay(NativeNCLReplay):
 def __init__(self,lib,cp,memory,seconds,horizon=0,cache_bytes=0,route="auto",exact_sampling=False,bit_cap=None,seed=0):
  t=perf_counter();self.h=None;self.model=None;self.cp=bytes(cp)
  if self.cp[:4]==b"DGR1":writer,dn,dd=direct_read(self.cp)
  elif self.cp[:4]==b"DPR1":writer,dn,dd=self.cp,0,1
  else:raise ValueError("DGR1/DPR1 checkpoint tag")
  base,den,programs=provider_read(writer);self.memory=u(memory)
  if len(programs)!=1 or dd<=0 or dn<0:raise ValueError("DGR one-provider law")
  if route=="auto":route="exact"if exact_sampling else"interval"
  if route not in ("interval","exact")or exact_sampling and route!="exact":raise ValueError("DGR consumer route")
  self.route=route
  if bit_cap is None:
   if route=="exact"and not horizon:raise ValueError("exact unbounded stream requires bit_cap")
   bit_cap=exact_bound(base,den,programs,dn,dd,u(horizon))if route=="exact"else base_bits(base)
  self.bit_cap=u(bit_cap);self.model=NativeFrozen(lib,base,memory,seconds-(perf_counter()-t));self.lib=self.model.lib
  for k,r,a in [
   ("dgr_online_new",Z,[Z,Z,U,U,U,U,U,U,U,C.c_double,U,C.c_int,Z,Z,Z]),
   ("dgr_online_stats",C.c_int,[Z,Z]),
   ("dpr_online_stats",C.c_int,[Z,Z]),
   ("ncl_online_free",None,[Z]),("ncl_online_reset",C.c_int,[Z]),
   ("ncl_online_probability",C.c_int,[Z,C.c_uint,C.c_double,Z]),
   ("ncl_online_weights",C.c_int,[Z,C.c_double,Z]),("ncl_online_map",C.c_int,[Z,C.c_double,Z]),
   ("ncl_online_sample",C.c_int,[Z,C.c_double,Z]),("ncl_online_observe",C.c_int,[Z,C.c_uint,C.c_double,Z]),
   ("ncl_online_stats",C.c_int,[Z,Z]),("ncl_online_exact",C.c_int,[Z,C.c_uint,C.c_double,Z,U,Z,Z,U,Z]),
   ("ncl_online_replay",C.c_int,[Z,Z,U,Z,U,C.c_int,C.c_double,Z]),("ncl_online_generate",C.c_int,[Z,Z,U,C.c_int,C.c_double,Z])]:
   f=getattr(self.lib,k);f.restype=r;f.argtypes=a
  A=(Program*len(programs))(*(Program(u(j),u(v))for j,v in sorted(programs.items())));s=Stats();p=GStats();rc=C.c_int()
  remain=seconds-(perf_counter()-t)
  if remain<=0:raise Unresolved("DGR checkpoint packet deadline")
  self.h=self.lib.dgr_online_new(self.model.h,A,len(A),u(den),u(dn),u(dd),self.memory,self.bit_cap,u(seed),remain,u(cache_bytes),int(route=="exact"),C.byref(s),C.byref(p),C.byref(rc))
  if not self.h:raise Unresolved(("DGR observer preparation",rc.value))
  self.model.sessions+=1;self.preparation=dict(structure(s),provider=structure(p.provider),gauge={k:getattr(p,k)for k,T in p._fields_[1:]},base_preparation=self.model.preparation,full_seconds=perf_counter()-t,packet_bytes=16*len(A)+16,bit_cap=self.bit_cap)
 def provider_stats(self):
  o=ProviderStats();self.call("dpr_online_stats",C.byref(o));return structure(o)
 def gauge_stats(self):
  o=GStats();self.call("dgr_online_stats",C.byref(o));return dict(provider=structure(o.provider),**{k:getattr(o,k)for k,T in o._fields_[1:]})

