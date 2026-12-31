"""Verified same-wire directional donor observer on compact SAM topology."""
import ctypes as C
from pathlib import Path
from semantic_context_directional_online import Kernel,Entry,ExactDirectional,OnlineDirectional
from semantic_shared_renewal_io import R,U,Z,structure,Unresolved

class Stats(C.Structure):
 _fields_=[(k,U)for k in ("bytes","queries","ambiguous","peak_copy","flag_bits","named","sam_payload","sam_states","sam_edges","euler_tokens",
 "clones","transition_steps","redirect_steps","run_visits","edge_checks","euler_rank_visits","euler_prefix_visits","euler_insert_visits",
 "ppm_used","ppm_dropped","direct_snapshots","direct_recent_visits","batch_calls","batch_requests","batch_unique","batch_states",
 "batch_direct","batch_sorted","batch_wavelet","batch_cap_fallbacks","batch_route_direct","batch_named_peak","batch_recent_visits","batch_wavelet_queries","failed")]+[("batch_prepare",C.c_double),("batch_query",C.c_double)]
assert C.sizeof(Stats)==296

class OnlineSAM:
 def __init__(self,lib,checkpoint,horizon,memory,query="auto",snapshot="auto",fallback=True):
  self.cp=checkpoint if isinstance(checkpoint,Kernel)else bytes(checkpoint)
  self.M=checkpoint if isinstance(checkpoint,Kernel)else Kernel.read(self.cp)
  if type(horizon)is not int or not 0<horizon<(1<<32)-1 or type(memory)is not int or not 0<memory<1<<64:raise ValueError("resource horizon")
  self.lib=C.CDLL(str(Path(lib).resolve()));self.h=None;self.alt=None
  self.lib.mk_sam_new.restype=Z;self.lib.mk_sam_new.argtypes=[Z,U,Z,U,Z,U,U,C.c_int,C.c_int,Z]
  self.lib.mk_sam_free.argtypes=[Z];self.lib.mk_sam_free.restype=None
  for k,a in [("mk_sam_weights",[Z,Z]),("mk_sam_greedy",[Z,Z]),("mk_sam_observe",[Z,C.c_uint,Z]),("mk_sam_mass",[Z,Z]),("mk_sam_stats",[Z,Z])]:
   f=getattr(self.lib,k);f.restype=C.c_int;f.argtypes=a
  off=[0];entries=[]
  for row in self.M.rows:
   entries.extend(Entry(d,u&((1<<64)-1),u>>64)for d,u in row);off.append(len(entries))
  if 8*257+24*len(entries)+len(self.M.base)>memory:raise Unresolved("SAM compiled row packet cap")
  O=(U*257)(*off);E=(Entry*len(entries))(*entries);rc=C.c_int()
  mode={"auto":0,"direct":1,"batch":2}[query];route={"auto":0,"direct":1,"sorted":2,"wavelet":3}[snapshot]
  self.h=self.lib.mk_sam_new(C.c_char_p(self.M.base),len(self.M.base),O,len(entries),E,horizon,memory,mode,route,C.byref(rc))
  if not self.h:
   if not fallback:raise Unresolved(("SAM prepare",rc.value))
   # Same portable CP, original verified index/direct fallback.
   self.alt=OnlineDirectional(lib,self.cp,horizon,memory,route="auto")
 def call(self,k,*a):
  if not self.h:raise Unresolved("SAM closed")
  rc=getattr(self.lib,k)(self.h,*a)
  if rc:raise Unresolved((k,rc))
 def weights(self):
  if self.alt:return self.alt.weights()
  z=(R*256)();self.call("mk_sam_weights",z);return tuple(x.pair()for x in z)
 def greedy(self):
  if self.alt:return self.alt.greedy()
  z=C.c_int();self.call("mk_sam_greedy",C.byref(z));return z.value
 def observe(self,c):
  if self.alt:return self.alt.observe(c)
  if type(c)is not int or not 0<=c<256:raise ValueError("byte")
  z=R();self.call("mk_sam_observe",c,C.byref(z));return z.pair()
 def mass(self):
  if self.alt:return self.alt.mass()
  z=(R*2)();self.call("mk_sam_mass",z);return tuple(x.pair()for x in z)
 def stats(self):
  if self.alt:return dict(self.alt.stats(),backend="trie/direct fallback")
  z=Stats();self.call("mk_sam_stats",C.byref(z));return dict(structure(z),backend="SAM")
 def certified_greedy(self,committed_history,exact_memory,seconds):
  """Caller must supply exact committed history (not only same length)."""
  c=self.greedy()
  if c>=0:return c,"native_unique"
  h=bytes(committed_history)
  if len(h)!=self.stats()["bytes"]:raise ValueError("history length")
  E=ExactDirectional(self.M,exact_memory,seconds)
  for b in h:E.observe(b)
  z=E.weights();return min(range(256),key=lambda c:(-z[c],c)),"exact_replay"
 def close(self):
  if self.h:self.lib.mk_sam_free(self.h);self.h=None
  if self.alt:self.alt.close();self.alt=None
 def __del__(self):
  try:self.close()
  except Exception:pass
