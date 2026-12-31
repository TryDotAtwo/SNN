"""Absolute-gauge batched exact outward scorer over existing SIO preparation."""
import ctypes as C
from pathlib import Path
from time import monotonic
from semantic_shared_renewal_io import Prepared,Score,structure,Unresolved,U,Z
from semantic_shared_renewal_batch import packet

class Stats(C.Structure):
 _fields_=[(k,U)for k in ("candidates","heads","ports","positions","copy_records","runs","range_runs","range_nodes",
 "structural_push_adds","structural_leaf_merges","preflight_ops","direct_proxy","range_proxy","actual_products","actual_adds",
 "actual_pushes","actual_merges","old_coeffs","semantic_coeffs","named_bytes","route")]+[(k,C.c_double)for k in ("packet_seconds","preflight_seconds","score_seconds","total_seconds")]
assert C.sizeof(Stats)==200

class AbsoluteBatch:
 def __init__(self,prepared,lib):
  if not prepared.h:raise ValueError("closed SIO")
  self.prepared=prepared;self.lib=C.CDLL(str(Path(lib).resolve()))
  f=self.lib.sio_absolute_batch;f.restype=C.c_int;f.argtypes=[Z,Z,U,U,U,C.c_double,C.c_int,Z,Z]
 def batch(self,heads,candidates,memory,seconds,route="auto",fallback=False):
  """Auto chooses direct compressed runs or positive range tree by actual
  named work and cap; not a wall guarantee. Optional existing SIO fallback
  only within remaining declared time, never returns partial candidates."""
  if not self.prepared.h:raise Unresolved("closed SIO")
  if type(memory)is not int or not 0<memory<1<<64:raise ValueError("memory")
  if not isinstance(seconds,(int,float))or not __import__('math').isfinite(seconds):raise ValueError("seconds")
  t=monotonic();heads=tuple(heads);candidates=tuple(candidates);p=packet(heads,candidates)
  out=(Score*len(candidates))();s=Stats();r={"auto":0,"direct_runs":1,"range":2}[route]
  budget=-1. if seconds<0 else seconds-(monotonic()-t)
  if budget<=0 and seconds>=0:raise Unresolved("packet time cap")
  rc=self.lib.sio_absolute_batch(self.prepared.h,C.c_char_p(p),len(p),len(candidates),memory,budget,r,out,C.byref(s))
  if not rc:return tuple(structure(x)for x in out),dict(structure(s),wrapper_seconds=monotonic()-t)
  if not fallback:raise Unresolved(("absolute batched score",rc))
  rem=-1. if seconds<0 else seconds-(monotonic()-t)
  if seconds>=0 and rem<=0:raise Unresolved(("absolute batch refused within total cap",rc))
  if hasattr(self.prepared,"batch"):
   q,m=self.prepared.batch(heads,candidates,memory,rem,"auto")
   return q,dict(route="existing_batch_fallback",previous_rc=rc,existing=m,wrapper_seconds=monotonic()-t)
  q=[]
  for h,a,b,f in candidates:
   rem=-1. if seconds<0 else seconds-(monotonic()-t)
   if seconds>=0 and rem<=0:raise Unresolved("fallback time cap")
   q.append(self.prepared.score(heads[h],a,b,f,rem))
  return tuple(q),dict(route="existing_scalar_fallback",previous_rc=rc,wrapper_seconds=monotonic()-t)
