"""Source-only whole raw barrier score; same original base raw denominator."""
import ctypes as C
from pathlib import Path
from semantic_shared_renewal_io import U,I,Z,Score,structure,Unresolved
from semantic_shared_renewal_batch import BatchPrepared
class BarrierStats(C.Structure):
 _fields_=[(k,U)for k in ('cuts','old_terms','new_terms','merged_strict','removed_longer','removed_censor','named_clone','strict_named')]+[(k,C.c_double)for k in ('transform_seconds','score_seconds','total_seconds')]
class BarrierPrepared(BatchPrepared):
 def __init__(self,*a,**k):
  super().__init__(*a,**k);f=self.lib.sio_barrier_score;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,I,U,C.c_double,Z,Z]
 def barrier(self,hits,ns,ga,gb,fee,memory,seconds):
  hits=tuple(sorted(set(hits)));assert hits;X=(C.c_uint32*len(hits))(*hits);z=Score();s=BarrierStats();rc=self.lib.sio_barrier_score(self.h,X,len(hits),C.c_char_p(ns),len(ns),ga,gb,fee,memory,seconds,C.byref(z),C.byref(s))
  if rc:raise Unresolved(('barrier source score',rc))
  return structure(z),structure(s)
