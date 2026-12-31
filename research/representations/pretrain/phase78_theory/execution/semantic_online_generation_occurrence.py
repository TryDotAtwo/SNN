"""Online occurrence snapshot alternative and external causal barrier flag."""
import ctypes as C
from pathlib import Path
from semantic_online_generation import OnlineGen,GenStats,packet
from semantic_shared_renewal_io import R,U,Z,structure,Unresolved

class OccStats(C.Structure):
 _fields_=[(k,U)for k in ('route','live_events','peak_events','slot_count','peak_slots','live_slots','occ_named','peak_occ_named',
                         'insertions','expirations','compactions','query_count','retire_cut','failed')]
assert C.sizeof(OccStats)==14*8

class OccurrenceGen(OnlineGen):
 def __init__(self,lib,base,gate,horizon,memory,route="auto"):
  self.lib=C.CDLL(str(Path(lib).resolve()));self.h=None
  self.lib.semgen_occ_new.restype=Z;self.lib.semgen_occ_new.argtypes=[Z,U,U,U,U,U,C.c_int,Z]
  self.lib.semgen_free.argtypes=[Z];self.lib.semgen_free.restype=None
  for k,a in [('semgen_launch',[Z,Z,U]),('semgen_weights',[Z,Z]),('semgen_greedy',[Z,Z]),('semgen_observe',[Z,C.c_uint,Z]),
              ('semgen_mass',[Z,Z]),('semgen_stats',[Z,Z]),('semgen_observe_barrier',[Z,C.c_uint,C.c_int,C.c_int,Z]),
              ('semgen_occ_stats',[Z,Z]),('semgen_occ_counts',[Z,U,C.c_uint,Z])]:
   f=getattr(self.lib,k);f.restype=C.c_int;f.argtypes=a
  if any(type(v)is not int or not 0<v<1<<64 for v in (*gate,horizon,memory))or len(gate)!=2 or sum(gate)>=1<<64:raise ValueError("gate/horizon/memory")
  r={"auto":0,"legacy":1,"occurrence":2}[route];base=bytes(base);rc=C.c_int()
  self.h=self.lib.semgen_occ_new(C.c_char_p(base),len(base),*gate,horizon,memory,r,C.byref(rc))
  if not self.h:raise Unresolved(('native occurrence prepare',rc.value))
 def observe(self,c,copy_barrier=False,native_barrier=False):
  """The external hit flags are the actual frozen causal post-byte policy,
  previewed for the chosen/observed byte only. No gold boundary or reset."""
  if type(c)is not int or not 0<=c<256 or type(copy_barrier)is not bool or type(native_barrier)is not bool:raise ValueError("byte/barrier")
  a=R();self.call("semgen_observe_barrier",c,int(copy_barrier),int(native_barrier),C.byref(a));return a.pair()
 def occurrence_stats(self):
  a=OccStats();self.call("semgen_occ_stats",C.byref(a));return structure(a)
 def donor_counts(self,age,c):
  if type(age)is not int or not 0<=age<1<<64 or type(c)is not int or not 0<=c<256:raise ValueError("query")
  a=(U*2)();self.call("semgen_occ_counts",age,c,a);return tuple(map(int,a))
