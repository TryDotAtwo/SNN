"""Sparse certified whole raw score consumer for an existing SIO Prepared.
A coarse result is an exact outward enclosure, not exact point law or split.
"""
import ctypes as C
from pathlib import Path
from time import monotonic
from semantic_shared_renewal_io import U,I,Z,R,S,structure,Unresolved

class Prep(C.Structure):
 _fields_=[("raw",R),("relative",R)]+[(k,U)for k in ("bytes","active","terms","old_coeffs","inverse_steps","named")]+[("seconds",C.c_double)]
class Score(C.Structure):
 _fields_=[("raw",R),("relative_paid",R),("sign",C.c_int32),("mode",C.c_uint32)]+[(k,U)for k in ("changed","unchanged_blocks","skipped","old_coeffs","semantic_coeffs","hull_queries","segments","named_scratch")]+[("seconds",C.c_double)]
assert C.sizeof(Prep)==120 and C.sizeof(Score)==144

def cmp(a,b):
 m,e=a;n,f=b
 if not m or not n:return (bool(m)>bool(n))-(bool(m)<bool(n))
 return (e>f)-(e<f) if e!=f else (m>n)-(m<n)
def lo(a,b):return a if cmp(a,b)<=0 else b
def hi(a,b):return a if cmp(a,b)>=0 else b
def intersection(a,b):
 z=hi(a[0],b[0]),lo(a[1],b[1])
 if cmp(*z)>0:raise AssertionError("disjoint certified enclosures")
 return z
ONE=((1<<63,-63),(1<<63,-63))
def decision(candidate,target=ONE):
 if cmp(candidate[1],target[0])<=0:return "non_improving"
 if cmp(candidate[0],target[1])>0:return "strict_improvement"
 return "unresolved"
def left(t,seconds):
 if seconds<0:return -1.
 q=seconds-(monotonic()-t)
 if q<=0:raise Unresolved("time cap")
 return q

class DoobPrepared:
 def __init__(self,lib,prepared,reference,ga,gb,memory,seconds):
  if not prepared.h:raise ValueError("closed SIO")
  self.prepared=prepared;self.h=None
  self.lib=C.CDLL(str(Path(lib).resolve()))
  for name,restype,args in (
   ("sio_doob_prepare",Z,[Z,Z,U,U,U,U,C.c_double,Z,Z]),
   ("sio_doob_free",None,[Z]),
   ("sio_doob_score",C.c_int,[Z,Z,U,U,U,I,U,C.c_double,C.c_int,Z])):
   f=getattr(self.lib,name);f.restype=restype;f.argtypes=args
  self._gate(ga,gb,reference=True);self._resource(memory,seconds)
  p=bytes(reference);out=Prep();rc=C.c_int()
  self.h=self.lib.sio_doob_prepare(prepared.h,C.c_char_p(p),len(p),ga,gb,memory,seconds,C.byref(out),C.byref(rc))
  if not self.h:raise Unresolved(("Doob reference preparation",rc.value))
  self.plan=structure(out)
  self.named=self.plan['named']
 @staticmethod
 def _gate(ga,gb,reference=False):
  if type(ga)is not int or type(gb)is not int or min(ga,gb)<0 or not 0<ga+gb<1<<64 or reference and not ga:raise ValueError("gate")
 @staticmethod
 def _resource(memory,seconds):
  if type(memory)is not int or not 0<memory<1<<64 or not isinstance(seconds,(int,float))or not __import__('math').isfinite(seconds):raise ValueError("resource")
 def close(self):
  if self.h:self.lib.sio_doob_free(self.h);self.h=None
 def __del__(self):
  try:self.close()
  except Exception:pass
 def score(self,ns,ga,gb,fee,memory,seconds,mode=0):
  if not self.h or not self.prepared.h:raise Unresolved("closed preparation")
  self._gate(ga,gb);self._resource(memory,seconds)
  if type(fee)is not int or not -(1<<63)<=fee<1<<63 or mode not in (0,1):raise ValueError("fee/mode")
  if memory<=self.named:raise Unresolved("combined named reference + candidate cap")
  p=bytes(ns);out=Score()
  rc=self.lib.sio_doob_score(self.h,C.c_char_p(p),len(p),ga,gb,fee,memory-self.named,seconds,mode,C.byref(out))
  if rc:raise Unresolved(("sparse Doob candidate",mode,rc))
  return structure(out)
 def screen(self,ns,ga,gb,fee,memory,seconds,target=ONE,refine=True,fallback=False):
  """Only certified strict paid decisions; optional exact SIO fallback.
  Full law/complete-vs-pending split consumers should call SIO directly.
  """
  t=monotonic();stages=[];z=None;refusal=None
  def add(x):
   nonlocal z
   stages.append(x)
   if z is None:z={k:x[k]for k in ("raw","relative_paid")}
   else:
    for k in z:z[k]=intersection(z[k],x[k])
  for mode in range(1+bool(refine)):
   try:add(self.score(ns,ga,gb,fee,memory,left(t,seconds),mode))
   except Unresolved as e:refusal=str(e);break
   q=decision(z["relative_paid"],target)
   if q!="unresolved":return dict(**z,decision=q,stages=stages,refusal=None,seconds=monotonic()-t)
  if fallback:
   try:
    add(self.prepared.score(ns,ga,gb,fee,left(t,seconds)))
    return dict(**z,decision=decision(z["relative_paid"],target),stages=stages,refusal=refusal,seconds=monotonic()-t)
   except Unresolved as e:refusal=str(e)
  return dict(**(z or {}),decision="unresolved",stages=stages,refusal=refusal,seconds=monotonic()-t)
