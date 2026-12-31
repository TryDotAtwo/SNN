"""ctypes exact outward shared PPM/COPY semantic renewal session.
Root controls raw access. No corpus or auto-fit here.
"""
import ctypes as C
import struct,math
from pathlib import Path
from fractions import Fraction as F
U=C.c_uint64;I=C.c_int64;Z=C.c_void_p
class S(C.Structure):
 _fields_=[('m',U),('e',I)]
 def pair(self):return int(self.m),int(self.e)
class R(C.Structure):
 _fields_=[('lo',S),('hi',S)]
 def pair(self):return self.lo.pair(),self.hi.pair()
class Plan(C.Structure):
 _fields_=[('baseline',R),('base_inverse',R)]+[(k,U)for k in ('raw_bytes','ppm_records','ppm_dropped','ppm_capacity','copy_events','copy_named_peak')]+[(k,C.c_double)for k in ('ppm_seconds','copy_seconds','baseline_seconds','total_seconds')]
class Score(C.Structure):
 _fields_=[(k,R)for k in ('raw','relative_paid','complete','censor')]+[('sign',C.c_int32),('pad',C.c_uint32),('terms',U),('ring_bytes',U),('seconds',C.c_double)]
class Posterior(C.Structure):
 _fields_=[('backward',R),('forward',R)]+[(k,U)for k in ('active','terms','named_scratch')]+[(k,C.c_double)for k in ('backward_seconds','forward_seconds','total_seconds')]
class Oracle(C.Structure):
 _fields_=[('relative_paid_upper',S),('excluded',C.c_int32),('pad',C.c_uint32),('seconds',C.c_double)]
assert tuple(map(C.sizeof,(S,R,Plan,Score,Posterior,Oracle)))==(16,32,144,160,112,32)
def structure(q):
 return {k:(x.pair()if isinstance(x,(S,R))else x)for k,t in q._fields_ if k!='pad'for x in (getattr(q,k),)}
def nsl_counts(w):
 if len(w)<12 or w[:4]!=b'NSL1':raise ValueError('NSL1')
 n=struct.unpack_from('<Q',w,4)[0];i=12;z=0
 for _ in range(n):
  if i+12>len(w):raise ValueError('truncated NSL1')
  p,k=struct.unpack_from('<QI',w,i);i+=12+37*k;z+=k
 if i!=len(w):raise ValueError('NSL1 length')
 return n,z
def approximate_endpoint(q):
 m,e=q
 if not m or e<-1200:return 0.
 if e>1024:return float('inf')
 try:return math.ldexp(float(m),e)
 except OverflowError:return float('inf')
def midpoint(q):
 a,b=map(approximate_endpoint,q);return (a+b)/2
class Unresolved(RuntimeError):pass
class Prepared:
 def __init__(self,lib,raw,depth,arena,K,copy_a,copy_b,memory,seconds):
  self.lib=C.CDLL(str(Path(lib).resolve()));self.h=None;D=C.c_double;z=Z
  for k,r,arg in (
   ('sio_prepare',z,[z,U,U,U,U,U,U,U,D,z,z]),('sio_free',None,[z]),
   ('sio_score',C.c_int,[z,z,U,U,U,I,D,z]),('sio_oracle',C.c_int,[z,z,U,I,D,z]),
   ('sio_posterior',C.c_int,[z,z,U,U,U,z,U,z,U,U,D,z])):
   f=getattr(self.lib,k);f.restype=r;f.argtypes=arg
  raw=bytes(raw);p=Plan();rc=C.c_int();self.h=self.lib.sio_prepare(C.c_char_p(raw),len(raw),depth,arena,K,copy_a,copy_b,memory,seconds,C.byref(p),C.byref(rc))
  if not self.h:raise Unresolved(('immutable PPM/COPY preparation',rc.value))
  self.plan=structure(p)
 def close(self):
  if self.h:self.lib.sio_free(self.h);self.h=None
 def __del__(self):
  try:self.close()
  except Exception:pass
 def score(self,ns,ga,gb,fee,seconds):
  ns=bytes(ns);q=Score();rc=self.lib.sio_score(self.h,C.c_char_p(ns),len(ns),ga,gb,fee,seconds,C.byref(q))
  if rc:raise Unresolved(('full candidate score',rc))
  return structure(q)
 def oracle(self,ns,fee,seconds):
  ns=bytes(ns);q=Oracle();rc=self.lib.sio_oracle(self.h,C.c_char_p(ns),len(ns),fee,seconds,C.byref(q))
  if rc:raise Unresolved(('whole arbitrary gate upper',rc))
  return structure(q)
 def posterior(self,ns,ga,gb,memory,seconds):
  ns=bytes(ns);n,m=nsl_counts(ns);A=(R*n)();B=(R*m)();q=Posterior()
  rc=self.lib.sio_posterior(self.h,C.c_char_p(ns),len(ns),ga,gb,A,n,B,m,memory,seconds,C.byref(q))
  if rc:raise Unresolved(('sparse positive posterior',rc))
  return tuple(x.pair()for x in A),tuple(x.pair()for x in B),structure(q)

