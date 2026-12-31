"""Grouped exact donor counts with float proposal coefficients; not acceptance."""
import ctypes as C
import numpy as np
from pathlib import Path
from semantic_shared_renewal_io import U,Z,structure,Unresolved
class Stats(C.Structure):
 _fields_=[(k,U)for k in ('positions','lengths','rank_rows','group_slots','positive_visits','den_updates','strict_visits','named_peak')]+[('seconds',C.c_double)]
def lift(bank,lib,Q,D,nq,nd,L,Ld,Ls,memory,seconds):
 if not bank.h or not bank.prepared.h:raise Unresolved('closed rank bank')
 n=bank.plan['bytes']
 def keyarray(x):
  a=np.asarray(x)
  if a.shape!=(n,) or a.dtype.kind not in 'iu' or (n and (int(a.min())<0 or int(a.max())>0xffffffff)):raise ValueError('key IDs')
  return np.ascontiguousarray(a,dtype=np.uint32)
 Q=keyarray(Q);D=keyarray(D)
 L=np.ascontiguousarray(L,dtype=np.float64);Ld=np.ascontiguousarray(Ld,dtype=np.float64);Ls=np.ascontiguousarray(Ls,dtype=np.float64)
 assert Q.shape==D.shape==(n,) and L.ndim==2 and L.shape[1]==n and Ld.shape==Ls.shape==(n,)
 assert np.all(np.isfinite(L)) and np.all(np.isfinite(Ld)) and np.all(np.isfinite(Ls))
 # Caller passes actual K of Prepared; native reads K independently, shape must match.
 
 X=C.CDLL(str(Path(lib).resolve()));f=X.sio_feature_lift;f.restype=C.c_int;f.argtypes=[Z,Z,Z,U,U,U,Z,Z,Z,U,C.c_double,Z,Z]
 out=np.zeros((nq,nd),np.float64);s=Stats()
 rc=f(bank.h,Q.ctypes.data,D.ctypes.data,nq,nd,L.shape[0],L.ctypes.data,Ld.ctypes.data,Ls.ctypes.data,memory,seconds,out.ctypes.data,C.byref(s))
 if rc or not np.all(np.isfinite(out)):raise Unresolved(('feature lift',rc))
 return out,structure(s)
