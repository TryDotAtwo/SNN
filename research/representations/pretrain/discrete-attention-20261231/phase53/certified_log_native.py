"""CPU native signed-log accumulation; GPU ABI shared, GPU not executed."""
from certified_log_accumulation import *
from pathlib import Path
import numpy as np
import ctypes as C

def native_select(rows,wordbits=64):
 R=[canonical(r)for r in rows];p,M=precision(R,wordbits)
 if not R:raise ValueError('empty')
 if p is None or wordbits>64:return select(R,wordbits)
 file=Path(__file__).with_name('certified_log_csr.so')
 if not file.exists():return select(R,wordbits)
 V=sorted(set(n for r in R for n,c in r));I={n:i for i,n in enumerate(V)}
 if len(V)>2**32:return select(R,wordbits)
 B=[log2_bounds(n,p)for n in V]
 lo=np.array([x for x,y in B],dtype=np.int64);hi=np.array([y for x,y in B],dtype=np.int64)
 L=[0];ids=[];cs=[]
 for row in R:
  ids.extend(I[n]for n,c in row);cs.extend(c for n,c in row);L.append(len(ids))
 off=np.array(L,dtype=np.int64);idx=np.array(ids,dtype=np.uint32);co=np.array(cs,dtype=np.int64)
 l=np.empty(len(R),dtype=np.int64);u=np.empty(len(R),dtype=np.int64)
 op=C.CDLL(str(file)).log_score_csr
 P=C.c_void_p;op.argtypes=[P,P,P,P,P,C.c_size_t,C.c_size_t,C.c_size_t,P,P];op.restype=C.c_int
 result=op(*(a.ctypes.data for a in (off,idx,co,lo,hi)),len(R),len(ids),len(V),l.ctypes.data,u.ctypes.data)
 if result:return select(R,wordbits)
 S=np.flatnonzero(u>=l.max()).tolist()
 j,k=survivor_max(R,S,wordbits)
 return j,dict(method='native CSR+exact',survivors=len(S),precision=p,gross=M,terms=len(ids),masses=len(V))
