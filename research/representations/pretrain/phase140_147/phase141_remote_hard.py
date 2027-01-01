"""Directed public odds source ledger for strict remote ancestor matches.
Same causal strata as phase140; no old observer; grouped raw bounds, not a
decoded portable remote model until the selected policy is serialized."""
import argparse,ctypes as C,hashlib,json,math,mmap,os,resource
from pathlib import Path
from time import perf_counter
import numpy as np
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from phase134_public_tape import FrozenPublicTape
from role_old_law import old_definition
from predictive_state_operations import Work
from broad_mass_packet import MassPacket
from phase140_remote_ancestor import verify_map,Stats
T0=perf_counter()
class Cell(C.Structure):
 _fields_=[('n',C.c_uint64)]+[(k,C.c_int64)for k in ('dl','dh','vl','vh')]
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','mass','tape','corrected-q','control','ancestor','out','lib'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();N=len(raw);W=Work(math.inf,math.inf,a.seconds)
 Q=json.loads(Path(a.corrected_q).with_suffix('.json').read_text());J=json.loads(Path(a.ancestor).with_suffix('.json').read_text());K=json.loads(Path(a.control).with_suffix('.json').read_text());cp=Path(str(a.control)+'.proposal.private.bin').read_bytes();D=old_definition(cp)
 if not Q['complete']or not J['complete']or Q['source']!=I or J['source']!=I or K['source']!=I or D.inner.cp!=old or sha(old)!=Q['old_sha256'] or sha(cp)!=Q['corrected_bop_sha256']or sha(cp)!=K['cp_sha256']or sha(cp)!=J['corrected_bop_sha256']or Q['bits']!=J['bits']:raise ValueError('actual same corrected BOP/source')
 bits=Q['bits'];n=Q['rows'];out=Path(a.out);f=C.CDLL(a.lib).remote_hard_moments;f.restype=C.c_int
 f.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_uint64,C.c_void_p,C.c_uint64,C.c_void_p,C.c_void_p,C.c_uint64,C.c_void_p,C.c_void_p,C.c_uint64,C.c_uint64,C.c_uint,C.c_void_p,C.POINTER(Stats)]
 with MassPacket(a.mass,a.partition,old,raw,O)as M,FrozenPublicTape(a.tape,old,raw,O,W)as T:
  if M.receipt['mass']['sha256']!=Q['mass_sha256']or sha(M.mask_bytes)!=Q['partition_sha256']or M.mask!=D.model.mask or T.base!=D.base_cp:raise ValueError('actual same immutable q, mask and context')
  P=np.asarray(T.B.parent,dtype=np.uint32);V=len(P);depth=np.ones(V,dtype=np.uint64)
  for v in range(1,V):depth[v]+=depth[P[v]]
  start=np.concatenate((np.zeros(1,np.uint64),np.cumsum(depth,dtype=np.uint64)));R=int(start[-1]);A=(Cell*(6*R))();stat=Stats();offset=np.asarray(O,dtype=np.uint64)
  if V!=J['contexts']or R!=J['leaf_ancestor_pairs']:raise ValueError('actual same provider geometry')
  with open(str(a.corrected_q)+'.q.private.bin','rb')as of:
   with verify_map(of,24*n,Q['q']['sha256'])as om:
    mass=M.masses;mu=np.frombuffer(mass,dtype=np.uint8);ov=np.frombuffer(om,dtype=np.uint8);leaf=np.frombuffer(T.leaf,dtype=np.uint32);Y=np.frombuffer(raw,dtype=np.uint8);X=np.frombuffer(M.mask_bytes,dtype=np.uint8)
    t=perf_counter();r=f(Y.ctypes.data,leaf.ctypes.data,mu.ctypes.data,N,offset.ctypes.data,len(O)-1,X.ctypes.data,ov.ctypes.data,n,P.ctypes.data,start.ctypes.data,V,R,bits,C.addressof(A),C.byref(stat));elapsed=perf_counter()-t
    del mu,ov,leaf,Y,X;mass.release()
  Z={k:getattr(stat,k)for k,_ in Stats._fields_}
  if r or Z!=J['statistics']:raise ValueError(('actual same full source causal strata',r))
  with open(str(a.ancestor)+'.cells.private.bin','rb')as mf:
   with verify_map(mf,72*6*R,J['cells']['sha256'])as mm:
    X=np.ndarray((6*R,),dtype='<u8',buffer=mm,strides=(72,));Y=np.ndarray((6*R,),dtype='<u8',buffer=A,strides=(40,))
    if not np.array_equal(X,Y):raise ValueError('actual identical cell activations')
    del X,Y
  q=atomic_bytes(str(out)+'.cells.private.bin',memoryview(A).cast('B'))
  pos=neg=0
  for a0 in A:
   if a0.dl>0:pos+=1
   if a0.dh<0:neg+=1
  R0=dict(source=I,corrected_bop_sha256=sha(cp),complete=True,bits=bits,leaf_ancestor_pairs=R,contexts=V,cell_bytes=C.sizeof(Cell),cells=q,statistics=Z,positive_residual_strata=pos,negative_residual_strata=neg,native_seconds=elapsed,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='actual same strict remote public group causal strata, exact directed D,V odds moments; all-rate bounds applicable; no full portable policy score')
  atomic_bytes(out.with_suffix('.json'),(json.dumps(R0,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in R0.items()if k!='cells'},sort_keys=True),flush=True)
if __name__=='__main__':main()
