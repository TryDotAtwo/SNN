"""Actual broad neutral row evidence on the native old causal suffix tree."""
import argparse,ctypes as C,json,resource,mmap,hashlib,os,sys
from pathlib import Path
from time import perf_counter
import numpy as np
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from phase134_public_tape import FrozenPublicTape
from predictive_state_operations import Work
from phase137_broad_means import Wide
import math
T0=perf_counter()
class LeafCount(C.Structure):_fields_=[('calls',C.c_uint64),('celllo',Wide*4),('cellhi',Wide*4)]
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','tape','means','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();J=json.loads(Path(a.means).with_suffix('.json').read_text());N=len(raw);W=Work(math.inf,math.inf,a.seconds)
 if sys.byteorder!='little' or not J['complete']or J['source']!=I or J['old_sha256']!=sha(old)or J['mean_packet']['bytes']!=16*N:raise ValueError('actual broad mean/source identity')
 with FrozenPublicTape(a.tape,old,raw,O,W)as T:
  K=len(T.B.rows);A=(LeafCount*K)()
  with Path(str(a.means)+'.means.private.bin').open('rb')as f:
   if os.fstat(f.fileno()).st_size!=16*N or hashlib.file_digest(f,'sha256').hexdigest()!=J['mean_packet']['sha256']:raise ValueError('actual mean packet integrity')
   with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)as m:
    X=np.frombuffer(m,dtype=np.uint8);Y=np.frombuffer(T.leaf,dtype='<u4');O0=np.asarray(O,dtype=np.uint64);lib=C.CDLL(str(Path(a.lib).resolve()));fn=lib.broad_leaf_counts;fn.argtypes=[C.c_void_p,C.c_void_p,C.c_uint64,C.c_void_p,C.c_uint64,C.c_uint,C.c_uint64,C.c_uint64,C.POINTER(LeafCount)];fn.restype=C.c_int;t=perf_counter()
    rc=fn(X.ctypes.data,Y.ctypes.data,N,O0.ctypes.data,len(O)-1,J['bits'],1,K,A);seconds=perf_counter()-t;del X,Y,O0
    if rc:raise ArithmeticError('actual native causal context row counts '+str(rc))
  if sum(x.calls for x in A)!=J['row_counts']['calls'] or any(sum(x.celllo[j].value()for x in A)!=J['row_counts']['celllo'][j]or sum(x.cellhi[j].value()for x in A)!=J['row_counts']['cellhi'][j]for j in range(4)):raise AssertionError('actual pooled complete causal counts')
  v=memoryview(A).cast('B');q=atomic_bytes(str(a.out)+'.counts.private.bin',v);v.release()
  R=dict(complete=True,source=I,old_sha256=sha(old),bits=J['bits'],partition_sha256=J['partition_sha256'],mean_sha256=J['mean_packet']['sha256'],base_sha256=sha(T.base),leaf_packet_sha256=T.receipt['leaf_packet']['sha256'],leaf_rows=K,nonempty_contexts=sum(x.calls>0 for x in A),calls=int(sum(x.calls for x in A)),count_packet=q,native_seconds=seconds,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='actual causal prebyte FNG leaf broad neutral expected joint rows, no old replay, exact complete pool recovers prior full counts')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(R,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in R.items()if k not in('count_packet','partition_sha256','mean_sha256','leaf_packet_sha256')},sort_keys=True),flush=True)
if __name__=='__main__':main()
