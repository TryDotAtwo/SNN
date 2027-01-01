"""Actual shared exact directed broad mean grid and all-use counts."""
import argparse,ctypes as C,json,resource,mmap,hashlib,os,sys
from pathlib import Path
from time import perf_counter
import numpy as np
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
T0=perf_counter()
class Stats(C.Structure):_fields_=[(s,C.c_uint64)for s in ('rows','forced','positive','negative','lower_zero','wide')]
class Wide(C.Structure):
 _fields_=[('lo',C.c_uint64),('hi',C.c_int64)]
 def value(self):return (int(self.hi)<<64)+int(self.lo)
class Counts(C.Structure):_fields_=[(s,C.c_uint64)for s in ('calls','docs','roles')]+[('celllo',Wide*4),('cellhi',Wide*4)]+[(s,Wide)for s in ('mlo','mhi','pairlo','pairhi')]
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','mass','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();out=Path(a.out);J=json.loads(Path(a.mass).with_suffix('.json').read_text());K=json.loads(Path(a.partition).with_suffix('.json').read_text());mask=Path(str(a.partition)+'.mask.private.bin').read_bytes();N=len(raw)
 if sys.byteorder!='little' or not J['complete']or J['source']!=I or J['old_sha256']!=sha(old)or K['source']!=I or K['old_sha256']!=sha(old)or J['partition_sha256']!=sha(mask)or K['private_mask']['sha256']!=sha(mask)or J['query_events']!=N or J['mass']['bytes']!=32*N:raise ValueError('actual same full broad set source')
 dst=Path(str(out)+'.means.private.bin');tmp=Path(str(dst)+'.part');meta=out.with_suffix('.json')
 if dst.exists()or tmp.exists()or meta.exists():raise FileExistsError('actual reusable broad packet')
 disk=os.statvfs(out.parent)
 if disk.f_bavail*disk.f_frsize<16*N:raise MemoryError('actual broad packet disk')
 with open(str(a.mass)+'.mass.private.bin','rb')as f:
  if os.fstat(f.fileno()).st_size!=32*N or hashlib.file_digest(f,'sha256').hexdigest()!=J['mass']['sha256']:raise ValueError('actual immutable mass packet integrity')
  with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)as q:
   X=np.frombuffer(q,np.uint8);Y=np.frombuffer(raw,np.uint8);B=np.frombuffer(mask,np.uint8);O0=np.asarray(O,np.uint64);lib=C.CDLL(str(Path(a.lib).resolve()));f0=lib.broad_mean_grid;f0.argtypes=[C.c_void_p,C.c_void_p,C.c_uint64,C.c_void_p,C.c_uint,C.c_void_p,C.POINTER(Stats)];f0.restype=C.c_int
   f1=lib.broad_grid_counts;f1.argtypes=[C.c_void_p,C.c_uint64,C.c_void_p,C.c_uint64,C.c_uint,C.c_uint64,C.POINTER(Counts)];f1.restype=C.c_int
   fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.ftruncate(fd,16*N);os.close(fd)
   try:
    A=np.memmap(tmp,dtype='<i8',mode='r+',shape=(N,2));S=Stats();V=Counts();t=perf_counter();bits=J['bits']
    rc=f0(Y.ctypes.data,X.ctypes.data,N,B.ctypes.data,bits,A.ctypes.data,C.byref(S));prep=perf_counter()-t
    if rc or S.rows!=N:raise ArithmeticError('actual broad mean grid refusal '+str(rc))
    t=perf_counter();rc=f1(A.ctypes.data,N,O0.ctypes.data,len(O)-1,bits,1,C.byref(V));elapsed=perf_counter()-t
    if rc or V.roles!=sum(max(0,b-a-1)for a,b in zip(O,O[1:]))or V.calls!=sum(max(0,b-a-2)for a,b in zip(O,O[1:])):raise ArithmeticError('actual broad source row count extent')
    A.flush();del A;del X,Y,B,O0;os.replace(tmp,dst)
   except BaseException:
    tmp.unlink(missing_ok=True);raise
 with dst.open('rb')as f:hh=hashlib.file_digest(f,'sha256').hexdigest()
 r=dict(complete=True,source=I,old_sha256=sha(old),partition_sha256=sha(mask),mass_sha256=J['mass']['sha256'],bits=bits,mean_packet=dict(bytes=16*N,sha256=hh),profile={k:int(getattr(S,k))for k,_ in S._fields_},row_counts=dict(calls=V.calls,docs=V.docs,roles=V.roles,celllo=[x.value()for x in V.celllo],cellhi=[x.value()for x in V.cellhi],count_denominator=4*(1<<bits)**2,mu_sum_ticks=[V.mlo.value(),V.mhi.value()],pair_sum_ticks=[V.pairlo.value(),V.pairhi.value()]),prepare_seconds=prep,count_seconds=elapsed,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='exact directed broad binary set mean grid, all actual BRC1 causal role calls with first raw byte skipped and first role fair; no old replay')
 atomic_bytes(meta,(json.dumps(r,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in r.items()if k not in('partition_sha256','mass_sha256','mean_packet')},sort_keys=True),flush=True)
if __name__=='__main__':main()
