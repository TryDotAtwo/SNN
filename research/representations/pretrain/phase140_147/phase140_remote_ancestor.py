"""Source-only general suffix-ancestor provider assay against the actual BOP1.
All source row stats and private provider addresses remain private. No new DGR
query, no heldout, no full likelihood claim from the tangent diagnostic."""
import argparse,ctypes as C,hashlib,json,math,mmap,os,resource
from pathlib import Path
from time import perf_counter
import numpy as np
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from phase134_public_tape import FrozenPublicTape
from role_old_law import old_definition
from predictive_state_operations import Work
from phase137_broad_means import Wide
T0=perf_counter()
class Cell(C.Structure):
    _fields_=[('n',C.c_uint64),('tl',C.c_int64),('th',C.c_int64),('pl',C.c_int64),('ph',C.c_int64),('cl',Wide),('ch',Wide)]
class Stats(C.Structure):
    _fields_=[(k,C.c_uint64)for k in ('rows','targets','pairs','missing','docs','overrides')]
def verify_map(f,n,h):
    if os.fstat(f.fileno()).st_size!=n or hashlib.file_digest(f,'sha256').hexdigest()!=h:raise ValueError('actual immutable source mean packet')
    return mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
def main():
    p=argparse.ArgumentParser()
    for k in ('raw','meta','base','partition','tape','means','corrected','control','out','lib'):p.add_argument('--'+k,required=True)
    p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();N=len(raw);W=Work(math.inf,math.inf,a.seconds)
    J=json.loads(Path(a.means).with_suffix('.json').read_text());Q=json.loads(Path(a.corrected).with_suffix('.json').read_text());K=json.loads(Path(a.control).with_suffix('.json').read_text())
    cp=Path(str(a.control)+'.proposal.private.bin').read_bytes();D=old_definition(cp)
    mask=Path(str(a.partition)+'.mask.private.bin').read_bytes()
    if not J['complete']or not Q['complete'] or J['source']!=I or Q['source']!=I or K['source']!=I or D.inner.cp!=old or sha(old)!=J['old_sha256'] or sha(old)!=Q['old_dgr_sha256'] or sha(cp)!=Q['corrected_bop_sha256'] or sha(cp)!=K['cp_sha256'] or sha(mask)!=Q['partition_sha256'] or J['mean_packet']['sha256']!=Q['old_mean_sha256'] or J['bits']!=Q['bits'] or D.model.mask!=int.from_bytes(mask,'little'):raise ValueError('actual same corrected BOP/source provenance')
    S=1<<J['bits'];n=Q['active_corrected_rows'];out=Path(a.out)
    f=C.CDLL(a.lib).remote_ancestor_moments;f.restype=C.c_int;f.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_uint64,C.c_void_p,C.c_uint64,C.c_void_p,C.c_void_p,C.c_uint64,C.c_void_p,C.c_void_p,C.c_uint64,C.c_uint64,C.c_uint,C.c_void_p,C.POINTER(Stats)]
    with FrozenPublicTape(a.tape,old,raw,O,W)as T:
     P=np.asarray(T.B.parent,dtype=np.uint32);V=len(P);depth=np.ones(V,dtype=np.uint64)
     for v in range(1,V):depth[v]+=depth[P[v]]
     start=np.concatenate((np.zeros(1,np.uint64),np.cumsum(depth,dtype=np.uint64)));R=int(start[-1]);A=(Cell*(6*R))();stat=Stats();offset=np.asarray(O,dtype=np.uint64)
     with open(str(a.means)+'.means.private.bin','rb')as mf,open(str(a.corrected)+'.overlay.private.bin','rb')as of:
      with verify_map(mf,16*N,J['mean_packet']['sha256'])as mm,verify_map(of,24*n,Q['overlay']['sha256'])as om:
       mu=np.frombuffer(mm,dtype=np.uint8);ov=np.frombuffer(om,dtype=np.uint8);leaf=np.frombuffer(T.leaf,dtype=np.uint32);Y=np.frombuffer(raw,dtype=np.uint8);M=np.frombuffer(mask,dtype=np.uint8)
       t=perf_counter();r=f(Y.ctypes.data,leaf.ctypes.data,mu.ctypes.data,N,offset.ctypes.data,len(O)-1,M.ctypes.data,ov.ctypes.data,n,P.ctypes.data,start.ctypes.data,V,R,J['bits'],C.addressof(A),C.byref(stat));elapsed=perf_counter()-t
       del mu,ov,leaf,Y,M
     if r or stat.rows!=N or stat.targets!=sum(max(0,b-a0-2)for a0,b in zip(O,O[1:])) or stat.overrides!=n or stat.docs!=len(O)-1:raise ValueError(('actual full causal source scan',r))
     # 6 cells per leaf/ancestor pair: previous group=0/1, remote group=0/1/missing.
     # Exact covariance numerator lower/upper within fixed local/hard stratum:
     # n Σμ_t μ_p − (Σμ_t)(Σμ_p). This is a source tangent, not paid likelihood.
     q=atomic_bytes(str(out)+'.cells.private.bin',memoryview(A).cast('B'));m=0;nonempty=0;nonzero=0;neg=0;pos=0
     for i in range(6*R):
      a0=A[i]
      if not a0.n:continue
      nonempty+=1;m+=a0.n
      if i%3==2:continue
      z=[a0.tl*a0.pl,a0.tl*a0.ph,a0.th*a0.pl,a0.th*a0.ph]
      lo=a0.n*a0.cl.value()-max(z);hi=a0.n*a0.ch.value()-min(z)
      if lo>0:pos+=1
      if hi<0:neg+=1
     assert m==stat.pairs+stat.missing
     R0=dict(source=I,corrected_bop_sha256=sha(cp),complete=True,bits=J['bits'],leaf_ancestor_pairs=R,contexts=V,cell_bytes=C.sizeof(Cell),cells=q,statistics={k:getattr(stat,k)for k,_ in Stats._fields_},nonempty_strata=nonempty,positive_conditional_covariance_strata=pos,negative_conditional_covariance_strata=neg,native_seconds=elapsed,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='source-only directed conditional neutral covariance after public previous and remote hard group, latest strictly remote same ancestor, no paid likelihood or heldout')
     atomic_bytes(out.with_suffix('.json'),(json.dumps(R0,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in R0.items()if k!='cells'},sort_keys=True),flush=True)
if __name__=='__main__':main()
