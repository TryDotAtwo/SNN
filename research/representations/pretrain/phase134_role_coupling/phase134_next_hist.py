"""Actual complete next-byte support by public pre-byte atom, TRAIN only.
No probability query. Private sparse histogram; aggregate receipt only.
"""
import argparse,hashlib,json,math,mmap,os,resource,sys
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import atomic_bytes,meta_source
from phase134_public_postings import FrozenPostings
from phase134_public_tape import FrozenPublicTape
from predictive_state_operations import Work,Refused
from pst_structured_memory_fit import Physical

def build(T,P,phys,W,root):
 import numpy as np
 if sys.byteorder!='little':raise Refused('native little endian histogram ABI')
 N=T.N;t=perf_counter();root=Path(root);meta=root.with_suffix('.json');data=Path(str(root)+'.hist.private.bin')
 if meta.exists()or data.exists():raise FileExistsError('actual shared histogram already exists')
 # Known packed arrays: key/unique/count and source endpoint mask.
 # Additional sorting/allocator scratch controlled by hard AS limit.
 phys.admit(8*5*N);W.charge(N,N+P.records,'actual packed next-byte key')
 if N>0:
  X=np.frombuffer(T.leaf,dtype='<u4');Y=np.frombuffer(T.raw,dtype=np.uint8)
  Z=X[:-1].astype(np.uint64);Z<<=16;Z|=(Y[:-1].astype(np.uint64)<<8);Z|=Y[1:]
  # Only actual document boundary indices, nonempty docs, final t=N-1 already absent.
  sentinel=np.uint64((1<<64)-1);ends={b-1 for a,b in zip(T.O,T.O[1:])if a<b and b<N}
  if ends:Z[np.fromiter(ends,dtype=np.intp,count=len(ends))]=sentinel
  K,C=np.unique(Z,return_counts=True);del Z,X,Y
  if len(K)and K[-1]==sentinel:K=K[:-1];C=C[:-1]
 else:K=np.empty(0,dtype=np.uint64);C=np.empty(0,dtype=np.uint64)
 expected=N-sum(a<b for a,b in zip(T.O,T.O[1:]));n=int(C.sum())
 if n!=expected:raise AssertionError('actual complete next-byte count')
 M=np.empty(len(K),dtype=[('key','<u8'),('count','<u8')]);M['key']=K;M['count']=C;del K,C
 W.charge(len(M),P.records+len(M),'actual next-byte support grouping')
 q=atomic_bytes(data,memoryview(M).cast('B'));R=dict(complete=True,source=T.receipt['source'],leaf_sha256=T.receipt['leaf_packet']['sha256'],atoms=len(P.atoms),rows=len(M),occurrences=n,bytes=q['bytes'],sha256=q['sha256'],full_seconds=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(meta,(json.dumps(R,indent=2)+'\n').encode());return R

class NextHist:
 def __init__(self,root,T,P,W,phys):
  import numpy as np
  t=perf_counter();q=Path(root);J=json.loads(q.with_suffix('.json').read_text());r=T.receipt;self.M=None;self.m=None
  if not J['complete']or J['source']!=r['source']or J['leaf_sha256']!=r['leaf_packet']['sha256']or J['atoms']!=len(P.atoms)or J['bytes']!=16*J['rows']:raise ValueError('actual next support source/leaf/atom identity')
  p=Path(str(q)+'.hist.private.bin')
  with p.open('rb')as f:
   if os.fstat(f.fileno()).st_size!=J['bytes']or hashlib.file_digest(f,'sha256').hexdigest()!=J['sha256']:raise ValueError('actual next support integrity')
   if J['rows']:self.m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
  try:
   self.M=np.frombuffer(self.m,dtype=[('key','<u8'),('count','<u8')])if self.m is not None else np.empty(0,dtype=[('key','<u8'),('count','<u8')])
   phys.admit(8*(len(P.atoms)+1)+8*J['rows'])
   keys=np.fromiter(((l<<16)|(c<<8)for l,c in P.atoms),dtype=np.uint64,count=len(P.atoms))
   starts=np.searchsorted(self.M['key'],keys);ends=np.searchsorted(self.M['key'],keys+256)
   if len(keys)and int((ends-starts).sum())!=len(self.M):raise ValueError('actual atom coverage of support')
   self.starts=starts;self.ends=ends;self.W=W;self.receipt=dict(J,binding_seconds=perf_counter()-t);self.records=len(self.M)+2*len(P.atoms)
   W.charge(len(P.atoms),P.records+self.records,'actual shared next-byte sparse support bind')
  except BaseException:self.close();raise
 def next_hist(self,i):
  a,b=int(self.starts[i]),int(self.ends[i]);self.W.charge(b-a,self.records,'actual next support sparse atom row')
  return tuple((int(r['key'])&255,int(r['count']))for r in self.M[a:b])
 def close(self):
  self.M=None
  if self.m is not None:self.m.close();self.m=None
 def __enter__(self):return self
 def __exit__(self,*_):self.close()

def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','tape','postings','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,_=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds)
 with FrozenPublicTape(a.tape,old,raw,O,W)as T:
  with FrozenPostings(a.postings,T,W,5*T.N+8*len(O))as P:R=build(T,P,Physical(a.as_limit,'as'),W,a.out)
 print(json.dumps(R,sort_keys=True),flush=True)
if __name__=='__main__':main()
