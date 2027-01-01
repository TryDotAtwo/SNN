"""One shared actual causal FNG public-event leaf tape (TRAIN only).
The existing frozen OLD DGR endpoint packet is separate; no DGR replay.
No publication of leaf arrays, raw corpus or model checkpoint.
"""
from pathlib import Path
import argparse,hashlib,json,mmap,os,resource,sys,struct
from time import perf_counter
from phase131_dgr_frozen_ledger import meta_source,source_identity,atomic_bytes,sha,FrozenLedger
from frozen_context_native import NativeFrozen,Unresolved
from phase102_causal_provider import provider_read
from phase109_direct_provider import direct_read
from predictive_state_operations import CompactDoc,ExactFrozen,Refused
T0=perf_counter()
def fngbase(old):
    w=direct_read(old)[0]if old.startswith(b'DGR1')else old
    return provider_read(w)[0]

def main():
 p=argparse.ArgumentParser()
 for k in ('base','raw','meta','ledger','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,S=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();base=fngbase(old);N=len(raw)
 # Same actual source/old receipt identity already verified; no need read or map all R32 payload for leaf creation.
 Z=json.loads(Path(a.ledger).with_suffix('.json').read_text())
 if not Z['complete']or Z['source']!=S or Z['cp_sha256']!=sha(old)or Z['cp_bytes']!=len(old):raise ValueError('same actual previously observed TRAIN source/old')
 if sys.byteorder!='little':raise ValueError('actual packed little-endian leaf ABI')
 q=Path(a.out);dest=str(q)+'.leaves.private.bin';meta=q.with_suffix('.json')
 if Path(dest).exists()or meta.exists():raise FileExistsError('actual shared public tape already exists')
 M=NativeFrozen(a.lib,base,a.as_limit,a.seconds-(perf_counter()-T0));z=None;v=None
 try:
  z=M.score(raw,a.seconds-(perf_counter()-T0),(2*N).bit_length(),offsets=O,memory=a.as_limit,leaves=True)
  if z.stats['events']!=N or z.stats['docs']!=len(O)-1 or z.leaves is None:raise Unresolved('actual complete causal leaf extent')
  v=memoryview(z.leaves).cast('B').toreadonly()
  if len(v)!=4*N:raise AssertionError('actual uint32 leaf extent')
  t=perf_counter();p0=atomic_bytes(dest,v);wt=perf_counter()-t;stats=z.stats;prep=M.preparation
 finally:
  if v is not None:v.release()
  if z is not None:z.close()
  M.close()
 R=dict(complete=True,source=S,old_sha256=sha(old),base_sha256=sha(base),base_bytes=len(base),leaf_packet=p0,leaf_bytes=4*N,
   native_events=stats['events'],native_docs=stats['docs'],native_seconds=stats['full_seconds'],native_prepare_seconds=prep['full_seconds'],write_seconds=wt,
   full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='actual causal FNG public leaf tape; no repeated DGR target observer; source only')
 atomic_bytes(meta,(json.dumps(R,indent=2)+'\n').encode());print(json.dumps({k:R[k]for k in R if k!='leaf_packet'}),flush=True)

class PrefixRow:
 def __init__(self,L,d):self.L=L;self.d=d;self.n=L.O[d+1]-L.O[d]+1
 def __len__(self):return self.n
 def __getitem__(self,i):
  if i<0:i+=self.n
  if not 0<=i<self.n:raise IndexError(i)
  return self.L.upper(self.d,0,i)
class NativePrefix:
 def __init__(self,L):self.packet=L;self.bits=L.bits;self.docs=tuple(PrefixRow(L,d)for d in range(len(L.O)-1))
class FrozenPublicTape:
 """Exact same old FNG view; `P` optionally materializes actual observed
 atom probabilities from the immutable decoded FNG, not current DGR.
 Use `ObservedSource.from_packet` for current target endpoints.
 """
 def __init__(self,root,old,raw,O,W):
  if sys.byteorder!='little':raise ValueError('actual packed little-endian leaf ABI')
  self.N=len(raw);self.base=fngbase(old);self.O=tuple(O);self.raw=raw;self.P={};self.B=ExactFrozen(self.base);self.m=None;self.leaf=None;q=Path(root)
  J=json.loads(q.with_suffix('.json').read_text());self.receipt=J
  if not J['complete']or J['source']!=source_identity(raw,O)or J['old_sha256']!=sha(old)or J['base_sha256']!=sha(self.base)or J['base_bytes']!=len(self.base):raise ValueError('actual public source/old/base identity')
  with open(str(q)+'.leaves.private.bin','rb')as f:
   if os.fstat(f.fileno()).st_size!=4*self.N or J['leaf_packet']['bytes']!=4*self.N or hashlib.file_digest(f,'sha256').hexdigest()!=J['leaf_packet']['sha256']:raise ValueError('actual public leaf packet integrity')
   self.m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
  try:
   self.leaf=memoryview(self.m).cast('I').toreadonly()
   if self.leaf.itemsize!=4:raise ValueError('actual uint32 leaf ABI')
   self.docs=tuple(CompactDoc(raw,self.leaf,a,b)for a,b in zip(O,O[1:]));W.charge(0,self.N+len(O),'actual shared public tape bound')
  except BaseException:self.close();raise
 def materialize_atoms(self,W):
  # Exact complete observed atom support; no layer/byte labels in receipt.
  # Packed native numpy unique on actual leaf/byte pair when admitted,
  # legacy exact set fallback if large tmp buffer refused.
  from dgr_target_ledger import _head
  started=perf_counter();cap=resource.getrlimit(resource.RLIMIT_AS)[0];K=None
  try:
   import numpy as np
   _head(cap,None,16*self.N)
   X=np.frombuffer(self.leaf,dtype='<u4');Y=np.frombuffer(self.raw,dtype=np.uint8)
   W.charge(self.N,self.N,'actual packed atom support');Z=(X.astype(np.uint64)<<8)|Y;K=np.unique(Z);K=tuple((int(z)>>8,int(z)&255)for z in K);del X,Y,Z
  except (Unresolved,MemoryError):
   D=set()
   for doc in self.docs:
    for k in doc:W.charge(1,self.N+len(D),'actual sparse atom support');D.add(k)
   K=tuple(sorted(D))
  for l,c in K:
   W.charge(1,self.N+len(self.P),'actual public atom probability')
   if not 0<=l<len(self.B.rows):raise ValueError('actual leaf range')
   self.P[l,c]=self.B.probability(l,c,deadline=W.end)
  return dict(atoms=len(self.P),seconds=perf_counter()-started,scope='actual FNG public probabilities for proposal only; DGR endpoints separately')
 def close(self):
  self.docs=();self.P={}
  if self.leaf is not None:self.leaf.release();self.leaf=None
  if self.m is not None:self.m.close();self.m=None
 def __enter__(self):return self
 def __exit__(self,*_):self.close()
if __name__=='__main__':main()
