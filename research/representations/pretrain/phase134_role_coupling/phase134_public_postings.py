"""Exact actual packed atom postings from one immutable public leaf tape.
A stable integer grouping preserves chronological positions without
materializing per-atom FNG probabilities or a second old-law pass.
Generic sparse streaming fallback when native array capacity is refused.
"""
from array import array
from time import perf_counter
from itertools import chain
import sys
from pst_compact_acquire_v2 import Postings,code_for
from predictive_state_operations import Refused

class PublicPostings(Postings):
 def __init__(self,T,W,physical,external):
  self.T=T;self.W=W;self.ext=external;c=code_for(max(0,T.N-1));width=array(c).itemsize
  self.post=[];self.atoms=();self.ids={};route='stable packed integer grouping';t=perf_counter()
  try:
   self.atoms,self.post=self._native(T,W,physical,c,width)
  except (MemoryError,ImportError,Refused):
   route='exact streaming packed sparse grouping';D={}
   for d,doc in enumerate(T.docs):
    for i,k in enumerate(doc):
     W.charge(1,external+T.N+3*len(D),'actual streaming atom index')
     if k not in D:D[k]=array(c)
     D[k].append(T.O[d]+i)
   self.atoms=tuple(sorted(D));self.post=[D[k]for k in self.atoms]
  self.ids={k:i for i,k in enumerate(self.atoms)};self.O=T.O
  self.records=T.N+3*len(self.atoms)+len(self.O);self.bytes=sum(sys.getsizeof(x)for x in self.post)
  self.count_code=code_for(T.N);self.index_code=code_for(max(0,len(self.atoms)-1))
  W.charge(0,external+self.records,'actual complete atom index')
  if sum(map(len,self.post))!=T.N:raise AssertionError('actual complete posting extent')
  self.receipt=dict(route=route,source_events=T.N,atoms=len(self.atoms),records=self.records,packed_posting_bytes=self.bytes,seconds=perf_counter()-t)
 def _native(self,T,W,physical,c,width):
  import numpy as np
  if sys.byteorder!='little' or width not in (1,2,4,8):raise Refused('native index ABI')
  # Known temporaries: packed uint64 keys, native signed index, sorted
  # key vector, boundary condition and positions, plus packed output.
  # Additional sorter workspace and Python container overhead remain
  # governed by actual hard resource cap.
  N=T.N;physical.admit((8+8+8+1+8+width)*N)
  W.charge(N,self.ext+N,'actual packed atom keys')
  X=np.frombuffer(T.leaf,dtype='<u4');Y=np.frombuffer(T.raw,dtype=np.uint8)
  Z=X.astype(np.uint64);Z<<=8;Z|=Y
  if not N:return (),[]
  order=np.argsort(Z,kind='stable');K=Z[order];del Z,X,Y
  ends=np.flatnonzero(K[1:]!=K[:-1])+1
  A=[];P=[];typ=np.dtype('<u'+str(width));a=0;m=len(ends)+1
  W.charge(N,self.ext+N+3*m,'actual stable packed atom grouping')
  for b in chain(ends,(N,)):
   W.charge(1,self.ext+N+3*m,'actual packed atom group')
   q=int(K[a]);A.append((q>>8,q&255));p=array(c);p.frombytes(order[a:b].astype(typ,copy=False).tobytes());P.append(p);a=b
  return tuple(A),P

def persist(P,root,tape_receipt):
 """One reusable private atom→positions CSR (not a model checkpoint)."""
 import os,hashlib,json,struct
 from pathlib import Path
 from phase131_dgr_frozen_ledger import atomic_bytes
 q=Path(root);dest=Path(str(q)+'.positions.private.bin');temp=Path(str(dest)+'.part');meta=q.with_suffix('.json')
 if dest.exists() or temp.exists() or meta.exists():raise FileExistsError('shared actual posting already exists')
 width=array(code_for(max(0,P.T.N-1))).itemsize
 # Metadata is deliberately private: atom labels and counts derive from TRAIN.
 t=perf_counter();disk=os.statvfs(q.parent)
 if disk.f_bavail*disk.f_frsize<width*P.T.N:raise Refused('actual private posting disk extent')
 H=hashlib.sha256();n=0;O=[0]
 try:
  fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
  with os.fdopen(fd,'wb')as f:
   for v in P.post:
    z=memoryview(v).cast('B')
    if f.write(z)!=len(z):raise OSError('short actual posting write')
    H.update(z);n+=len(z);O.append(n//width)
   f.flush();os.fsync(f.fileno())
  if n!=width*P.T.N:raise AssertionError('complete actual posting write')
  os.replace(temp,dest)
 except BaseException:
  temp.unlink(missing_ok=True);raise
 J=dict(complete=True,source=tape_receipt['source'],base_sha256=tape_receipt['base_sha256'],leaf_sha256=tape_receipt['leaf_packet']['sha256'],width=width,positions=dict(bytes=n,sha256=H.hexdigest()),atoms=P.atoms,offsets=O,aggregate=P.receipt,write_seconds=perf_counter()-t)
 atomic_bytes(meta,(json.dumps(J,separators=(',',':'))+'\n').encode())
 return dict(P.receipt,private_position_bytes=n,write_seconds=J['write_seconds'])

class FrozenPostings(Postings):
 def __init__(self,root,T,W,external):
  import hashlib,os,mmap,json
  from pathlib import Path
  if sys.byteorder!='little':raise Refused('actual little-endian posting ABI')
  q=Path(root);J=json.loads(q.with_suffix('.json').read_text());r=T.receipt;T0=perf_counter();self.m=None;self.V=None;self.post=()
  c=code_for(max(0,T.N-1));width=array(c).itemsize
  if not J['complete'] or J['source']!=r['source']or J['base_sha256']!=r['base_sha256']or J['leaf_sha256']!=r['leaf_packet']['sha256']or J['width']!=width:raise ValueError('posting same actual source/leaf binding')
  O=tuple(J['offsets']);A=tuple(map(tuple,J['atoms']))
  if len(O)!=len(A)+1 or O[0]or O[-1]!=T.N or any(a>=b for a,b in zip(O,O[1:]))or any(a>=b for a,b in zip(A,A[1:])):raise ValueError('actual posting CSR geometry')
  p=Path(str(q)+'.positions.private.bin');w=J['positions']
  with p.open('rb')as f:
   if os.fstat(f.fileno()).st_size!=w['bytes']or w['bytes']!=width*T.N or hashlib.file_digest(f,'sha256').hexdigest()!=w['sha256']:raise ValueError('actual immutable posting integrity')
   if T.N:self.m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
  try:
   self.V=memoryview(self.m).cast(c).toreadonly()if T.N else memoryview(array(c)).toreadonly()
   self.post=tuple(self.V[a:b]for a,b in zip(O,O[1:]));self.T=T;self.W=W;self.ext=external;self.atoms=A;self.ids={k:i for i,k in enumerate(A)};self.O=T.O
   self.records=T.N+3*len(A)+len(self.O);self.bytes=width*T.N
   self.count_code=code_for(T.N);self.index_code=code_for(max(0,len(A)-1));W.charge(0,external+self.records,'actual shared posting binding')
   self.receipt=dict(J['aggregate'],binding_seconds=perf_counter()-T0)
  except BaseException:self.close();raise
 def close(self):
  for v in self.post:v.release()
  self.post=()
  if self.V is not None:self.V.release();self.V=None
  if self.m is not None:self.m.close();self.m=None
 def __enter__(self):return self
 def __exit__(self,*_):self.close()

def main():
 import argparse,resource,math,json
 from pathlib import Path
 from phase134_public_tape import FrozenPublicTape
 from phase131_dgr_frozen_ledger import meta_source
 from pst_structured_memory_fit import Physical
 from predictive_state_operations import Work
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','tape','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 t=perf_counter();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,_=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds)
 with FrozenPublicTape(a.tape,old,raw,O,W)as T:
  P=PublicPostings(T,W,Physical(a.as_limit,'as'),5*T.N+8*len(O));R=persist(P,a.out,T.receipt)
 print(json.dumps(dict(R,full_seconds=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True),flush=True)

if __name__=='__main__':main()
