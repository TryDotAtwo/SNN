"""Owner-bound immutable complete old DGR set mass R32 packet."""
from pathlib import Path
import json,hashlib,mmap,os
from phase131_dgr_frozen_ledger import source_identity
from phase134_role_bound import sha
class MassPacket:
 def __init__(self,root,partition,cp,raw,O):
  self.cp=cp;self.raw=raw;self.O=self.offsets=tuple(O);self.N=len(raw);self.m=None;self.complete=False
  p=Path(root);K=json.loads(Path(partition).with_suffix('.json').read_text());J=json.loads(p.with_suffix('.json').read_text());mask=Path(str(partition)+'.mask.private.bin').read_bytes();I=source_identity(raw,O)
  if not J['complete']or J['source']!=I or K['source']!=I or J['old_sha256']!=sha(cp)or K['old_sha256']!=sha(cp)or J['partition_sha256']!=sha(mask)or K['private_mask']['sha256']!=sha(mask)or len(mask)!=32 or J['query_events']!=self.N or J['query_docs']!=len(O)-1:raise ValueError('actual same complete source set packet')
  self.mask=int.from_bytes(mask,'little');self.mask_bytes=mask;self.bits=J['bits'];self.receipt=J
  if not 0<self.mask<(1<<256)-1:raise ValueError('actual nontrivial full alphabet group')
  a=J['mass'];f=Path(str(root)+'.mass.private.bin')
  with f.open('rb')as z:
   if a['bytes']!=32*self.N or os.fstat(z.fileno()).st_size!=a['bytes']or hashlib.file_digest(z,'sha256').hexdigest()!=a['sha256']:raise ValueError('actual immutable mass integrity')
   self.m=mmap.mmap(z.fileno(),0,access=mmap.ACCESS_READ)
  self.complete=True
 @property
 def masses(self):
  if not self.complete:raise ValueError('actual complete mass packet')
  return memoryview(self.m).toreadonly()
 def bind(self,cp,raw,O):
  if cp!=self.cp or raw is not self.raw or tuple(O)!=self.O:raise ValueError('actual same old/source binding')
  return self
 def require_complete(self):
  if not self.complete:raise ValueError('actual missing complete mass packet')
  return self
 def close(self):
  if self.m is not None:self.m.close();self.m=None
  self.complete=False
 def __enter__(self):return self
 def __exit__(self,*_):self.close()
