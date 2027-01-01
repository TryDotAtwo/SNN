"""Immutable verified nested ROP source q/neutral mean grids.
Exact 35-bit outward ticks, no raw replay, private data only."""
from pathlib import Path
import json,hashlib,mmap,os,sys
from phase131_dgr_frozen_ledger import source_identity
from phase134_role_bound import sha
class Grid:
 def __init__(self,root,cp,raw,O,score,*,with_q=False):
  self.cp=cp;self.raw=raw;self.O=tuple(O);self.N=len(raw);self.maps=[];self.means=None;self.q=None;self.complete=False
  J=json.loads(Path(root).with_suffix('.json').read_text());K=json.loads(Path(score).with_suffix('.json').read_text());self.receipt=J;self.source=J['source'];self.bits=J['bits'];self.scale=1<<self.bits
  if sys.byteorder!='little'or not J['complete']or not K['result']['complete']or J['source']!=source_identity(raw,self.O)or J['source']!=K['source']or J['corrected_rop_sha256']!=sha(cp)or K['cp_sha256']!=sha(cp)or J['prior_rate_ids_sha256']!=K['rate_ids']['sha256']or J['statistics']['rows']!=self.N or J['statistics']['docs']!=len(self.O)-1 or J['statistics']['rop_active']!=K['result']['native']['active']:raise ValueError('actual same accepted complete source grid')
  try:
   for ext,key,name in [('.means.private.bin','mean_packet','means')]+([('.q.private.bin','q_packet','q')]if with_q else []):
    q=J[key];f=Path(str(root)+ext)
    with f.open('rb')as z:
     if q is None or q['bytes']!=16*self.N or os.fstat(z.fileno()).st_size!=q['bytes']or hashlib.file_digest(z,'sha256').hexdigest()!=q['sha256']:raise ValueError('actual immutable source grid hash')
     m=mmap.mmap(z.fileno(),0,access=mmap.ACCESS_READ);self.maps.append(m);setattr(self,name,memoryview(m).toreadonly())
   self.complete=True
  except BaseException:self.close();raise
 def require_complete(self):
  if not self.complete:raise ValueError('actual complete immutable nested grid')
  return self
 def bind(self,cp,raw,O):
  self.require_complete()
  if cp!=self.cp or raw is not self.raw or tuple(O)!=self.O:raise ValueError('actual same nested source grid')
  return self
 def close(self):
  for k in ('means','q'):
   a=getattr(self,k)
   if a is not None:a.release();setattr(self,k,None)
  for m in self.maps:m.close()
  self.maps=[];self.complete=False
 def __enter__(self):return self
 def __exit__(self,*_):self.close()
