"""Read-only actual verified ROP parent schedule, tied to same raw/CP.
No memory-provider relabel, no new chronology or probability query."""
import json,hashlib,mmap,os,sys
from pathlib import Path
from phase131_dgr_frozen_ledger import source_identity
from phase134_role_bound import sha
class Provider:
 def __init__(self,root,cp,raw,O,score):
  self.cp=cp;self.raw=raw;self.O=tuple(O);self.N=len(raw);self.m=None;self.remote=None;self.complete=False
  J=json.loads(Path(root).with_suffix('.json').read_text());K=json.loads(Path(score).with_suffix('.json').read_text());R=J['result'];T=R['native'];q=J['parents'];w=T['output_width'];self.receipt=R;self.source=J['source']
  if not R['complete']or not K['result']['complete']or J['source']!=source_identity(raw,self.O)or J['source']!=K['source']or J['cp_sha256']!=sha(cp)or K['cp_sha256']!=sha(cp)or J['cp_bytes']!=len(cp)or R['cp_sha256']!=sha(cp)or J['prior_rate_ids_sha256']!=K['rate_ids']['sha256']or T['rate_checked']!=self.N or T['output_written']!=self.N or T['docs']!=len(self.O)-1 or T['nonneutral']!=K['result']['native']['active']or w not in(1,2,4,8)or q['bytes']!=w*self.N or sys.byteorder!='little':raise ValueError('actual verified same complete causal provider packet')
  self.inactive=R['inactive'];self.missing=R['missing']
  if self.inactive!=(1<<(8*w))-1 or self.missing!=self.inactive-1:raise ValueError('actual reserved parent IDs')
  try:
   with open(str(root)+'.parents.private.bin','rb')as f:
    if os.fstat(f.fileno()).st_size!=q['bytes']or hashlib.file_digest(f,'sha256').hexdigest()!=q['sha256']:raise ValueError('actual immutable parent packet hash')
    self.m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
   self.remote=memoryview(self.m).cast({1:'B',2:'H',4:'I',8:'Q'}[w]).toreadonly()
   self.complete=True
  except BaseException:self.close();raise
 def require_complete(self):
  if not self.complete:raise ValueError('actual complete immutable parent packet')
  return self
 def bind(self,cp,raw,O):
  self.require_complete()
  if cp!=self.cp or raw is not self.raw or tuple(O)!=self.O:raise ValueError('actual same bound parent packet')
  return self
 def close(self):
  if self.remote is not None:self.remote.release();self.remote=None
  if self.m is not None:self.m.close();self.m=None
  self.complete=False
 def __enter__(self):return self
 def __exit__(self,*_):self.close()
