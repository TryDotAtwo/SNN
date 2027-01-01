"""One actual OLD DGR source observer, reusable private R32 + prefix packet.
The file contains model-derived target probabilities; never publish or evaluate heldout.
Two independent candidate learners consume the same immutable certified packet.
"""
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
import argparse,hashlib,json,os,resource,struct,mmap
from dgr_target_ledger import export,Unresolved
T0=perf_counter();R32=struct.Struct('<QqQq');U=struct.Struct('<Q')
def sha(x):return hashlib.sha256(x).hexdigest()
def sha_file(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def source_identity(raw,O):return dict(sha256=sha(raw),bytes=len(raw),docs=len(O)-1,offsets_sha256=sha(b''.join(U.pack(x)for x in O)))
def meta_source(path,meta):
 r=Path(path).read_bytes();m=json.loads(Path(meta).read_text());O=tuple(m['offsets']);s=source_identity(r,O)
 if (m['sha256'],m['bytes'],m['docs'])!=(s['sha256'],s['bytes'],s['docs'])or O[0]or O[-1]!=len(r)or any(a>b for a,b in zip(O,O[1:])):raise ValueError('actual pinned TRAIN source mismatch')
 if m['split']!='train':raise ValueError('only actual already admitted training source')
 return r,O,s

def atomic_bytes(path,data):
 p=Path(path);tmp=p.with_name(p.name+'.part')
 if p.exists()or tmp.exists():raise FileExistsError(p)
 H=sha(data)
 try:
  fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
  with os.fdopen(fd,'wb')as f:
   if f.write(data)!=len(data):raise OSError('actual short private packet write')
   f.flush();os.fsync(f.fileno())
  os.replace(tmp,p)
 except BaseException:
  tmp.unlink(missing_ok=True);raise
 return dict(bytes=len(data),sha256=H)

def main():
 p=argparse.ArgumentParser()
 for k in ('cp','cp-report','framing-report','raw','meta','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--as-limit',type=int,required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--bits',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,S=meta_source(a.raw,a.meta);cp=Path(a.cp).read_bytes();q=json.loads(Path(a.cp_report).read_text())
 if q['cp_sha256']!=sha(cp)or q['cp_bytes']!=len(cp)or q['source']!={k:S[k]for k in ('sha256','bytes','docs')}:raise ValueError('actual verified old CP/source mismatch')
 F0=json.loads(Path(a.framing_report).read_text())['source']
 if any(F0[k]!=S[k]for k in ('sha256','bytes','docs'))or F0['offsets_sha256_le64']!=S['offsets_sha256']:raise ValueError('actual verified source framing mismatch')
 root=Path(a.out);m=root.with_suffix('.json');t=Path(str(root)+'.targets.private.bin');z=Path(str(root)+'.prefix.private.bin')
 if any(p.exists()for p in (m,t,z)):raise FileExistsError('never overwrite actual reusable ledger')
 disk=os.statvfs(root.parent);needed=32*len(raw)+8*(len(raw)+1)
 if disk.f_bavail*disk.f_frsize<needed:raise Unresolved('actual packet disk refusal')
 L=export(a.lib,cp,raw,O,a.as_limit,a.seconds-(perf_counter()-T0),prefix_bits=a.bits,physical_limit=a.as_limit)
 L.require_complete(prefix=True);v=L.targets;w=L.upper_prefix.cast('B')
 if len(v)!=32*len(raw)or len(w)!=8*(len(raw)+1):raise AssertionError('actual full packet extent')
 t0=perf_counter();A=atomic_bytes(t,v);B=atomic_bytes(z,w)
 o=dict(scope='actual same TRAIN DGR target observer reusable private complete R32 + NLL-upper prefix',complete=True,source=S,cp_sha256=sha(cp),cp_bytes=len(cp),bits=a.bits,raw_upper=L.raw_upper,targets=A,prefix=B,native=L.receipt,write_seconds=perf_counter()-t0,total_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(m,(json.dumps(o,indent=2)+'\n').encode());print(json.dumps({k:o[k]for k in ('complete','source','cp_sha256','bits','raw_upper','targets','prefix','write_seconds','total_seconds','peak_rss_kib')}),flush=True)

class FrozenLedger:
 """Bind to actual reloaded identical source and verified native export;
 preserve original R32 endpoints exactly; no probabilities fabricated."""
 def __init__(self,root,cp,raw,O,*,limbs=None):
  self.cp=cp;self.raw=raw;self.offsets=tuple(O);self.O=self.offsets;self.N=len(raw);self.limbs=limbs
  root=Path(root);self.receipt=json.loads(root.with_suffix('.json').read_text());o=self.receipt
  if not o['complete']or o['cp_sha256']!=sha(cp)or o['cp_bytes']!=len(cp)or o['source']!=source_identity(raw,self.O):raise ValueError('actual private source/CP identity')
  self.bits=o['bits'];self.raw_upper=o['raw_upper'];self.complete=False;self._maps=[]
  try:
   for ext,k,n in (('.targets.private.bin','targets',32*self.N),('.prefix.private.bin','prefix',8*(self.N+1))):
    p=Path(str(root)+ext);a=o[k]
    with p.open('rb')as f:
     if a['bytes']!=n or os.fstat(f.fileno()).st_size!=n or hashlib.file_digest(f,'sha256').hexdigest()!=a['sha256']:raise ValueError('actual packet integrity')
     self._maps.append(mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ))
   if U.unpack_from(self._maps[1],8*self.N)[0]!=self.raw_upper:raise ValueError('actual NLL upper identity')
   self.complete=True
  except BaseException:self.close();raise
 @property
 def targets(self):
  if not self.complete:raise Unresolved('actual complete target packet')
  return memoryview(self._maps[0]).toreadonly()
 @property
 def upper_prefix(self):
  if not self.complete:raise Unresolved('actual complete NLL prefix')
  return memoryview(self._maps[1]).cast('Q').toreadonly()
 def bind(self,cp,raw,O):
  if cp!=self.cp or raw is not self.raw or tuple(O)!=self.offsets:raise ValueError('nonidentical loaded actual source/CP')
  return self
 def require_complete(self,prefix=True):
  if not self.complete:raise Unresolved('complete private bound ledger required')
  return self
 def pair(self,i):
  if not self.complete or type(i)is not int or not 0<=i<self.N:raise IndexError('actual packed target row')
  a,b,c,d=R32.unpack_from(self._maps[0],32*i);return (a,b),(c,d)
 def upper(self,d,a,b):
  if not self.complete or not 0<=d<len(self.O)-1 or not 0<=a<=b<=self.O[d+1]-self.O[d]:raise ValueError('actual source interval')
  x=self.O[d]+a;y=self.O[d]+b;return U.unpack_from(self._maps[1],8*y)[0]-U.unpack_from(self._maps[1],8*x)[0]
 def close(self):
  for m in self._maps:m.close()
  self._maps=[];self.complete=False
 def __enter__(self):return self
 def __exit__(self,*_):self.close()
 def rationals(self):return RationalView(self)
class RationalView:
 def __init__(self,L):self.L=L
 def __getattr__(self,k):return getattr(self.L,k)
 def pair(self,i):
  def to(z):
   m,e=z
   if self.L.limbs is not None and (m.bit_length()+max(e,0)>self.L.limbs or max(1,-e+1)>self.L.limbs):raise Unresolved('actual R32 rational limb cap')
   return F(m<<e)if e>=0 else F(m,1<<-e)
  l,h=map(to,self.L.pair(i));return l,h
if __name__=='__main__':main()
