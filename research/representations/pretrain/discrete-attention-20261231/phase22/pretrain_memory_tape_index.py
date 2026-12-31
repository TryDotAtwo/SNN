"""Bounded optional on-demand directory over the exact immutable raw replay backend.
A slot records (one-based site id, two handle offsets, two donor offsets). Empty donor = [0,0).
No content duplication; replacing any entry changes work only. Bound counts packed directory payload,
not CP/shared tape/shared frontend arithmetic or Python and selector metadata."""
import sys
from tape_sources import TapeSources
class IndexedTape(TapeSources):
 def __init__(self,program,shared_raw,extra_directory_bytes=0,max_bytes=None):
  super().__init__(program,shared_raw)
  H=sys.maxsize if max_bytes is None else max_bytes
  if not isinstance(H,int) or H<0 or not isinstance(extra_directory_bytes,int) or extra_directory_bytes<0:raise ValueError('bounds')
  self.H=H;self.w=max(1,(H.bit_length()+7)//8);self.rw=max(1,(len(self.ns).bit_length()+7)//8);self.rid={r:i+1 for i,r in enumerate(self.ns)}
  self.stride=self.rw+4*self.w;self.K=extra_directory_bytes//self.stride if self.ns else 0
  self.idx=bytearray(self.K*self.stride);self.active_slots=0;self.cursor=0;self.hits=self.misses=self.refresh=self.cmp=0
 def _read(self,i,n):return int.from_bytes(self.idx[i:i+n],'little')
 def _write(self,i,n,x):self.idx[i:i+n]=x.to_bytes(n,'little')
 def _slot(self,h,role):
  rid=self.rid[role];w=self.w
  for k in range(self.active_slots):
   self.cmp+=1;j=k*self.stride
   if self._read(j,self.rw)!=rid:continue
   j+=self.rw;sp=(self._read(j,w),self._read(j+w,w))
   if self.eq(sp,h):return j+2*w
  return None
 def _donor(self,i):
  w=self.w;a=self._read(i,w);b=self._read(i+w,w);return (a,b) if b else None
 def _setdonor(self,i,v):
  w=self.w;a,b=v if v is not None else (0,0);self._write(i,w,a);self._write(i+w,w,b)
 def lookup(self,h,role,closed_hi):
  slot=self._slot(h,role)
  if slot is not None:self.hits+=1;return self._donor(slot)
  self.misses+=1;ans=super().lookup(h,role,closed_hi)
  if self.K:
   j=self.cursor*self.stride;self.cursor=(self.cursor+1)%self.K;self.active_slots=min(self.active_slots+1,self.K)
   self._write(j,self.rw,self.rid[role]);j+=self.rw
   self._write(j,self.w,h[0]);self._write(j+self.w,self.w,h[1]);self._setdonor(j+2*self.w,ans)
  return ans
 def _close(self):
  if self.start is not None and self.h is not None and self.role in self.ns and self.K:
   j=self._slot(self.h,self.role)
   if j is not None:self._setdonor(j,(self.start,self.end));self.refresh+=1
  super()._close()
 def observe(self,c):
  if self.end>=self.H:raise ValueError('declared maximum raw offsets exceeded; change representation explicitly')
  super().observe(c)
