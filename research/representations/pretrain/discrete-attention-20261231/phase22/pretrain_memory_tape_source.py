"""TO1 true acquired-object source with no per-key object dictionary. Reuses an immutable, addressable,
already-observed RAW byte tape (e.g. Base.sam.raw); no second copy. Returned donor = two indices.
Observation contract: append observed c to shared tape first without modifying earlier bytes, then observe(c).
No future bytes, file types or labels supplied. No room to replay => do not silently change law."""
from tz_offers import Sources,unpack

class TapeSources:
 def __init__(self,program,shared_raw):
  info=Sources(program)
  self.raw=shared_raw;self.S,self.d,self.ls,self.mode,self.acquire,self.ns=unpack(program)
  self.active=bool(program);self.trie=info.trie;self.term=info.term;self.unknown=object()
  self.end=0;self.start=None;self.kind=None;self.reg=None;self.lex={};self.owner={};self.hist=[];self.mark=0
  self.role=self.h=self.l=self.o=None;self.lk=self.ok=0;self.scans=self.backbytes=self.eqbytes=self.maxback=0
 def eq(self,a,b):
  if a==b:return True
  if a is None or b is None or a[1]-a[0]!=b[1]-b[0]:return False
  for x in range(a[1]-a[0]):
   self.eqbytes+=1
   if self.raw[a[0]+x]!=self.raw[b[0]+x]:return False
  return True
 def prev(self,hi):
  if not hi:return None
  b=hi-1;k=int(self.raw[b] in self.S)
  while b and (self.raw[b-1] in self.S)==k:b-=1
  t=0
  for p in range(b,hi):
   t=self.trie[t].get(self.raw[p],-1)
   if t<0:break
  self.backbytes+=hi-b
  return (b,hi,k,self.term.get(t,self.unknown))
 def lookup(self,h,role,closed_hi):
  # Each run's exact role depends on its kind and at most d earlier run markers.
  # Scan closed runs in reverse. Within one handle scope only the newest candidate write is needed.
  self.scans+=1;before=self.backbytes;win=[];hi=closed_hi
  while len(win)<self.d+1 and hi:
   q=self.prev(hi);win.append(q);hi=q[0]
  cand=None
  while win:
   q=win[0];sp=(q[0],q[1]);r=(q[2],win[self.d][3] if len(win)>self.d else None)
   if r==self.acquire:
    if cand is not None and self.eq(sp,h):
     self.maxback=max(self.maxback,self.backbytes-before);return cand
    cand=None
   # This same closing run wrote under its PREVIOUS active handle before changing register.
   if cand is None and r==role:cand=sp
   win.pop(0)
   if hi:
    q=self.prev(hi);win.append(q);hi=q[0]
  self.maxback=max(self.maxback,self.backbytes-before);return None
 def _close(self):
  if self.start is None:return
  v=self.role;sp=(self.start,self.end)
  if v in self.ls or (self.mode==2 and v in self.ns):self.lex[v]=sp
  if v in self.ns:self.owner[v]=self.h
  if self.mode and v==self.acquire:self.reg=sp
  self.hist.append(self.term.get(self.mark,self.unknown))
  if len(self.hist)>self.d:self.hist.pop(0)
 def _start(self,c):
  self.start=self.end;self.kind=int(c in self.S);self.mark=0
  v=(self.kind,self.hist[-self.d] if len(self.hist)>=self.d else None);self.role=v;self.h=self.reg
  self.lk=self.ls.get(v,0);self.ok=self.ns.get(v,0);self.l=self.lex.get(v) if self.lk else None;self.o=None
  if self.ok and self.h is not None and not self.eq(self.owner.get(v),self.h):
   a=self.lookup(self.h,v,self.start)
   if a is not None:self.o=a if self.mode==1 else self.lex.get(v)
 def _byte(self,sp,n):return self.raw[sp[0]+n] if sp is not None and sp[0]+n<sp[1] else None
 def offers(self):
  n=self.end-self.start if self.start is not None else 0
  x=self._byte(self.l,n);y=self._byte(self.o,n)
  return ((x,self.lk/256) if x is not None else (None,0.),(y,self.ok/256) if y is not None else (None,0.))
 def observe(self,c):
  if len(self.raw)!=self.end+1 or self.raw[self.end]!=c:raise ValueError('must supply exactly observed shared prefix')
  if self.active:
   if self.kind is None or self.kind!=int(c in self.S):self._close();self._start(c)
   n=self.end-self.start
   if self._byte(self.l,n)!=c:self.l=None
   if self._byte(self.o,n)!=c:self.o=None
   if self.mark>=0:self.mark=self.trie[self.mark].get(c,-1)
  self.end+=1
