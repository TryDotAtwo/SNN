"""TZ object program interpreter. Accepts only raw bytes, one at a time. Learned file roles,
classes, names, or future bytes are never supplied. WB and longest raw suffix shared.
"""
import math
def get(w,i):
 n=0;s=0
 while True:
  if i>=len(w) or s>8*len(w):raise ValueError('integer')
  b=w[i];i+=1;n|=(b&127)<<s
  if b<128:return n,i
  s+=7
def getrole(w,i):
 if i>=len(w) or w[i]>1:raise ValueError('type')
 q=w[i];n,i=get(w,i+1);m=w[i:i+n-1] if n else None
 if n and len(m)!=n-1:raise ValueError('role string')
 return (q,m),i+max(0,n-1)
def unpack(w):
 if not w:return set(),1,{},0,None,{}
 if w[:3]!=b'TO1':raise ValueError('TO1')
 n,i=get(w,3);f=w[i:i+n];i+=n
 if f[:1]==b'B' and len(f)==33:S={x for x in range(256) if f[1+x//8]>>(x%8)&1}
 elif f[:1]==b'F':
  s,j=get(f,1);S=set(f[j:])
  if len(S)!=s or len(f[j:])!=s:raise ValueError('front')
 else:raise ValueError('front')
 offset=w[i];i+=1
 if offset not in (1,2):raise ValueError('role offset')
 def read(i):
  n,i=get(w,i);d={}
  for _ in range(n):
   v,i=getrole(w,i);t=w[i];i+=1
   if not t or v in d:raise ValueError('site')
   d[v]=t
  return d,i
 ls,i=read(i);mode=w[i];i+=1;a=None;ns={}
 if mode in (1,2):a,i=getrole(w,i);ns,i=read(i)
 elif mode!=0:raise ValueError('mode')
 if i!=len(w):raise ValueError('tail')
 return S,offset,ls,mode,a,ns
class Sources:
 """Autonomous byte-only name+attribute-acquisition machine; no base model calls, waiting for lookahead or gold field information. A finished unused spelling is never buffered."""
 def __init__(self,w):
  self.S,self.offset,self.ls,self.mode,self.a,self.ns=unpack(w);self.active=bool(w);self.unknown=object();markers={v[1] for v in set(self.ls)|set(self.ns)|({self.a} if self.a is not None else set()) if v[1] is not None}
  self.trie=[{}];self.term={}
  for m in sorted(markers):
   t=0
   for x in m:
    j=self.trie[t].get(x)
    if j is None:j=len(self.trie);self.trie[t][x]=j;self.trie.append({})
    t=j
   self.term[t]=m
  self.reset()
 def reset(self):
  self.kind=None;self.reg=None;self.cap=None;self.n=0;self.hist=[];self.lex={};self.own={};self.obj={};self.role=None;self.h=None;self.l=None;self.o=None;self.lk=self.ok=0;self.t=0
  self.captured_bytes=self.seen_bytes=self.completed=self.captures=self.max_cap=0
 def _mark(self,c):
  if self.t>=0:self.t=self.trie[self.t].get(c,-1)
 def _close(self):
  if self.kind is None:return
  self.completed+=1;v=self.role;s=bytes(self.cap) if self.cap is not None else None
  if v in self.ls or (self.mode==2 and v in self.ns):self.lex[v]=s
  if v in self.ns:
   self.own[v]=self.h
   if self.h is not None:self.obj[self.h,v]=s if self.mode==1 else True
  if self.mode and v==self.a:self.reg=s
  self.hist.append(self.term.get(self.t,self.unknown))
  if len(self.hist)>self.offset:del self.hist[0]
 def _start(self,c):
  self.kind=int(c in self.S);self.n=1;self.t=0;self._mark(c)
  v=(self.kind,self.hist[-self.offset] if len(self.hist)>=self.offset else None);self.role=v;self.h=self.reg
  need=v in self.ls or (self.mode==2 and v in self.ns) or (v in self.ns and self.mode==1 and self.h is not None) or (self.mode and v==self.a)
  self.cap=bytearray([c]) if need else None
  if need:self.captures+=1;self.captured_bytes+=1;self.max_cap=max(1,self.max_cap)
  self.lk=self.ls.get(v,0);self.ok=self.ns.get(v,0);self.l=self.lex.get(v) if self.lk else None;self.o=None
  if self.ok and self.h is not None and (self.h,v) in self.obj and self.own.get(v)!=self.h:self.o=self.obj[self.h,v] if self.mode==1 else self.lex.get(v)
  self.l=self.l if self.l and self.l[0]==c else None;self.o=self.o if self.o and self.o[0]==c else None
 def offers(self):
  n=self.n;return ((self.l[n],self.lk/256.) if self.l is not None and n<len(self.l) and self.lk else (None,0.), (self.o[n],self.ok/256.) if self.o is not None and n<len(self.o) and self.ok else (None,0.))
 def scalar(self,p,y):
  for x,f in self.offers():
   if f:p=(1-f)*p+f*(x==y)
  return p
 def observe(self,c):
  self.seen_bytes+=1
  if not self.active:return
  if self.kind is None or (c in self.S)!=self.kind:self._close();self._start(c);return
  n=self.n
  if self.l is not None and (n>=len(self.l) or self.l[n]!=c):self.l=None
  if self.o is not None and (n>=len(self.o) or self.o[n]!=c):self.o=None
  if self.cap is not None:self.cap.append(c);self.captured_bytes+=1;self.max_cap=max(self.max_cap,len(self.cap))
  self.n+=1;self._mark(c)
