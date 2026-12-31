"""TZ object program interpreter. Accepts only raw bytes, one at a time. Learned file roles,
classes, names, or future bytes are never supplied. WB and longest raw suffix shared.
"""
from tz_base import Base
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
def withmode(w,m):
 if not w:return w
 S,off,ls,mode,a,ns=unpack(w)
 if not mode:return w
 from tz_objects import modelwire
 z=modelwire(S,off,ls)
 from tz_front import frontwire,vint
 from tz_objects import rw
 p=3+len(vint(len(frontwire(S))))+len(frontwire(S))+1+len(vint(len(ls)))+sum(len(rw(v))+1 for v in ls)
 assert w[p] in (1,2);return w[:p]+bytes([m])+w[p+1:]
class Model:
 def __init__(self,w):
  self.S,self.offset,self.ls,self.mode,self.a,self.ns=unpack(w);self.reset()
 def reset(self):
  self.base=Base();self.run=bytearray();self.kind=None;self.history=[];self.role=None;self.reg=None;self.owner=None;self.payloads={};self.latest={};self.owners={};self.lex=None;self.obj=None;self.lk=self.ok=0;self.acq=self.writes=self.revisits=self.obj_emits=self.lex_emits=0
 def _close(self):
  if self.kind is None:return
  v=self.role;s=bytes(self.run)
  if v in self.ls or (self.mode==2 and v in self.ns):self.latest[v]=s
  if v in self.ns:
   self.owners[v]=self.owner
   if self.owner is not None:self.payloads[self.owner,v]=s;self.writes+=1
  if self.mode and v==self.a:
   if self.reg!=s:self.acq+=1
   self.reg=s
  self.history.append(s)
  if len(self.history)>self.offset:del self.history[0]
 def _open(self,x):
  self.kind=int(x in self.S);self.run=bytearray([x]);self.role=(self.kind,self.history[-self.offset] if len(self.history)>=self.offset else None);self.owner=self.reg
  v=self.role;self.lk=self.ls.get(v,0);self.ok=self.ns.get(v,0);self.lex=self.latest.get(v) if self.lk else None;self.obj=None
  if self.ok and self.owner is not None and (self.owner,v) in self.payloads and self.owners.get(v)!=self.owner:
   self.obj=self.payloads[self.owner,v] if self.mode==1 else self.latest.get(v);self.revisits+=1
  self.lex=self.lex if self.lex and self.lex[0]==x else None;self.obj=self.obj if self.obj and self.obj[0]==x else None
 def _offer(self,s,k):
  n=len(self.run);return (s[n],k/256.) if s is not None and n<len(s) and k else (None,0.)
 def acting(self):
  return self._offer(self.lex,self.lk),self._offer(self.obj,self.ok)
 def vec(self):
  V=self.base.vec()
  for (x,f) in self.acting():
   if x is not None:V=[p*(1-f) for p in V];V[x]+=f
  return V
 def step(self,c):
  (x,f),(y,g)=self.acting();p=self.base.step(c)[0];q=(1-f)*p+f*(x==c);r=(1-g)*q+g*(y==c)
  self.lex_emits+=x is not None;self.obj_emits+=y is not None
  if self.kind is None or (c in self.S)!=self.kind:self._close();self._open(c)
  else:
   if x!=c:self.lex=None
   if y!=c:self.obj=None
   self.run.append(c)
  return r,q,p
 def logp(self,d):self.reset();return math.fsum(math.log(self.step(x)[0]) for x in d)
