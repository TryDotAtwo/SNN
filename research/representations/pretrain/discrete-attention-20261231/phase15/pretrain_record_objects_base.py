"""Causal open-vocabulary complete/prefix field language law for raw line-oriented documents. Learned separator (not semantic CSV columns), retaining original bytes. PPM-style dynamic categorical counts provide a strong common baseline before any extra address. Local document counts reset, trained structural type labels only."""
import math
from collections import Counter,defaultdict
from pretrain_value_rows import WB
def add(a,b):
 if a==-math.inf:return b
 if b==-math.inf:return a
 m=max(a,b);return m+math.log1p(math.exp(-abs(a-b)))
def layer(lp,n,u,c):
 if not n:return lp
 return add(math.log(c) if c else -math.inf,math.log(u)+lp)-math.log(n+u)
class Hist:
 def __init__(self):self.r=Counter();self.total=0;self.mode=None
 def increment(self,w):
  self.r[w]+=1;self.total+=1
  if self.mode is None or self.r[w]>self.r[self.mode] or (self.r[w]==self.r[self.mode] and w<self.mode):self.mode=w
 def logmass(self,w,closed,lp):
  c=self.r[w] if closed else sum(n for k,n in self.r.items() if k.startswith(w))
  return layer(lp,self.total,len(self.r),c)
class BG:
 def __init__(self,wb,sep,types):self.wb=wb;self.sep=sep;self.tags=types;self.S={sep,10};self.soft={}
 def sel(self,c):
  v=self.soft.get(c)
  if v is not None:return v
  n,u,nd,r=self.wb.data[c];v=sum(r.get(j,0) for j in self.S);self.soft[c]=v;return v
 def pr(self,d,t):
  y=d[t];n,u,nd,r=self.wb.data[b''];p=(r.get(y,0)+.5)/(n+128);a=(self.sel(b'')+1)/(n+128)
  for j in range(1,1+min(self.wb.order,t)):
   c=d[t-j:t];v=self.wb.data.get(c)
   if v:
    n,u,nd,r=v;p=(r.get(y,0)+u*p)/(n+u);a=(self.sel(c)+u*a)/(n+u)
  return p,a
 @classmethod
 def fit(cls,docs,sep):
  roles=sorted({line.split(bytes([sep]),1)[0] for d in docs for line in d.split(b'\n') if line})
  # 0 wildcard source, 1 unknown, 2 start-of-record, >=3 known kind IDs
  return cls(WB(docs,4),sep,{r:i+3 for i,r in enumerate(roles)})
 def typ(self,w):return self.tags.get(w,1)
 def events(self,d):
  pos=defaultdict(Hist);typed=defaultdict(Hist);prefix=[];start=0;lp=0.;raw=0.;gain=0.;odds=0.
  for t,x in enumerate(d):
   p,a=self.pr(d,t);raw+=math.log(p)
   if x not in self.S:lp+=math.log(p);continue
   v=d[start:t];j=len(prefix);k=self.typ(prefix[0]) if j else 2;ctx=(k,j)
   l=lp+math.log(a);h=pos[j].logmass(v,True,l);h=typed[ctx].logmass(v,True,h);a0=add(l,odds+h)-add(0.,odds);gain+=a0-l;odds+=h-l
   yield ctx,tuple(prefix),v,True,a0,x
   pos[j].increment(v);typed[ctx].increment(v)
   if x==10:prefix=[]
   else:prefix.append(v)
   lp=0.;start=t+1
  if start<len(d):
   v=d[start:];j=len(prefix);k=self.typ(prefix[0]) if j else 2;ctx=(k,j);h=pos[j].logmass(v,False,lp);h=typed[ctx].logmass(v,False,h);a0=add(lp,odds+h)-add(0.,odds);gain+=a0-lp;odds+=h-lp
   yield ctx,tuple(prefix),v,False,a0,None
  self.last_raw,self.last_hist,self.last_hist_only=raw,raw+gain,raw+odds
