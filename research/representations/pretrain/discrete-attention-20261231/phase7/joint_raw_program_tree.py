"""Raw program tree: wire-priced learned native emit/REF actions versus a fixed proper base.
Fit scope: complete raw segment boundaries in the training corpus. Prefixes may end freely in
deployment. Full-word fallback is the frozen literal suffix+byte model. The scope, lag cost and
work budget are public; a budget stop yields a feasible program, not a global optimum.
"""
import math,collections,itertools,sys,numpy as np
from raw_parametric_retrieval import events
from raw_parametric_retrieval_deploy import Decoder,readwire
from record_fold import trace_bg
def var(k):
 z=bytearray()
 while k>=128:z.append(128|k&127);k>>=7
 z.append(k);return bytes(z)
def leafcode(a,j):
 typ,q,x=a
 return bytes([typ,j,x])+(var(q) if typ==2 else var(len(q))+q)
def feature(h,lag,mode):
 if lag>=len(h):return b'\0'
 v,m=h[-lag-1]
 if mode==3:return bytes([1,m])+var(len(v))+v
 if mode==5:return bytes([1,m])
 # A causal geometric source position independent of raw spelling. Empty distinct from fresh.
 if not v:return bytes([1,m,0])
 suffix=(h[-lag:] if lag else ())
 for j,(x,_) in enumerate(suffix):
  if x==v:return bytes([1,m,2])+var(j+1)
 return bytes([1,m,1])
class Obs:
 __slots__=('h','t','action','rank','nr','lp','mf')
 def __init__(self,h,t,action,rank,nr,lp):
  self.h=h;self.t=t;self.action=action;self.rank=rank;self.nr=nr;self.lp=lp;self.mf={}
 def feat(self,lag,mode):
  k=lag,mode
  if k in self.mf:return self.mf[k]
  # h is shared immutable full training record; all reads restricted to positions <t
  if lag>=self.t:v=b'\0'
  else:
   w,m=self.h[self.t-lag-1]
   if mode==3:v=bytes([1,m])+var(len(w))+w
   elif mode==5:v=bytes([1,m])
   elif not w:v=bytes([1,m,0])
   else:
    j=next((j for j in range(lag) if self.h[self.t-lag+j][0]==w),None)
    v=bytes([1,m,1]) if j is None else bytes([1,m,2])+var(j+1)
  self.mf[k]=v;return v
def observations(ds,bg,frozen):
 D,*_=readwire(frozen);E=[]
 for d in ds:
  h=events(d,D);base=Decoder(frozen);lp=trace_bg(bg,d);l=[];off=0;rec=[]
  for t,(w,m) in enumerate(h):
   if m is None:raise ValueError('training scope requires complete final segment; do not silently discard or invent a marker')
   end=off+len(w)+1;z=math.fsum(base.observe(x,p) for x,p in zip(d[off:end],lp[off:end]));off=end
   rank=rec.index(w) if w in rec else None;E.append(Obs(h,t,(1,w,m),rank,len(rec),z))
   if rank is not None:rec.pop(rank)
   rec.insert(0,w)
 return E
class Trainer:
 def __init__(self,E,modes=(3,4,5),refs=True,row_budget=None):
  self.e=E;self.modes=modes;self.refs=refs;self.T=np.arange(1,256);self.lp=np.asarray([r.lp for r in E]);self.f=np.log1p(-self.T/256)
  self.c=np.logaddexp(0,np.log(self.T/(256-self.T))[None,:]-self.lp[:,None]);self.memo={};self.leaves={};self.used=0
  self.cap=row_budget if row_budget is not None else sum(x.t+1 for x in E);self.blocked=0;self.nz=0
 def leaf(self,ids):
  if ids in self.leaves:return self.leaves[ids]
  h=collections.defaultdict(list);nrs=sorted(self.e[i].nr for i in ids)
  for i in ids:
   r=self.e[i];h[r.action].append(i)
   if self.refs and r.rank is not None:h[(2,r.rank,r.action[2])].append(i)
  import bisect
  best=(0.,0.,b'')
  for a,g in h.items():
   app=len(ids) if a[0]==1 else len(ids)-bisect.bisect_right(nrs,a[1])
   # Any non-hit continuation for a feasible action pays finite negative or zero; none is gained.
   nbit=8*len(leafcode(a,1));ub=-self.lp[g].sum()
   if ub+1e-7<=nbit*math.log(2)+best[0]:continue
   z=self.c[g].sum(axis=0)+app*self.f;i=int(np.argmax(z));gain=float(z[i]);net=gain-nbit*math.log(2)
   if net>best[0]:best=net,gain,leafcode(a,i+1)
  self.leaves[ids]=best;return best
 def opt(self,ids,lag):
  k=ids,lag
  if k in self.memo:return self.memo[k]
  best=self.leaf(ids)
  if len(ids)<=1 or lag>=max(self.e[i].t for i in ids):return best
  if self.used+len(ids)*len(self.modes)>self.cap:self.blocked+=1;return best
  self.used+=len(ids)*len(self.modes)
  pending=[];same={}
  for mode in self.modes:
   gs={}
   for i in ids:gs.setdefault(self.e[i].feat(lag,mode),[]).append(i)
   groups=[(v,tuple(g)) for v,g in gs.items()]
   # Next lag is implicit; if only one ACTUAL key this split still costs a tested key (no free jump).
   rough=math.fsum(max(0.,self.leaf(g)[0]-len(v)*8*math.log(2)) for v,g in groups)
   pending.append((-rough,mode,groups))
  for _,mode,groups in sorted(pending,key=lambda v:v[:2]):
   sel=[];score=0.
   for tag,g in sorted(groups,key=lambda v:(-len(v[1]),v[0])):
    net,gain,op=self.opt(g,lag+1)
    if op and net>len(tag)*8*math.log(2):sel.append((tag,op));score+=gain
   if sel:
    buf=bytes([mode])+var(len(sel))+b''.join(k+x for k,x in sorted(sel));net=score-len(buf)*8*math.log(2)
    if net>best[0]:best=(net,score,buf)
  self.memo[k]=best;return best
def fit(ds,bg,base,modes=(3,4,5),refs=True,row_budget=None):
 E=observations(ds,bg,base);tr=Trainer(E,modes,refs,row_budget)
 z=tr.opt(tuple(range(len(E))),0);return z,dict(rows=len(E),visits=tr.used,budget=tr.cap,blocked=tr.blocked,nodes=len(tr.memo),leafcohorts=len(tr.leaves))
