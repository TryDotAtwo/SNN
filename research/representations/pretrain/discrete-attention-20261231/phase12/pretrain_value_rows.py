"""Public event adapter for a frozen raw numeric stream. Exogenous producer events must carry the exact raw prefix length (earliest when a value is completely recognized) and an integer spelling; no prediction may access a future closure. A derived numeric output not matching its observed raw spelling must not be reported as a past produced token under this experiment's protocol. This file does NOT discover arithmetic."""
import math
from collections import Counter,defaultdict
from pretrain_value_run_law import DIG,logratio
from pretrain_value_selector import parse,choice
class WB:
 """Frozen all-orders Witten--Bell with KT unigram; docs reset prefix. Declared shared comparison, no manual syntax."""
 def __init__(self,docs,order):
  self.order=order;counts=defaultdict(Counter)
  for d in docs:
   for i,x in enumerate(d):
    for n in range(1+min(order,i)):counts[d[i-n:i]][x]+=1
  self.data={c:(sum(r.values()),len(r),sum(r[j] for j in DIG),r) for c,r in counts.items()}
 def prob(self,doc,i):
  x=doc[i];n,_,nd,r=self.data.get(b'',(0,0,0,{}));p=(r.get(x,0)+.5)/(n+128);pd=(nd+5)/(n+128)
  for k in range(1,1+min(i,self.order)):
   t=self.data.get(doc[i-k:i])
   if t:
    n,u,nd,r=t;p=(r.get(x,0)+u*p)/(n+u);pd=(nd+u*pd)/(n+u)
  return p,pd
 def vector(self,history):
  n,_,nd,r=self.data.get(b'',(0,0,0,{}));v=[(r.get(x,0)+.5)/(n+128) for x in range(256)]
  for k in range(1,1+min(len(history),self.order)):
   t=self.data.get(bytes(history[-k:]))
   if t:
    n,u,nd,r=t;v=[(r.get(x,0)+u*p)/(n+u) for x,p in enumerate(v)]
  return v
def extract(doc, base, ready_events):
 """ready_events sorted by earliest consumed prefix offset pos, each value bytes. A tuple can be precomputed for efficiency iff its event recognizer is causal on every possible continuation. Onsets consume only events with pos<=t. Multiple computed values at a shared offset follow label-independent caller order."""
 events=iter(ready_events);pending=next(events,None);last=-1
 rows=[];L=0.;t=0;end_raw=0;raw=[];ops=[];digit=False;lp=0.
 for t,x in enumerate(doc):
  while pending is not None and pending[0]<=t:
   pos,v=pending
   if type(pos) is not int or not (0<=pos<=len(doc)) or pos<last:raise ValueError('invalid prior event')
   if not isinstance(v,bytes) or not v or any(c not in DIG for c in v):raise ValueError('not integer spelling')
   ops.append(v);last=pos;pending=next(events,None)
  p,pd=base.prob(doc,t);L+=math.log(p)
  if x in DIG:
   if not digit:
    start=t;gap=doc[end_raw:t];hist=tuple(reversed(raw));sources=tuple(reversed(ops));lp=-math.log(pd);digit=True
   lp+=math.log(p)
  elif digit:
   y=doc[start:t];rows.append((gap,y,True,lp+math.log1p(-pd),hist,sources));raw.append(y);end_raw=t;digit=False
 if digit:rows.append((gap,doc[start:],False,lp,hist,sources))
 return rows,L
def paired(rows,L,lex,full):
 lex=parse(lex);full=parse(full);stats=defaultdict(lambda:[0,0.,0.,0,0,0])
 def upd(k,a,b,pl,pf):
  z=stats[k];z[0]+=1;z[1]+=a;z[2]+=b;z[3]+=int(pl);z[4]+=int(pf);z[5]+=int(pl!=pf)
 for i,(gap,y,c,lp,h,s) in enumerate(rows):
  a,ra=choice(lex,gap,h,s);b,rb=choice(full,gap,h,s);ga=logratio(lp,a,y,ra,c);gb=logratio(lp,b,y,rb,c)
  # Pointer offer accuracy (among ALL onsets), NOT unconditional raw greedy.
  pa=bool(a and (a==y if c else a.startswith(y)));pb=bool(b and (b==y if c else b.startswith(y)))
  band='not_seen' if y not in h else ('repeat_latest_raw' if h and h[0]==y else 'earlier_other_raw')
  for key in ('all',band,'last_document_run' if i+1==len(rows) else 'nonfinal_run'):upd(key,ga,gb,pa,pb)
  if s and y in s and (not h or h[0]!=y):upd('earlier_produced_not_latest_raw',ga,gb,pa,pb)
 return dict(stats)
