"""Exact shared-operation/readout edits for any admitted SHN1 raw model.
Unchanged resets cut causal state dependence. Score only changed intervals
and isolated readout events; exact signed integer-power objective and code.
"""
from signed_hankel_native import F,raw_prob,advance,wire,read
from certified_log_accumulation import canonical,select
from collections import Counter,defaultdict
from bisect import bisect_right

def p_event(B,x,a):return raw_prob(B,x)[a]
def factors(C,q):
 if q<=0:raise ValueError('proper law')
 C[q.numerator]+=1;C[q.denominator]-=1

class Trace:
 def __init__(self,B,raw,complete=True):
  self.x=tuple(raw);self.complete=bool(complete)
  d=len(B['alphabet']);self.y=self.x+((d,)if complete else ())
  if any(not 0<=a<d for a in self.x):raise ValueError('token ID index')
  z=B['init'];S=[];P=[];I=defaultdict(list)
  for i,a in enumerate(self.y):
   S.append(z);P.append(p_event(B,z,a));I[a].append(i)
   if i<len(self.x):z=advance(B,z,a)
  self.S=S;self.P=P;self.I=dict(I)
def merge(J):
 R=[]
 for a,b in sorted(J):
  if a>=b:continue
  if R and a<=R[-1][1]:R[-1]=(R[-1][0],max(b,R[-1][1]))
  else:R.append((a,b))
 return R

def delta(B,C,tr):
 if B['alphabet']!=C['alphabet']:raise ValueError('same token alphabet required')
 if len(B['init'])!=len(C['init']):return full_delta(B,C,tr),dict(events=len(tr.y),updates=len(tr.x),intervals=int(bool(tr.y)))
 n=len(tr.y);m=len(tr.x);d=len(B['alphabet'])
 O={i for i in range(d)if B['ops'][i]!=C['ops'][i]};Q={i for i in range(d+1)if B['readout'][i]!=C['readout'][i]}
 cuts=sorted(t for a in range(d)if a not in O and B['ops'][a][0]=='reset'for t in tr.I.get(a,()))
 def end(t):
  j=bisect_right(cuts,t);return min(n,cuts[j]+1)if j<len(cuts)else n
 J=[(t+1,end(t))for a in O for t in tr.I.get(a,())]
 if B['init']!=C['init']:J.append((0,end(-1)))
 J=merge(J);Fct=Counter();events=updates=0
 for a,b in J:
  z=C['init']if a==0 else advance(C,tr.S[a-1],tr.x[a-1]);updates+=int(a!=0)
  for t in range(a,b):
   y=tr.y[t];factors(Fct,p_event(C,z,y)/tr.P[t]);events+=1
   if t+1<b and t<m:z=advance(C,z,y);updates+=1
 # Changed readouts outside active state intervals.
 for y in Q:
  j=0
  for t in tr.I.get(y,()):
   while j<len(J) and J[j][1]<=t:j+=1
   if j<len(J) and J[j][0]<=t<J[j][1]:continue
   factors(Fct,p_event(C,tr.S[t],y)/tr.P[t]);events+=1
 return Fct,dict(events=events,updates=updates,intervals=len(J))
def full_delta(B,C,tr):
 f=Counter();z=C['init']
 for i,a in enumerate(tr.y):
  factors(f,p_event(C,z,a)/tr.P[i])
  if i<len(tr.x):z=advance(C,z,a)
 return f
def choose(B,candidates,docs,wordbits=64):
 # Validate both CPs; this path assumes exact same coordinates. Read performs
 # proper invariant metric/center/readout certificate. OFF always legal.
 B=read(wire(B));C=[B]+[read(wire(b))for b in candidates]
 T=[Trace(B,x,k)for x,k in docs];scores=[];stats=[];base=len(wire(B))
 for c in C:
  Fct=Counter();events=updates=intervals=0
  for t in T:
   f,z=delta(B,c,t);Fct.update(f);events+=z['events'];updates+=z['updates'];intervals+=z['intervals']
  Fct[2]+=8*(base-len(wire(c)))
  scores.append(canonical(Fct.items()));stats.append(dict(bytes=len(wire(c)),events=events,updates=updates,intervals=intervals))
 j,S=select(scores,wordbits)
 return j,C[j],dict(scores=stats,selection=S,full_events=sum(len(t.y)for t in T),candidate_count=len(C))
