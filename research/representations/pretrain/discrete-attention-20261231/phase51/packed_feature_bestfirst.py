"""Best-first exact first-feature value search with packed occurrence bounds."""
from causal_feature_bitsets import Tape
from causal_squared_features import feature_code
from packed_feature_selector import indices,paid
from collections import defaultdict
from fractions import Fraction as F
from heapq import heappush,heappop
from itertools import count
import time

def fit(docs,targets,probs,seconds,allowed=None,max_live=None,max_cached=None,overhead_bytes=0):
 T=Tape(docs);start=time.perf_counter();end=start+seconds
 assert len(targets)==T.n==len(probs)
 full=(1<<T.n)-1;allowed=full if allowed is None else allowed&full
 Y=defaultdict(int)
 for i,y in enumerate(targets):
  if allowed>>i&1:Y[y]|=1<<i
 B=[1+1/p for p in probs];H={};Q=[];serial=count();best=(F(1),None,None,None)
 pruned=evals=gate_nodes=pattern_nodes=popped=peak=0;complete=True
 root=T.root()
 def hitprod(m):
  if m in H:return H[m]
  z=F(1)
  for i in indices(m):z*=B[i]
  if max_cached is None or len(H)<max_cached:H[m]=z
  return z
 def gain(a,y):return hitprod(a&Y[y])/F(1<<a.bit_count())
 def code(f,y):return len(feature_code(f,y,1))+overhead_bytes
 def gate_bound(h,g,y):
  H0=g&Y[y]
  return paid(hitprod(H0)/F(1<<H0.bit_count()),min(code(((),h,m),y)for m in(1,2,3)))
 def pat_bound(u,h,S,g,y):
  H0=S&Y[y];P=hitprod(H0)/F(1<<H0.bit_count())
  V=gain(g,y)*(1<<(S&~Y[y]&full).bit_count())
  return paid(max(P,V),min(code((u,h,m),y)for m in(1,2,3)))
 def push(s,b):
  nonlocal pruned,peak,complete
  if b<=best[0]:pruned+=1;return
  if max_live is not None and len(Q)>=max_live:complete=False;return
  heappush(Q,(-b,next(serial),s));peak=max(peak,len(Q))
 def offer(u,h,m,a,y):
  nonlocal best,evals
  if not a:return
  f=u,h,m;c=feature_code(f,y,1);s=paid(gain(a,y),len(c)+overhead_bytes);evals+=1
  if s>best[0]or(s==best[0]and s>1 and (len(c),c)<(len(best[3]),best[3])):best=s,f,y,c
 for y in Y:push(('gate',(),root,y),gate_bound((),allowed,y))
 while Q:
  if time.perf_counter()>=end:complete=False;break
  b,_,s=heappop(Q);popped+=1
  if -b<=best[0]:pruned+=1;continue
  if s[0]=='gate':
   _,h,G,y=s;g=T.concatenate(G)&allowed;gate_nodes+=1
   offer((),h,1,g,y)
   # Child gates and child patterns all enter the same global optimistic queue.
   for a in T.A:
    GG=T.extend_gate(G,a,len(h));gg=T.concatenate(GG)&allowed
    if gg&Y[y]:push(('gate',(a,)+h,GG,y),gate_bound((a,)+h,gg,y))
    P=T.extend(root,a,False);S=T.feature(P,G,'presence')&allowed
    if S:
     R=T.extend(root,a,True);push(('pattern',(a,),P,R,h,G,y),pat_bound((a,),h,S,g,y))
    if time.perf_counter()>=end:complete=False;break
  else:
   _,u,P,R,h,G,y=s;g=T.concatenate(G)&allowed;pattern_nodes+=1
   offer(u,h,1,T.feature(R,G,'parity')&allowed,y)
   offer(u,h,2,T.feature(P,G,'presence')&allowed,y)
   offer(u,h,3,T.feature(R,G,'even')&allowed,y)
   for a in T.A:
    PP=T.extend(P,a,False);S=T.feature(PP,G,'presence')&allowed
    if S:
     RR=T.extend(R,a,True);v=u+(a,);push(('pattern',v,PP,RR,h,G,y),pat_bound(v,h,S,g,y))
    if time.perf_counter()>=end:complete=False;break
  if max_live is not None and not complete:break # omitted frontier must be reported
  if time.perf_counter()>=end:complete=False;break
 s,f,y,_=best
 return (f,y),dict(complete=complete,popped=popped,gates=gate_nodes,patterns=pattern_nodes,exact_evals=evals,pruned=pruned,peak_frontier=peak,cache=len(H),paid_ratio=str(s),seconds=time.perf_counter()-start)
def control():
 from packed_feature_selector import selector
 X=[(1,2,1),(2,1),(1,1,2),(2,2)];Y=[];Q=[]
 for x in X:
  for t in x+(0,):Y.append(t);Q.append(F(1,10000))
 a,r=selector(X,Y,Q,30);b,s=fit(X,Y,Q,30)
 assert F(r['paid_ratio'])==F(s['paid_ratio'])
 c,z=fit(X,Y,Q,30,max_live=0);assert not z['complete']and c==(None,None)
 return dict(best=s,cap=z)
if __name__=='__main__':
 import json;print(json.dumps(control()))
