"""Offline diagnostic, not a deployed causal predictor.
Exact capacity frontier for exogenous unit versions, no reload, obligatory fixed read law when retained.
Additive exact rational credits OR multiplicative exact rational full likelihood ratios (no floating log).
"""
from fractions import Fraction as F
from collections import deque
def frontier(versions,K,product=False):
 # Each version (birth, [(exclusive release time, incremental read gain/ratio),...]); total order supplied.
 if not isinstance(K,int) or K<0:raise ValueError('capacity')
 op=(lambda x,y:x*y) if product else (lambda x,y:x+y)
 inv=(lambda x:1/x) if product else (lambda x:-x)
 one=F(1 if product else 0);V=list(versions);times=set();O=[]
 for birth,reads in V:
  times.add(birth);prev=birth;q=one;hi=one;ops=[]
  for t,d in reads:
   if t<=prev:raise ValueError('strict ordered release times needed')
   d=F(d)
   if product and d<=0:raise ValueError('ratio must be positive')
   prev=t;q=op(q,d);times.add(t)
   if q>hi:ops.append((t,q));hi=q # later and no higher reward never needed
  O.append((birth,ops))
 if not times:return ([one]*(K+1),[[] for _ in range(K+1)])
 ts=sorted(times);loc={v:i for i,v in enumerate(ts)};n0=len(ts);n=n0+len(O);edges=[];chosen=[]
 def edge(u,v,c,w):
  e=len(edges);edges.extend(([u,v,c,w],[v,u,0,inv(w)]));return e
 for i in range(n0-1):edge(i,i+1,K,one)
 for vi,(birth,a) in enumerate(O):
  node=n0+vi;edge(loc[birth],node,1,one)
  for t,w in a:chosen.append((edge(node,loc[t],1,w),vi,t))
 vout=[one];plans=[[]]
 if n0==1:return [one]*(K+1),[[] for _ in range(K+1)]
 for k in range(1,K+1):
  # Prior flow optimal => residual network has no strictly better cycle. Bellman--Ford.
  d=[None]*n;d[0]=one
  for it in range(n-1):
   changed=False
   for a,b,cap,w in edges:
    if cap and d[a] is not None:
     y=op(d[a],w)
     if d[b] is None or d[b]<y:d[b]=y;changed=True
   if not changed:break
  if d[n0-1] is None:raise AssertionError('free idle track missing')
  vout.append(op(vout[-1],d[n0-1]))
  # Recover a simple path among exact tight edges without cycles/tie ambiguity.
  adj=[[] for _ in d]
  for ie,(u,v,c,w) in enumerate(edges):
   if c and d[u] is not None and op(d[u],w)==d[v]:adj[u].append((v,ie))
  p={0:None};todo=deque([0])
  while todo and n0-1 not in p:
   u=todo.popleft()
   for v,ie in adj[u]:
    if v not in p:p[v]=ie;todo.append(v)
  u=n0-1
  while u:
   i=p[u];edges[i][2]-=1;edges[i^1][2]+=1;u=edges[i][0]
  plans.append([(i,t) for e,i,t in chosen if edges[e^1][2]])
  if d[n0-1]==one:
   # Nondecreasing concave additive value (log value in product mode).
   # Idle tracks fill remaining capacities without changing valid plan.
   while len(vout)<K+1:vout.append(vout[-1]);plans.append(plans[-1].copy())
   break
 return vout,plans
def brute(versions,K,product=False):
 import itertools,math
 one=F(1 if product else 0);op=(lambda x,y:x*y) if product else (lambda x,y:x+y);choices=[]
 for s,reads in versions:
  a=[(s,one)];v=one
  for e,d in reads:v=op(v,F(d));a.append((e,v))
  choices.append(a)
 endpoints=sorted({t for s,r in versions for t in [s]+[e for e,d in r]})
 best=[one]*(K+1)
 for c in itertools.product(*choices):
  occ=max((sum(s<=t<e for (s,_),(e,v) in zip(versions,c)) for t in endpoints),default=0)
  z=one
  for _,g in c:z=op(z,g)
  for b in range(occ,K+1):best[b]=max(best[b],z)
 return best
def check():
 import random,itertools
 g=random.Random(43261);n=0;nonmono=0;bits=0
 for prod in (False,True):
  for _ in range(160):
   V=[]
   for j in range(g.randrange(1,6)):
    s=g.randrange(0,7);ends=sorted(g.sample(range(s+1,11),g.randrange(min(3,10-s)+1)))
    gains=[F(g.randrange(1,12),g.randrange(1,12)) if prod else F(g.randrange(-8,9),g.randrange(1,5)) for k in ends];V.append((s,list(zip(ends,gains))))
   Fv,plans=frontier(V,3,prod);assert Fv==brute(V,3,prod)
   for k,p in enumerate(plans):
    starts={i:s for i,(s,_) in enumerate(V)};assert len({i for i,_ in p})==len(p)
    for t in range(11):assert sum(starts[i]<=t<e for i,e in p)<=k
    one=F(1 if prod else 0);z=one;op=(lambda x,y:x*y) if prod else (lambda x,y:x+y)
    for i,e in p:
     for t,gain in V[i][1]:
      if t<=e:z=op(z,gain)
    assert z==Fv[k]
   if prod:assert all(Fv[i+1]/Fv[i]<=Fv[i]/Fv[i-1] for i in range(1,3))
   else:assert all(Fv[i+1]-Fv[i]<=Fv[i]-Fv[i-1] for i in range(1,3))
   bits=max(bits,max(x.numerator.bit_length()+x.denominator.bit_length() for x in Fv));n+=1
 return dict(independent_lattices=n,frontier_entries=4*n,proof_arithmetic='Fraction, both signed-additive and positive-ratio modes',largest_output_num_plus_den_bits=bits)
if __name__=='__main__':print(check())
