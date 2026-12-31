"""Independent native-law certificates on invented states; no real corpora or training.
Test normalized conditional interval only where source prefix has positive mass."""
from fractions import Fraction as F
from collections import defaultdict
from mention_index import Mentions
from mention_test import exact
from mention_bounded import bounded,cell_bounds,best,resolve_best
def check():
 raw=bytearray();I=Mentions(raw,20,1000)
 for c in b'2 11 1 01 2=2':raw.append(c);I.observe(c)
 cut=I.cut();H=[I.literal(s) for s in I.stream(cut)][::-1];n=len(H);shape=[((),F(1,3)),((b'1',b''),F(2,3))];ts=orders=0;add=0
 for k in ((1,0,0),(250,223,199),(256,0,255)):
  mix=defaultdict(F)
  for sh,w in shape:
   p,_=exact(H,sh,b'=',k)
   for s,a in p.items():mix[s]+=w*a
  for x in (b'',b'1',b'111',b'2',b'2=',b'2x',b'20',b'01'):
   true=[sum(v for s,v in mix.items() if s.startswith(x+bytes([y]))) for y in range(256)]+[mix.get(x,0)]
   last=[F(0)]*257
   for K in range(n+1):
    lo,d,L=bounded(I,cut,x,shape,b'=',*k,K);assert all(a<=b<=c for a,b,c in zip(last,lo,true));last=lo
    assert 0<=sum(y-v for y,v in zip(true,lo))<=d;add+=1
    true_mass=sum(true)
    if true_mass:
     for p,(a,b) in zip(true,cell_bounds(lo,d)):assert a<=p/true_mass<=b
    j=best(lo,d)
    if j is not None:assert true[j]==max(true) and j==true.index(max(true));orders+=1
    ts+=1
 # Cannot force rare old observed surface to zero at K<n. Truncated estimate must be unresolved.
 raw=bytearray();I=Mentions(raw,60,800)
 for c in b'7,'+b'1,'*200:raw.append(c);I.observe(c)
 s=I.cut();sh=[((),F(1))]
 j,lo,d,path=resolve_best(I,s,b'7',sh,b'=',1,0,0,max_retained=2);assert j is None and sum(lo)==0 and d>0
 j,lo,d,path2=resolve_best(I,s,b'',sh,b'=',1,0,0,max_retained=2);assert j==49 and path2[0][0]==1
 return dict(exact_aggregate_missing_mass_enclosures=add,projection_cases=ts,candidate_winners_checked=orders,
             ancient_rare_prefix_safely_unresolved=True,greedy_common_prefix_certified_K=path2[0][0],total_actual_mentions=s.n)
if __name__=='__main__':print(check())
