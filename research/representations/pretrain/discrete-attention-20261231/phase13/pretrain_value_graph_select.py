"""Native graph address selector over complete wire, not independent coordinate score; reference floating rankings. Search over actual observed type vocabulary extracted from a frozen source. One traversal of an observed historical triple; no claim general graph program synthesis."""
import math
from collections import defaultdict
from pretrain_value_graph_trie import fit as trie
from pretrain_value_selector import best_rate,vi,packleaf,wire_rank,LN2,parse,action
def bits(m):
 while m:
  l=m&-m;yield l.bit_length()-1;m-=l
def leaf(rows,allowed):
 H=defaultdict(list)
 for gap,p,active,hits in rows:
  for j in bits(hits&allowed):H[j].append(max(-p,0.))
 upper={}
 for j,v in H.items():
  if sum(v)>8*LN2*(2+len(vi(j>>1))):upper[j]=len(v)
 if not upper:return 0.,b''
 ok=sum(1<<j for j in upper);N={j:0 for j in upper}
 for gap,p,a,h in rows:
  for j in bits(a&ok):N[j]+=1
 best=(0.,b'')
 for j,n in N.items():
  g,m=best_rate(n,H[j])
  if m:
   w=packleaf(1+(j&1),j>>1,-m)
   if wire_rank(g,w)<wire_rank(*best):best=(g,w)
 return best
def fit(rows,allow_native):
 seen=0
 for g,p,a,h in rows:seen|=h
 allowed=sum(1<<j for j in bits(seen) if allow_native or not j&1)
 w,meta=trie(rows,lambda a:leaf(a,allowed));meta['ever_matched_actions']=allowed.bit_count()
 return w,meta
def tree(w):
 if not w:return None
 if w[:3]!=b'VG1':raise ValueError('VG1 required')
 return parse(b'VX1'+w[3:])
def label(t,gap):
 z=action(t,gap)
 return None if not z else ((z[1]<<1)|(z[0]-1),z[2])
def score(t,row):
 gap,p,active,hit=row;q=label(t,gap)
 if q is None:return 0.,False,False,None
 c,j=q
 if not (active>>c)&1:return 0.,False,False,q
 if hit>>c&1:
  from pretrain_value_selector import logmix
  return logmix(j,-p),True,True,q
 return math.log1p(-j/256),True,False,q
