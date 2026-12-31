"""Lossless disjoint reverse-prefix program selection with caller-supplied leaf oracle. Features solely earlier raw bytes."""
import math
from collections import defaultdict
from pretrain_value_selector import vi,wire_rank,LN2
def fit(rows,choose_leaf,header=b"VG1"):
 rows=list(rows);meta={'nodes':0,'rows_at_nodes':0,'max_gap':max((len(r[0]) for r in rows),default=0)}
 # Recurse only over actual shared observations; not all 256^depth contexts.
 # Memory for Python sublists and history rows is charged independently of wire.
 def solve(idx,d,at_end=False):
  meta['nodes']+=1;meta['rows_at_nodes']+=len(idx)
  best=choose_leaf(idx)
  if at_end or len(idx)==0:return best
  kids=defaultdict(list)
  for r in idx:
   g=r[0];k=g[-1-d]+1 if d<len(g) else 0;kids[k].append(r)
  if len(kids)==1:
   # All observations are identical up to this edge. A deeper split can still
   # help if there is a later fork; compress common prefixes, not semantic rows.
   k=next(iter(kids))
   if not k:return best
   # All paths must retain their literal matching prefixes on deployment.
   gl=min(len(r[0]) for r in idx);end=d+1;ref=idx[0][0]
   while end<gl and all(r[0][-1-end]==ref[-1-end] for r in idx):end+=1
   if all(len(r[0])==end for r in idx):return best
   g,w=solve(idx,end)
   if w:
    for ii in reversed(range(d,end)):w=b'\x03\x01'+vi(1+ref[-1-ii])+w
    if wire_rank(g,w)<wire_rank(*best):best=g,w
   return best
  active=[]
  for k,sub in kids.items():
   g,w=solve(sub,d+1,not k)
   value=g-8*LN2*(len(vi(k))+len(w))
   if w and value>0:active.append((value,k,g,w))
  active.sort(key=lambda u:(-u[0],u[1]));total=0.;bl=1
  # Choosing top k independent child gains is exact for each k; arity header
  # varint sized, hence all useful cardinalities compared, no magic threshold.
  pick=0;score=best[0]-8*LN2*len(best[1]);pref=0.
  for i,(v,k,g,w) in enumerate(active,1):
   pref+=v;s=pref-8*LN2*(1+len(vi(i)))
   if s>score:pick=i;score=s
  if pick:
   sel=sorted(active[:pick],key=lambda z:z[1]);w=bytes([3])+vi(pick)+b''.join(vi(k)+w for v,k,g,w in sel);g=math.fsum(t[2] for t in sel)
   if wire_rank(g,w)<wire_rank(*best):best=g,w
  return best
 if not rows:return b'',meta|{'gain':0.,'net':0.}
 g,w=solve(rows,0);w=header+w if w else b''
 if g<=len(w)*8*LN2:w=b'';g=0.
 return w,dict(meta,gain=g,net=g-8*LN2*len(w),wire_bytes=len(w),rows=len(rows))
