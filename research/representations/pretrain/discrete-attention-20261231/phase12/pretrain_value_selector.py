"""Train one normalized address-dependent digit source on raw prefix gaps. No arithmetic interpretation, target labels or manual delimiters. See pretrain_value_run_law for its raw-byte deployment law.

Row fields: (past non-digit gap, observed digit bytes, closed, log P_B(run event|digit onset), tuple(raw history newest first), tuple(producer history newest first)). All histories and gap are frozen as of START. No fit of spelling probability from the outcome. Dynamic program is exact over the declared prefix trie/one-action-per-leaf and wire format modulo floating scores; tie prefers smaller code then lexicographic wire. Root absence is empty bytes, any installed stream is VX1+node. No claim arbitrary learned attention.
"""
import math,bisect
from collections import defaultdict
LN2=math.log(2);D=256
def vi(n):
 if type(n)!=int or n<0:raise ValueError('uvar')
 r=[]
 while n>=128:r.append((n&127)|128);n>>=7
 return bytes(r+[n])
def getv(b,i):
 n=s=0;j=i
 while i<len(b):
  v=b[i];i+=1;n|=(v&127)<<s
  if v<128:
   if b[j:i]!=vi(n):raise ValueError('noncanonical uvar')
   return n,i
  s+=7
 raise ValueError('truncated')
def packleaf(typ,age,j):
 if typ not in (1,2) or not 0<j<D:raise ValueError('rate/type')
 return bytes([typ])+vi(age)+bytes([j])
def parse(w):
 if not w:return None
 if not w.startswith(b'VX1'):raise ValueError('magic')
 def node(i):
  typ=w[i];i+=1
  if typ in (1,2):
   age,i=getv(w,i);j=w[i]
   if not j:raise ValueError('rate')
   return (typ,age,j),i+1
  if typ!=3:raise ValueError('node')
  n,i=getv(w,i);kids={};prev=-1
  for _ in range(n):
   a,i=getv(w,i)
   if a>256 or a<=prev:raise ValueError('key or ordering')
   prev=a;kids[a],i=node(i)
  if not kids:raise ValueError('empty')
  return kids,i
 root,i=node(3)
 if i!=len(w):raise ValueError('trailing')
 return root
def action(tree,gap):
 for b in reversed(gap):
  if not isinstance(tree,dict):return tree
  tree=tree.get(1+b)
 if isinstance(tree,dict):tree=tree.get(0)
 return tree
def choice(tree,gap,raw,produced):
 a=action(tree,gap)
 if not a:return b'',0.
 typ,age,j=a;hist=raw if typ==1 else produced
 return (hist[age],j/D) if age<len(hist) else (b'',0.)
def wire_rank(g,w):return (-(g-8*LN2*len(w)),len(w),w)
def logmix(j,l):
 if j==0:return 0.
 # l=-log p_cond>=0
 a=math.log1p(-j/D);b=math.log(j/D)+l;m=max(a,b)
 return m+math.log(math.exp(a-m)+math.exp(b-m))
def best_rate(n,hit):
 # For l>=0 true posterior gain concave; derivative sign in q is equivalent
 # to sum posterior native mass minus q*n, safe and stable at interior q.
 assert hit and len(hit)<=n
 inv=[math.exp(-max(v,0.)) for v in hit]
 lo=1;hi=D-1
 while lo<hi:
  j=(lo+hi)//2;q=j/D
  der=sum(1/(q+(1-q)*x) for x in inv)-n
  if der>0:lo=j+1
  else:hi=j
 ks={0,lo,max(0,lo-1)}
 def g(j):return (n-len(hit))*math.log1p(-j/D)+sum(logmix(j,x) for x in hit)
 return max(((g(j),-j) for j in ks),key=lambda a:a)
def leaf(rows,types):
 best=(0.,b'');hits=defaultdict(list);length={t:[] for t in types}
 for gap,y,closed,lp,h,k in rows:
  for t in types:
   S=h if t==1 else k;length[t].append(len(S))
   # On a censored final numeral its multiple completing candidates all count.
   for i,v in enumerate(S):
    if v==y if closed else v.startswith(y):hits[t,i].append(-lp)
 for l in length.values():l.sort()
 for (t,i),vs in hits.items():
  # All hit gain <= -log p even favoring ideal no miss; optional dominance
  # below uses same floating objective as fit, not an outward interval certificate.
  if sum(vs)<=8*LN2*(2+len(vi(i))):continue
  n=len(rows)-bisect.bisect_right(length[t],i);g,mj=best_rate(n,vs);j=-mj
  if j:
   wire=packleaf(t,i,j)
   if wire_rank(g,wire)<wire_rank(*best):best=g,wire
 return best
def fit(rows,types=(1,2)):
 rows=list(rows);meta={'nodes':0,'rows_at_nodes':0,'max_gap':max((len(r[0]) for r in rows),default=0)}
 # Recurse only over actual shared observations; not all 256^depth contexts.
 # Memory for Python sublists and history rows is charged independently of wire.
 def solve(idx,d,at_end=False):
  meta['nodes']+=1;meta['rows_at_nodes']+=len(idx)
  best=leaf(idx,types)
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
 g,w=solve(rows,0);w=b'VX1'+w if w else b''
 if g<=len(w)*8*LN2:w=b'';g=0.
 return w,dict(meta,gain=g,net=g-8*LN2*len(w),wire_bytes=len(w),rows=len(rows))
