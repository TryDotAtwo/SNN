"""Exact minimum discarded-observation mass for nonconstant output embedding.
Uses saved raw categorical histogram only; no corpus, model fit, or target.
"""
from collections import defaultdict,deque,Counter
from pathlib import Path
import json,itertools,time,sys
def cut(H,source,sink,ys):
 # Undirected bipartite graph on output symbols and raw other-role keys.
 C=defaultdict(dict)
 def add(u,v,n):
  C[u][v]=C[u].get(v,0)+n;C[v][u]=C[v].get(u,0)+n
 root=('y',source);goal=('y',sink)
 for x,h in H.items():
  for y,n in h.items():add(('x',x),('y',y),n)
 # Edmonds-Karp integral flow and residual source component.
 flow=0;aug=0
 while True:
  p={root:None};q=deque([root])
  while q and goal not in p:
   u=q.popleft()
   for v,n in C[u].items():
    if n>0 and v not in p:p[v]=u;q.append(v)
  if goal not in p:break
  v=goal;n=None
  while v!=root:u=p[v];n=C[u][v] if n is None else min(n,C[u][v]);v=u
  v=goal
  while v!=root:u=p[v];C[u][v]-=n;C[v][u]+=n;v=u
  flow+=n;aug+=1
 A={y for y in ys if ('y',y) in p}
 assert source in A and sink not in A
 assert flow==cost(H,A)
 return flow,sorted(A),aug
def cost(H,A):
 return sum(min(sum(n for y,n in h.items()if y in A),sum(n for y,n in h.items()if y not in A))for h in H.values())
def analyze(tuples):
 H=defaultdict(Counter);ys=set()
 for x,n in tuples:
  y=x[-1]
  if y==11:continue # existing fixed EOS index, terminal structurally separate
  H[tuple(x[:-1])][y]+=n;ys.add(y)
 ys=sorted(ys);root=ys[0]
 allcut=[cut(H,root,y,ys)for y in ys[1:]]
 opt,A,_=min(allcut)
 total=sum(sum(h.values())for h in H.values())
 injective=sum(sum(h.values())-max(h.values())for h in H.values())
 # This independent exhaustive subset check is validation only on actual
 # small alphabet, not needed in general mincut algorithm.
 brute=min(cost(H,{root}|{y for i,y in enumerate(ys[1:])if mask>>i&1})for mask in range((1<<(len(ys)-1))-1))
 assert opt==brute
 return dict(total_nonterminal=total,output_alphabet=ys,other_keys=len(H),nonconstant_min_discard=opt,
             fraction=opt/total,witness_partition=A,root_to_each=[dict(sink=y,cut=c,part=A,augmentations=k)for y,(c,A,k)in zip(ys[1:],allcut)],
             injective_min_discard=injective,injective_fraction=injective/total,exhaustive_validation_partitions=(1<<(len(ys)-1))-1)
def run(d):
 t=time.perf_counter();out={k:analyze(v['histogram'])for k,v in d['providers'].items()}
 print(json.dumps(dict(scope='saved raw FIT counts only; arbitrary F(x)+g(y) exact on retained observations; no semantic labels or model fit',providers=out,seconds=time.perf_counter()-t)))
if __name__=='__main__':run(json.loads(Path(sys.argv[1]).read_text()))
