"""Input-only visible skeleton routing and new prose-context evidence."""
import math,json,time,hashlib,re
from collections import Counter,defaultdict
from joint_invocation import data as prior
from invocation_train import expression_rows,Native,LEX
from invocation_pipeline import eligible
def read3():
 D,_=prior()
 def f(d):return int.from_bytes(hashlib.sha256(b'prose-shape-v1'+d).digest(),'big')%5
 return [d for d in D if f(d)!=0],[d for d in D if f(d)==0]
def white(x):return b''.join(x.split())
def visible(prefix,S,bound,trigger):
 if not prefix.endswith(trigger):return []
 x=prefix[:-len(trigger)].rstrip()
 if not x.endswith(bound):return []
 x=x[:-len(bound)].rstrip();M=list(LEX.finditer(x))
 if not M or M[-1].end()!=len(x):return []
 G=[white(x[a.end():b.start()])for a,b in zip(M,M[1:])]
 best=[];k=0
 for j,g in enumerate(S):
  n=len(g)
  if n<=len(G) and tuple(G[-n:])==tuple(white(y)for y in g):
   if n>k:best=[];k=n
   if n==k:best.append(j)
 return best
def preflight():
 t=time.perf_counter();F=Native.load(open('learned_native_fst.bin','rb').read());G=Native.load(open('learned_native_fst2.bin','rb').read());D,V=read3();R=[(d[:p],g)for d in D for p,e,w,g,h,c in expression_rows(d,F)];S=sorted({g for x,g in R});sid={g:i for i,g in enumerate(S)};C=Counter();shape=[Counter(),Counter()]
 for p,g in R:
  v=visible(p,S,F.bound,b'<<');z=bool(v);C['all']+=1;C['explicit' if z else 'no_explicit']+=1;C['explicit_correct_shape']+=sid[g] in v
  C['supported_explicit' if z else 'supported_no_explicit']+=eligible(g,F,G);shape[z][sid[g]]+=1
 out=dict(counts=dict(C),shapes=len(S),no_explicit_shapes=len(shape[0]),explicit_shapes=len(shape[1]),fit_docs=len(D),seconds=time.perf_counter()-t,scope='new nested prior FIT only, input-visible skeleton grammar; no conditional score')
 open('prose_shape_preflight.json','w').write(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':preflight()
