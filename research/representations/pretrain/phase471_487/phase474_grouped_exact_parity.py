"""First actual eligible grouped TRAIN context, exact COW + batched
response score versus four independent trained-state full reader replays.
Only material execution parity; no quality inference or independent test.
"""
from pathlib import Path
from fractions import Fraction as F
from raw_boundary_conditioned_reader import NaturalBoundaryFull
from raw_natural_context_branches import FramePool,ContextPool
from raw_paired_response_batch import ResponsePool
from joint_latent_parse import Limits
import pickle,json,time,sys,resource,math
def main(sec):
 t=time.monotonic();G=pickle.loads(Path('phase470_grouped_train_roster.private.bin').read_bytes())
 i=next(i for i,(c,q,y,Q,A)in enumerate(G)if A);c,q0,y0,Q,A=G[i];q1,y1=A[0]
 z=Path('phase469_nll_portable.private.bin').read_bytes();L=Limits(sys.maxsize,sys.maxsize,sec)
 trained=NaturalBoundaryFull.read(z,L);root=FramePool(trained,owner_certified=True);g=root.fork()
 for y in (*c,256):g.observe(y)
 C=ContextPool(g.model,owner_certified=True);scores=[];stats=[]
 for q in (q0,q1):
  b=C.fork()
  try:
   for y in (*q,256):b.model.observe(y)
   p=ResponsePool(b.model,owner_certified=True)
   try:
    X,R=p.score_many((y0,y1),branch='copy',donor='direct',fallback=False);scores.append(tuple(X[w].mass for w in (y0,y1)));stats.append(R)
   finally:p.close()
  finally:b.close()
 C.close();g.close();root.close();trained.close()
 ctime=time.monotonic()-t
 for j,q in enumerate((q0,q1)):
  for k,w in enumerate((y0,y1)):
   M=NaturalBoundaryFull.read(z,L)
   for field in (c,q):
    for y in (*field,256):M.observe(y)
   x=F(1)
   for y in (*w,256):x*=M.observe(y)
   assert x==scores[j][k],('actual paired score mismatch',j,k)
   M.close();del M
   print('exact paired parity',j,k,round(time.monotonic()-t,2),flush=True)
 num=scores[0][0]*scores[1][1];den=scores[0][1]*scores[1][0];assert num>0 and den>0
 R=dict(scope='actual first deterministic eligible context, exact same trained RNS6 state for all four within-context response scores; COW context sharing and batched pure target parity vs four independent full replay. No broader quality assertion.',group_index=i,context_bytes=len(c),queries=2,answers=2,exact_four_pair_scores=True,pairing_sign=int(num>den)-int(num<den),pairing_log2_odds=math.log2(float(num/den)),cow_seconds=ctime,whole_seconds=time.monotonic()-t,context_symbols_saved_full_roster=sum((len(Q)-1)*(len(c)+1)for c,q,y,Q,A in G),stats=stats,named=L.receipt(),RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase474_grouped_exact_parity.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(float(sys.argv[1]))
