"""Prospective complete same-context grouped TRAIN question/answer
pairing diagnostic on a frozen actual portable RNS6 model. Uses exact
COW context/query reuse and batched pure response scores, verified
Phase474. No fitting, no independent DEV claim. Group progress private.
"""
from pathlib import Path
from raw_boundary_conditioned_reader import NaturalBoundaryFull
from raw_natural_context_branches import FramePool,ContextPool
from raw_paired_response_batch import ResponsePool
from joint_latent_parse import Limits,Refused
from directed_source_score import ticks
from fractions import Fraction as F
from collections import Counter
import pickle,json,time,sys,resource
def main(sec):
 t=time.monotonic();G=pickle.loads(Path('phase470_grouped_train_roster.private.bin').read_bytes());z=Path('phase469_nll_portable.private.bin').read_bytes();L=Limits(sys.maxsize,sys.maxsize,sec);trained=NaturalBoundaryFull.read(z,L);root=FramePool(trained,owner_certified=True)
 C=Counter();records=[];S=1<<24;reason=None
 p=Path('phase477_grouped_pair_diagnostic.private.jsonl')
 with p.open('w')as fout:
  for i,(c,q0,y0,Q,A)in enumerate(G):
   if not A:continue
   if time.monotonic()-t>sec:reason='actual time cap';break
   group=root.fork();pool=None;matrix={};stats=Counter()
   try:
    for y in (*c,256):group.observe(y)
    pool=ContextPool(group.model,owner_certified=True);queries=tuple(dict.fromkeys(q for q,y in Q));answers=tuple(dict.fromkeys(y for q,y in Q))
    for q in queries:
     branch=pool.fork()
     try:
      for y in (*q,256):branch.model.observe(y)
      R=ResponsePool(branch.model,owner_certified=True)
      try:
       X,stat=R.score_many(answers,branch='copy',donor='direct',fallback=False)
       matrix[q]={y:v.mass for y,v in X.items()};stats['old_trie_edges']+=stat['edges'];stats['old_forks']+=stat['forks']
      finally:R.close()
     finally:branch.close()
   except Refused as e:
    reason=str(e);break
   finally:
    if pool is not None:pool.close()
    group.close()
   D=Counter();pair=[]
   for j,(q,y)in enumerate(Q):
    for k in range(j+1,len(Q)):
     q1,y1=Q[k]
     if q1==q or y1==y:continue
     a=matrix[q][y]*matrix[q1][y1];b=matrix[q][y1]*matrix[q1][y];assert a>0 and b>0;lo,hi=ticks(a/b,24)
     tag='both_alternate' if (q,y)!=(q0,y0)and(q1,y1)!=(q0,y0) else 'includes_original'
     sign=int(a>b)-int(a<b);D[tag+'_pairs']+=1;D[tag+'_positive']+=sign>0;D[tag+'_ties']+=sign==0;D[tag+'_negative']+=sign<0;D[tag+'_log_odds_lo']+=lo;D[tag+'_log_odds_hi']+=hi
     pair.append((j,k,sign,lo,hi))
   C.update(D);C.update(stats);C['groups']+=1;C['queries']+=len(queries);C['answer_cells']+=len(queries)*len(answers);C['context_symbols']+=len(c)+1;C['naive_context_symbols']+=len(queries)*len(answers)*(len(c)+1)
   fout.write(json.dumps(dict(group=i,queries=len(queries),answers=len(answers),pairs=pair),separators=(',',':'))+'\n');fout.flush()
   if C['groups']%10==0:print('groups',C['groups'],'pairs',C['both_alternate_pairs']+C['includes_original_pairs'],'seconds',round(time.monotonic()-t,2),flush=True)
 root.close();trained.close()
 O=dict(scope='frozen strongest NLL RNS6 trained snapshot, complete prospective same-context grouped official TRAIN roster, all distinct query-response likelihood pairs exact, separate original-associated and both-alternate contrasts; no fitting or independent DEV.',counts=dict(C),log_grid_bits=24,complete=C['groups']==sum(bool(A)for c,q,y,Q,A in G),reason=reason,seconds=time.monotonic()-t,named=L.receipt(),RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase477_grouped_pair_diagnostic.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
