"""Same local-only laws with the exact dense/sparse ROP1 coding option.
No remote dependence: all three remote/missing rows are identical per
previous-group value. Source offers and exact full physical CP price.
"""
import argparse,json,math,resource,hashlib
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from time import perf_counter
import numpy as np
from phase131_dgr_frozen_ledger import atomic_bytes
from phase134_role_bound import sha
from role_old_law import old_definition
from frozen_context_native import ExactFrozen
from broad_public_odds_pair import Z
from remote_odds_model import RemoteOdds,Recipe
from phase142_remote_odds_fit import proposals,nat_score,exact_score
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('moments','control','remote','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));deadline=T0+a.seconds;J=json.loads(Path(a.moments).with_suffix('.json').read_text());K=json.loads(Path(a.control).with_suffix('.json').read_text());Q=json.loads(Path(a.remote).with_suffix('.json').read_text());old=Path(str(a.control)+'.proposal.private.bin').read_bytes();D=old_definition(old);b=Path(str(a.remote)+'.proposal.private.bin').read_bytes();R=RemoteOdds.read(b);B=ExactFrozen(D.base_cp);P=B.parent;bits=J['bits'];S=1<<bits
 if not J['complete']or J['source']!=K['source']or J['source']!=Q['source']or J['corrected_bop_sha256']!=sha(old)or K['cp_sha256']!=sha(old)or Q['cp']['sha256']!=sha(b)or R.old!=old or R.mask!=D.model.mask or R.warmup!=2:raise ValueError('actual same source old and remote')
 depth=np.ones(len(P),dtype=np.int64)
 for i in range(1,len(P)):depth[i]+=depth[P[i]]
 start=np.r_[0,np.cumsum(depth)];path=Path(str(a.moments)+'.cells.private.bin')
 with path.open('rb')as f:
  if path.stat().st_size!=40*6*int(start[-1])or hashlib.file_digest(f,'sha256').hexdigest()!=J['cells']['sha256']:raise ValueError('actual immutable same source moment packet')
 A=np.memmap(path,mode='r',dtype=np.dtype([('n','<u8'),('dl','<i8'),('dh','<i8'),('vl','<i8'),('vh','<i8')])).reshape(-1,6)
 C=np.memmap(path,mode='r',dtype='<i8').reshape(-1,2,3,5)[start[:-1]].sum(axis=2,dtype=np.int64)
 assert int(C[:,:,0].sum())==J['statistics']['targets']
 d=(C[:,:,1].astype(float)+C[:,:,2])/(2*S);v=(C[:,:,3].astype(float)+C[:,:,4])/(2*S);active=np.array([x is not None for x in R.R],bool);outcomes=[];best={}
 from itertools import chain
 shared=tuple(sorted({F(1),*(r for a0 in R.recipes for r in a0.rates)}))
 for matched in (False,True):
  actual=(C[:,:,0]>0)&(active[:,None]if matched else True);seen=set()
  for rates in chain((shared,),proposals(d[actual],v[actual],bits,deadline)):
   if perf_counter()>=deadline:break
   if rates in seen:continue
   seen.add(rates);score=np.zeros_like(d);sel=np.full(d.shape,rates.index(F(1)),dtype=np.int32)
   for k,r in enumerate(rates):
    z=nat_score(d,v,r)/math.log(2);ok=z>score;score[ok]=z[ok];sel[ok]=k
   T=[]
   for i in range(len(P)):
    x,y=tuple(rates[j]for j in sel[i])
    T.append(None if (x,y)==Z or matched and not active[i]else Recipe(0,2,None,(x,x,x,y,y,y)))
   gain=score.sum(axis=1);use=Counter(x for x in T if x is not None);width=len(use).bit_length();tariff={r:8*len(r.key())/use[r]+width for r in use}
   for name,rows in [('full',T),('tariff_priority',[r if r is not None and gain[i]>tariff[r]else None for i,r in enumerate(T)])]:
    M=RemoteOdds(old,D.model.mask,rows,2,1,B);cp=M.wire();M=RemoteOdds.read(cp)
    if any(r is not None and (len(set(r.rates[:3]))!=1 or len(set(r.rates[3:]))!=1)for r in M.R):raise ValueError('actual local only decoded law')
    z=exact_score(M,A,start,bits);z.update(bank_rates=len(rates),route=name,matched_remote_leaf_scope=matched);outcomes.append(z);print(json.dumps(z),flush=True)
    if matched not in best or best[matched][0]<z['paid_lower_ticks']:best[matched]=(z['paid_lower_ticks'],cp,z)
 if set(best)!={False,True}:raise ValueError('actual missing both local controls')
 H={}
 for m,(_,cp,z)in best.items():H[str(int(m))]=dict(score=z,cp=atomic_bytes(str(a.out)+('.matched'if m else '.global')+'.proposal.private.bin',cp))
 Z0=dict(source=J['source'],old_bop_sha256=sha(old),remote_sha256=sha(b),bits=bits,best=H,outcomes=outcomes,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='local-only reoptimized finite shared rates in same actual portable dense/sparse recipe codec, all remote rows identical; exact source moment bounds and full CP fee; no attained likelihood or heldout')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(Z0,indent=2)+'\n').encode());print(json.dumps(Z0['best'],sort_keys=True),flush=True)
if __name__=='__main__':main()
