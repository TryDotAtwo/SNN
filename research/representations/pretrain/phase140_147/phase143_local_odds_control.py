"""Reoptimized proper public previous-group/leaf control for ROP1.
One exact source moment partition, same warmup and BOP old law.
Reports globally offered and selected-ROP-leaf matched control separately.
"""
import argparse,json,math,resource,hashlib
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from time import perf_counter
import numpy as np
from phase131_dgr_frozen_ledger import atomic_bytes
from phase134_role_bound import sha
from role_old_law import old_definition
from frozen_context_native import ExactFrozen
from broad_public_odds import OddsMoments,rate_wire
from broad_public_odds_pair import PairLeafModel,Z,pair_key
from remote_odds_model import RemoteOdds
from phase142_remote_odds_fit import proposals,nat_score
T0=perf_counter()
def make(old,mask,B,P):
 P=list(P)
 if b'' in B.ids:P[0]=P[B.ids[b'']]
 rows=tuple((i,P[i])for i in range(1,len(P))if B.contexts[i-1] and P[i]!=P[B.parent[i]])
 M=PairLeafModel(old,mask,P[0],rows,2,B)
 if tuple(P)!=M.compiled_pairs():raise ValueError('actual exact resolved leaf pair policy')
 return M
def exact(M,C,bits):
 Q=defaultdict(lambda:[0]*5);calls=0
 for i,p in enumerate(M.compiled_pairs()):
  if p==Z:continue
  for j,r in enumerate(p):
   if r==1:continue
   row=C[i,j];z=Q[r]
   for k in range(5):z[k]+=int(row[k])
   calls+=int(row[0])
 S=1<<bits;lo=hi=0
 for r,row in Q.items():
  a=OddsMoments(*row,S);lo+=a.bound(r,bits,'lower');hi+=a.bound(r,bits,'upper')
 fee=M.paid_bytes*8*S
 return dict(raw_lower_ticks=lo,raw_upper_ticks=hi,paid_lower_ticks=lo-fee,paid_upper_ticks=hi-fee,fee_ticks=fee,active_calls=calls,used_rates=len(Q),recipes=len(M.pairs),cp_bytes=len(M.wire()))
def main():
 p=argparse.ArgumentParser()
 for k in ('moments','control','remote','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));deadline=T0+a.seconds;J=json.loads(Path(a.moments).with_suffix('.json').read_text());K=json.loads(Path(a.control).with_suffix('.json').read_text());Q=json.loads(Path(a.remote).with_suffix('.json').read_text());old=Path(str(a.control)+'.proposal.private.bin').read_bytes();D=old_definition(old);b=Path(str(a.remote)+'.proposal.private.bin').read_bytes();R=RemoteOdds.read(b);B=ExactFrozen(D.base_cp);P=B.parent;bits=J['bits'];S=1<<bits
 if not J['complete']or J['source']!=K['source']or J['source']!=Q['source']or J['corrected_bop_sha256']!=sha(old)or K['cp_sha256']!=sha(old)or Q['cp']['sha256']!=sha(b)or R.old!=old or R.mask!=D.model.mask or R.warmup!=2:raise ValueError('actual same accepted old/local/remote source')
 depth=np.ones(len(P),dtype=np.int64)
 for i in range(1,len(P)):depth[i]+=depth[P[i]]
 start=np.r_[0,np.cumsum(depth)];path=Path(str(a.moments)+'.cells.private.bin')
 with path.open('rb')as f:
  if path.stat().st_size!=40*6*int(start[-1])or hashlib.file_digest(f,'sha256').hexdigest()!=J['cells']['sha256']:raise ValueError('actual immutable same source moment packet')
 A=np.memmap(path,mode='r',dtype='<i8').reshape(-1,2,3,5)
 C=A[start[:-1]].sum(axis=2,dtype=np.int64)
 assert int(C[:,:,0].sum())==J['statistics']['targets']
 d=(C[:,:,1].astype(float)+C[:,:,2])/(2*S);v=(C[:,:,3].astype(float)+C[:,:,4])/(2*S)
 active=np.array([x is not None for x in R.R],bool);outcomes=[];best={}
 for matched in (False,True):
  actual=(C[:,:,0]>0)&(active[:,None]if matched else True)
  for rates in proposals(d[actual],v[actual],bits,deadline):
   if perf_counter()>=deadline:break
   score=np.zeros_like(d);sel=np.full(d.shape,rates.index(F(1)),dtype=np.int32)
   for k,r in enumerate(rates):
    z=nat_score(d,v,r)/math.log(2);ok=z>score;score[ok]=z[ok];sel[ok]=k
   T=[tuple(rates[j]for j in sel[i])if not matched or active[i]else Z for i in range(len(P))]
   gain=score.sum(axis=1);use=Counter(x for x in T if x!=Z);width=len(use).bit_length()
   tariff={r:8*len(pair_key(r))/use[r]+width for r in use}
   for name,rows in [('full',T),('tariff_priority',[r if r!=Z and gain[i]>tariff[r] else Z for i,r in enumerate(T)])]:
    M=make(old,D.model.mask,B,rows);cp=M.wire();M=PairLeafModel.read(cp);z=exact(M,C,bits);z.update(bank_rates=len(rates),route=name,matched_remote_leaf_scope=matched);outcomes.append(z);print(json.dumps(z),flush=True)
    if matched not in best or best[matched][0]<z['paid_lower_ticks']:best[matched]=(z['paid_lower_ticks'],cp,z)
 if set(best)!={False,True}:raise ValueError('actual missing both completed local controls')
 A={}
 for m,(_,cp,z)in best.items():A[str(int(m))]=dict(score=z,cp=atomic_bytes(str(a.out)+('.matched'if m else '.global')+'.proposal.private.bin',cp))
 Z0=dict(source=J['source'],old_bop_sha256=sha(old),remote_sha256=sha(b),bits=bits,best=A,outcomes=outcomes,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='reoptimized finite candidate shared local-only paired odds model and selected ROP1 leaf-scope control, exact directed moment bounds and full CP fee, no attained likelihood or heldout')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(Z0,indent=2)+'\n').encode());print(json.dumps(Z0['best'],sort_keys=True),flush=True)
if __name__=='__main__':main()
