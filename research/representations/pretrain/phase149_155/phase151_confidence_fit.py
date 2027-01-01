"""Joint source confidence-code / public operation-head proposals.
Actual old ROP provider, exact per-leaf moments, strongest no-new-
confidence control, full serialized CP. TRAIN only, no TEST."""
import argparse,json,math,resource,hashlib
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from time import perf_counter
import numpy as np
from phase131_dgr_frozen_ledger import atomic_bytes
from phase134_role_bound import sha
from remote_odds_model import RemoteOdds
from confidence_odds import Model,Head
from confidence_quantizer import ScalarClassifier
from broad_public_odds import OddsMoments,rate_wire
from phase142_remote_odds_fit import proposals,nat_score,fit_rate
T0=perf_counter()
def head(R,k):
 rows=[]
 for h in (0,1):
  for j,r in enumerate(R[h]):
   if r==1:continue
   a=(h,2,0)if j==2*k else (h,j//k,j%k+1)
   rows.append((a,r))
 H=Head(3,tuple(rows));return None if H.neutral()else H
def exact_score(M,A,bits,cp_bytes):
 k=M.Q.cells;D=defaultdict(lambda:[0]*5);calls=0;S=1<<bits
 for i,j in enumerate(M.ids):
  if not j:continue
  H=M.heads[j-1]
  for a,r in H.rows:
   h,g,c=a;z=2*k if g==2 else g*k+(c-1);d=D[r]
   for x in range(5):d[x]+=int(A[i,h,z,x])
   calls+=int(A[i,h,z,0])
 lo=hi=0
 for r,v in D.items():
  q=OddsMoments(*v,S);lo+=q.bound(r,bits,'lower');hi+=q.bound(r,bits,'upper')
 fee=8*(cp_bytes-len(M.old))*S
 return dict(raw_lower_ticks=lo,raw_upper_ticks=hi,paid_lower_ticks=lo-fee,paid_upper_ticks=hi-fee,fee_ticks=fee,active_calls=calls,used_rates=len(D),heads=len(M.heads),cp_bytes=cp_bytes)
def main():
 p=argparse.ArgumentParser()
 for k in ('moments','proposal','score','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));deadline=T0+a.seconds;J=json.loads(Path(a.moments).with_suffix('.json').read_text());K=json.loads(Path(a.score).with_suffix('.json').read_text());cp=Path(str(a.proposal)+'.proposal.private.bin').read_bytes();R=RemoteOdds.read(cp);bits=J['bits'];S=1<<bits
 if not J['complete']or not K['result']['complete']or J['source']!=K['source']or J['corrected_rop_sha256']!=sha(cp)or K['cp_sha256']!=sha(cp)or len(R.R)!=J['contexts']:raise ValueError('actual same verified ROP source')
 w=Path(str(a.moments)+'.classifier.private.bin').read_bytes();Q=ScalarClassifier.read(w);path=Path(str(a.moments)+'.cells.private.bin')
 if J['classifier']['sha256']!=sha(w)or J['code_cells']!=Q.cells:raise ValueError('actual certified classifier')
 with path.open('rb')as f:
  if path.stat().st_size!=J['moments']['bytes']or hashlib.file_digest(f,'sha256').hexdigest()!=J['moments']['sha256']:raise ValueError('actual immutable confidence moments')
 V=len(R.R);k=Q.cells;A=np.memmap(path,mode='r',dtype='<i8').reshape(V,2,2*k+1,5)
 if int(A[:,:,:,0].sum())!=J['stats']['calls']:raise ValueError('actual complete source cells')
 B=np.concatenate((A[:,:,:k].sum(axis=2,keepdims=True),A[:,:,k:2*k].sum(axis=2,keepdims=True),A[:,:,2*k:]),axis=2)
 active=np.array([x is not None for x in R.R],bool);recipe=np.asarray(R.ids,dtype=np.intp);outcomes=[];best={}
 for scope,ids,G in [('global',np.where(active,1,0),2),('semantic_recipe',recipe,len(R.recipes)+1),('leaf',np.where(active,np.arange(V)+1,0),V+1)]:
  if perf_counter()>=deadline:break
  for name,q0,X in [('no_confidence',ScalarClassifier(()),B),('confidence',Q,A)]:
   if perf_counter()>=deadline:break
   z0=q0.cells;C=np.zeros((G,2,2*z0+1,5),dtype=np.int64);np.add.at(C,ids,X)
   d=(C[...,1].astype(float)+C[...,2])/(2*S);v=(C[...,3].astype(float)+C[...,4])/(2*S);use=C[...,0]>0
   def materialize(heads,priority,rate_count,route):
    M=Model(R,q0,tuple(heads[int(i)]for i in ids));b=M.wire()
    if b==cp:return
    M=Model.read(b);z=exact_score(M,X,bits,len(b));z.update(classifier=name,scope=scope,bank_rates=rate_count,route=route);outcomes.append(z);print(json.dumps(z,sort_keys=True),flush=True)
    if name not in best or z['paid_lower_ticks']>best[name][0]:best[name]=(z['paid_lower_ticks'],b,z)
   if scope=='global':
    rates=[]
    for h in range(2):
     row=[]
     for j in range(2*z0+1):
      t=d[1,h,j];w0=v[1,h,j];row.append(fit_rate(abs(t),w0,1 if t>=0 else -1,bits))
     rates.append(row)
    H=head(rates,z0);materialize([None,H],None,len({r for x in rates for r in x}),'direct_global')
   # Leaf refinement reuses the actual shared bank from strongest
   # preceding global/semantic-recipe model; no second blind rate sweep.
   # This is an explicit proposal, not an exclusion of new rates.
   if scope=='leaf' and name in best:
    P=Model.read(best[name][1]);menu=(tuple(sorted({F(1),*(r for h in P.heads for _,r in h.rows)},key=rate_wire)),)
   else:menu=proposals(d[use],v[use],bits,deadline)
   for rates in menu:
    if perf_counter()>=deadline:break
    score=np.zeros_like(d);sel=np.full(d.shape,rates.index(F(1)),dtype=np.int32)
    for j,r in enumerate(rates):
     z=nat_score(d,v,r)/math.log(2);m=z>score;score[m]=z[m];sel[m]=j
    heads=[head(tuple(tuple(rates[j]for j in row)for row in sel[g]),z0)for g in range(G)];heads[0]=None
    gain=score.sum(axis=(1,2));n=Counter(h for h in heads if h is not None);w0=len(n).bit_length()
    tariff={h:8*len(h.wire())/n[h]+w0 for h in n}
    materialize(heads,gain,len(rates),'full')
    materialize([h if h is not None and gain[g]>tariff[h]else None for g,h in enumerate(heads)],gain,len(rates),'tariff_priority')
    if scope=='global':break
 if not best:raise ValueError('actual no completed confidence materialization')
 H={}
 for name,(_,b,z)in best.items():H[name]=dict(score=z,cp=atomic_bytes(str(a.out)+'.'+name+'.proposal.private.bin',b))
 ret=dict(source=J['source'],old_rop_sha256=sha(cp),bits=bits,best=H,outcomes=outcomes,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='finite learned global/actual semantic recipe/leaf confidence heads, physical canonical CP and exact moment bound; no full likelihood or heldout')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(ret,indent=2)+'\n').encode());print(json.dumps(H,sort_keys=True),flush=True)
if __name__=='__main__':main()
