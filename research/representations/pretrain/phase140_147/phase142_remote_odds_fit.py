"""Shared primitive-rate bank source proposal and exact decoded ROP1 price.
Floating-point splits/ranking propose; only directed aggregate moments
and actual canonical bytes authorize the reported paid lower bound.
No actual likelihood replay or independent test in this phase.
"""
import argparse,json,math,resource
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
from remote_odds_model import RemoteOdds,Recipe,bank_wire,policy_wire
T0=perf_counter()
def nat_score(d,v,r):
    if r==1:return np.zeros_like(d)
    z=float(r);same=d if z>=1 else -d;r=max(z,1/z)
    return (same+v)*math.log(r)-v*(r-1)
def ideal(d,v,cap):
    if v>0:return min(cap,1+d/v)
    return cap if d>0 else 1.
def fit_rate(d,v,sign,bits):
    cap=(1<<bits)-1;r=ideal(d,v,cap);E={F(1)}
    # Compare each actual integer field-width boundary and neighbors;
    # proposals not claimed globally optimal across all primitive rates.
    for w in range(1,(bits+6)//7+1):
     A=(1<<min(bits,7*w))-1;x=min(float(A),r);b=max(1,min(A,int(A/max(1,x))))
     p=F(x).limit_denominator(b)
     if p.numerator<=A:E.add(p)
     E.add(F(min(A,max(1,round(x)))))
    def score(q):
     u=float(q);z=(d+v)*math.log(u)-v*(u-1);return z/math.log(2)-8*len(rate_wire(q))
    z=max(E,key=lambda q:(score(q),-len(rate_wire(q)),-q))
    return z if sign>0 else 1/z
def make_pool(d,v,sign,bits):
    # Optimal continuous lower-envelope score is concave-parameter fit;
    # choose split by actual pooled D,V sorted by unconstrained ratio.
    order=np.argsort(np.divide(d,v,out=np.full_like(d,np.inf),where=v>0),kind='stable')
    D=np.cumsum(d[order]);V=np.cumsum(v[order]);N=len(order);return (D,V,0,N,sign)
def pool_fit(pool,bits):
    D,V,a,b,sign=pool;d=float(D[b-1]-(D[a-1]if a else 0));v=float(V[b-1]-(V[a-1]if a else 0));return fit_rate(d,v,sign,bits)
def split(pool,bits):
    D,V,a,b,sign=pool
    if b-a<2:return None
    d=D[b-1]-(D[a-1]if a else 0);v=V[b-1]-(V[a-1]if a else 0)
    dl=D[a:b-1]-(D[a-1]if a else 0);vl=V[a:b-1]-(V[a-1]if a else 0);dr=d-dl;vr=v-vl;cap=(1<<bits)-1
    def L(d,v):
     r=np.minimum(cap,1+np.divide(d,v,out=np.full_like(d,np.inf),where=v>0))
     return ((d+v)*np.log(r)-v*(r-1))/math.log(2)
    gain=L(dl,vl)+L(dr,vr)-float(L(np.array(d),np.array(v)))
    k=a+1+int(np.argmax(gain));p=(D,V,a,k,sign);q=(D,V,k,b,sign)
    r=pool_fit(p,bits);s=pool_fit(q,bits);old=pool_fit(pool,bits)
    if r==s:return None
    # Marginal shared dictionary ticket cost. This is only a proposal
    # stop, not a global upper through unknown exact recipes.
    z=float(gain[k-a-1])-8*max(0,len(rate_wire(r))+len(rate_wire(s))-len(rate_wire(old)))
    return z,p,q
def proposals(d,v,bits,deadline):
    A=[]
    for sign in (1,-1):
     ix=sign*d>0
     if np.any(ix):A.append(make_pool(sign*d[ix],v[ix],sign,bits))
    seen=set();last=0
    while A and perf_counter()<deadline:
     K=tuple(sorted({F(1),*(pool_fit(p,bits)for p in A)},key=rate_wire))
     width=(len(K)-1).bit_length()
     if K not in seen and (not seen or width>last or len(K)==(1<<width)):
      seen.add(K);last=width;yield K
     opts=[(i,split(p,bits))for i,p in enumerate(A)];opts=[(i,q)for i,q in opts if q is not None]
     if not opts:break
     i,(g,p,q)=max(opts,key=lambda x:x[1][0])
     if g<=0:break
     A[i:i+1]=[p,q]
    K=tuple(sorted({F(1),*(pool_fit(p,bits)for p in A)},key=rate_wire))
    if K not in seen:yield K
def exact_score(M,cells,start,bits):
    Q=defaultdict(lambda:[0,0,0,0,0]);calls=0
    for leaf,a in enumerate(M.R):
     if a is None:continue
     ix=int(start[leaf])+a.step
     if ix>=start[leaf+1]or a.lo!=2 or a.hi is not None:raise ValueError('actual same strict remote source scope')
     for j,r in enumerate(a.rates):
      if r==1:continue
      C=cells[ix,j];z=Q[r]
      for k,m in enumerate(('n','dl','dh','vl','vh')):z[k]+=int(C[m])
      calls+=int(C['n'])
    lo=hi=0;S=1<<bits
    for r,row in Q.items():
     Z=OddsMoments(*row,S);lo+=Z.bound(r,bits,'lower');hi+=Z.bound(r,bits,'upper')
    fee=8*M.paid_bytes*S
    return dict(raw_lower_ticks=lo,raw_upper_ticks=hi,paid_lower_ticks=lo-fee,paid_upper_ticks=hi-fee,fee_ticks=fee,active_calls=calls,used_rates=len(Q),recipes=len(M.recipes),cp_bytes=len(M.wire()))
def main():
 p=argparse.ArgumentParser()
 for k in ('moments','control','partition','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));deadline=T0+a.seconds;J=json.loads(Path(a.moments).with_suffix('.json').read_text());K=json.loads(Path(a.control).with_suffix('.json').read_text());old=Path(str(a.control)+'.proposal.private.bin').read_bytes();D=old_definition(old);mask=Path(str(a.partition)+'.mask.private.bin').read_bytes();bits=J['bits'];S=1<<bits
 if not J['complete'] or J['corrected_bop_sha256']!=sha(old) or K['cp_sha256']!=sha(old) or J['source']!=K['source']or D.model.mask!=int.from_bytes(mask,'little'):raise ValueError('actual same verified BOP/moment source')
 B=ExactFrozen(D.base_cp);P=B.parent;depth=np.ones(len(P),dtype=np.int64)
 for i in range(1,len(P)):depth[i]+=depth[P[i]]
 start=np.r_[0,np.cumsum(depth)];R=int(start[-1]);path=Path(str(a.moments)+'.cells.private.bin')
 import hashlib
 with path.open('rb')as f:
  if path.stat().st_size!=40*6*R or hashlib.file_digest(f,'sha256').hexdigest()!=J['cells']['sha256']:raise ValueError('actual immutable same source moments')
 C=np.memmap(path,mode='r',dtype=np.dtype([('n','<u8'),('dl','<i8'),('dh','<i8'),('vl','<i8'),('vh','<i8')])).reshape(R,6)
 if len(P)!=J['contexts']or R!=J['leaf_ancestor_pairs']:raise ValueError('actual same source context geometry')
 d=(C['dl'].astype(float)+C['dh'].astype(float))/(2*S);v=(C['vl'].astype(float)+C['vh'].astype(float))/(2*S)
 # Lower-envelope proposals; exact directed scores aggregate only the
 # resulting actually selected disjoint leaves. Overlapping ancestor
 # cells influence the bank offer, not the measured likelihood.
 best=None;outcomes=[]
 for rates in proposals(d[C['n']>0],v[C['n']>0],bits,deadline):
  if perf_counter()>=deadline:break
  score=np.zeros_like(d);sel=np.full(d.shape,rates.index(F(1)),dtype=np.int32)
  for k,r in enumerate(rates):
   z=nat_score(d,v,r)/math.log(2);ok=z>score;score[ok]=z[ok];sel[ok]=k
  A=score.sum(axis=1);X=np.maximum.reduceat(A,start[:-1]);pick=[]
  for i in range(len(P)):
   k=int(start[i]+np.argmax(A[start[i]:start[i+1]]));rs=tuple(rates[j]for j in sel[k])
   # Unused strata stay neutral rather than arbitrary learned rate.
   pick.append(None if all(r==1 for r in rs)else Recipe(k-int(start[i]),2,None,rs))
  uses=Counter(x for x in pick if x is not None);bank=tuple(sorted(uses,key=Recipe.key));p0=RemoteOdds(old,D.model.mask,pick,2,1,B)
  # Offer full assignment and a tariff-aware sparse assignment from
  # actual codec bank bytes / usage and actual packed reference width.
  # Not safe exclusion, physical canonical price evaluated below.
  one=(len(bank)).bit_length();freq={r:8*len(r.key())/uses[r]+one for r in bank}
  for name,rs in [('full',pick),('tariff_priority',[r if r is not None and X[i]>freq[r]else None for i,r in enumerate(pick)])]:
   if perf_counter()>=deadline:break
   M=p0 if name=='full'else RemoteOdds(old,D.model.mask,rs,2,1,B)
   cp=M.wire();M=RemoteOdds.read(cp)
   Z=exact_score(M,C,start,bits);Z.update(bank_rates=len(rates),route=name)
   outcomes.append(Z);print(json.dumps(Z,sort_keys=True),flush=True)
   if best is None or Z['paid_lower_ticks']>best[0]:best=(Z['paid_lower_ticks'],cp,Z)
  # Once physical code-width grows without paying more, still allow
  # next data-derived split; deadline is explicit resource bound.
 if best is None:raise ValueError('actual no completed candidate')
 cp=best[1];q=atomic_bytes(str(a.out)+'.proposal.private.bin',cp)
 Z=dict(source=J['source'],old_bop_sha256=sha(old),bits=bits,cp=q,best=best[2],outcomes=outcomes,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='finite shared rate proposals, actual decoded strict remote leaf policy, directed moment lower/upper and full CP fee, not exact attained likelihood or heldout')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(Z,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in Z.items()if k!='cp'},sort_keys=True),flush=True)
if __name__=='__main__':main()
