"""Strong actual same-activation previous-observed-group public control.
No new DGR query. Actual old FNG leaf-ID policy and exact source q
endpoint profiles. Float rate proposal priority, full physical CP and
directed endpoint score authoritative.
"""
import argparse,json,math,resource
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
import numpy as np
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from broad_mass_packet import MassPacket
from phase134_public_tape import FrozenPublicTape
from broad_role_transport import BroadBinary
from broad_mass_learning import grid_r32
from broad_public_odds import Profile,packed_moments,rate_wire
from broad_public_odds_pair import matched_pair,matched_pair_score
from pim_gate_select import pred,succ
from predictive_state_operations import Work,Refused
from pst_structured_memory_fit import Physical
T0=perf_counter()
def sparse_profile(qlo,qhi,z):
 D=[]
 for Q in (qlo,qhi):
  A=[]
  for s in (0,1):
   x,n=np.unique(Q[z==s],return_counts=True);A.append(tuple((int(k),int(v))for k,v in zip(x,n)))
  D.append(tuple(A))
 return Profile(1<<31,tuple(D))
def numeric(qlo,qhi,z,r):
 r=float(r);Q=(qhi if r>=1 else qlo).astype(np.float64)/(1<<31)
 return float(np.sum(z*math.log2(r)-np.log1p((r-1)*Q)/math.log(2)))
def rates(qlo,qhi,z,M,bits,W):
 # Candidate from actual residual moments + numerical root of the
 # concave endpoint score, exact primitive physical neighbors.
 E={F(1)};Q=M.rate_candidates(bits,bits,W);E.update(x[0]for x in Q['offers']);cap=(1<<bits)-1;w=(bits+6)//7
 for sign in (1,-1):
  q=(qhi if sign==1 else (1<<31)-qlo).astype(np.float64)/(1<<31);y=z if sign==1 else 1-z
  def grad(x):
   r=math.exp(x);return float(np.sum(y-r*q/(1+(r-1)*q)))
  if grad(0)<=0:continue
  a,b=0.,math.log(cap)
  if grad(b)>0:a=b
  else:
   while True:
    m=(a+b)/2
    if m==a or m==b:break
    if grad(m)>0:a=m
    else:b=m
  v=min(F(cap),F(math.exp((a+b)/2)))
  for i in range(1,w+1):
   for j in range(1,w+1):
    U=(1<<min(bits,7*i))-1;V=(1<<min(bits,7*j))-1
    for p0 in (pred(v,U,V,W),succ(v,U,V,W),F(U)):
     if p0 is not None and 1<=p0<=U and p0.numerator<=U and p0.denominator<=V:E.add(p0 if sign==1 else 1/p0)
 B={}
 for r in E:
  k=len(rate_wire(r));s=numeric(qlo,qhi,z,r)
  if k not in B or s>B[k][0]:B[k]=(s,r)
 return tuple(B.values()),Q['global_upper'],len(E)
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','mass','tape','proposal','shared-score','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');out=Path(a.out);J=json.loads(Path(a.proposal).with_suffix('.json').read_text());R=json.loads(Path(a.shared_score).read_text());cp=Path(str(a.proposal)+'.proposal.private.bin').read_bytes()
 if J['source']!=I or R['source']!=I or J['old_sha256']!=sha(old)or R['old_sha256']!=sha(old)or J['cp_sha256']!=sha(cp)or R['proposal_sha256']!=sha(cp)or not R['score']['complete']:raise ValueError('actual same verified source control candidate')
 B=BroadBinary.read(cp);policy=B.policies[0];bits=J['bits'];S=1<<bits
 with MassPacket(a.mass,a.partition,old,raw,O)as M:
  with FrozenPublicTape(a.tape,old,raw,O,W)as T:
   if not hasattr(policy,'compiled_leaves')or B.channels[0].groups[0]!=M.mask:raise ValueError('actual same old-ID active control policy')
   active=np.asarray(tuple(v is not None for v in policy.compiled_leaves()),dtype=bool);leaf=np.frombuffer(T.leaf,dtype='<u4');Y=np.frombuffer(raw,dtype=np.uint8)
   L=np.asarray([(M.mask>>i)&1 for i in range(256)],dtype=np.uint8)
   chunks=[]
   for a0,b in zip(O,O[1:]):
    if b-a0>2:chunks.append(np.flatnonzero(active[leaf[a0+2:b]])+a0+2)
   idx=np.concatenate(chunks)if chunks else np.empty(0,np.int64);n=len(idx)
   if n!=J['active_calls']:raise ValueError('actual complete same active source call extent')
   prev=L[Y[idx-1]];z=L[Y[idx]];ys=bytes(Y[idx]);v=M.masses;Q=np.frombuffer(v,dtype=np.uint8).reshape(-1,32);buf=Q[idx].tobytes();del Q;v.release()
   del leaf,Y,idx
   moments,mstat=packed_moments(ys,M.mask,buf,prev,2,W,phys,max(1,n));qlo=grid_r32(buf,0,n,31);qhi=grid_r32(buf,0,n,31,upper=True);profiles=[];offers=[];upp=[];nrate=[]
   for j in (0,1):
    k0=prev==j;p=sparse_profile(qlo[k0],qhi[k0],z[k0]);profiles.append(p);v,U,N=rates(qlo[k0],qhi[k0],z[k0],moments[j],bits,W);offers.append(v);upp.append(U);nrate.append(N)
   # Also same-activation static rate candidate (shared score across
   # both source rows); price actual pair codec, so no unfair fee.
   v,_,N=rates(qlo,qhi,z,moments[0]+moments[1],bits,W)
   best=None
   for s0,r0 in offers[0]:
    for s1,r1 in offers[1]:
     C=matched_pair(old,M.mask,policy,(r0,r1),warmup=2,base=T.B);b=C.wire();fee=len(b)-len(old);score=s0+s1-8*fee
     if best is None or score>best[0]:best=(score,b)
   for s0,r0 in v:
    C=matched_pair(old,M.mask,policy,(r0,r0),warmup=2,base=T.B);b=C.wire();fee=len(b)-len(old);score=s0-8*fee
    if best is None or score>best[0]:best=(score,b)
   if best is None:raise Refused('actual no matched public rate')
   b=best[1];q=matched_pair_score(b,profiles,policy,bits,W,expected_calls=n,expected_old=old,expected_mask=M.mask,warmup=2)
   h=atomic_bytes(str(out)+'.proposal.private.bin',b)
   Z=dict(source=I,old_sha256=sha(old),bits=bits,calls=n,prior_group_counts=[x.N for x in profiles],moment_profile=mstat,offered_rate_counts=nrate,continuous_moment_raw_upper_ticks=sum(upp),control=q,cp_sha256=h['sha256'],cp_bytes=len(b),extra_bytes=len(b)-len(old),scope='same causal active leaf-ID mask and two public prior observed group odds rates, warmup2, exact directed q-grid endpoint raw+physical CP; finite rate proposals, stronger public calibration, no latent state or old replay',full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(out.with_suffix('.json'),(json.dumps(Z,indent=2)+'\n').encode());print(json.dumps(Z,sort_keys=True),flush=True)
if __name__=='__main__':main()
