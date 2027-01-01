"""Separate locally reconstructible ROP provider reads from truly
history-varying source calls. No raw or old likelihood scan.
Compiler is exact for all histories; source strata verify actual extent.
"""
import argparse,json,math,hashlib,resource
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as F
from time import perf_counter
import numpy as np
from phase131_dgr_frozen_ledger import atomic_bytes
from phase134_role_bound import sha
from remote_odds_model import RemoteOdds,Recipe
from broad_public_odds import OddsMoments
T0=perf_counter()
def known(M,v,a):
 """Return remote group if every history of resolved leaf determines it,
 or missing2 if all admissible ages fit and found none; None otherwise.
 Restrict to positions guaranteed at/after declared write_start.
 """
 B=M.base;w=b'' if not v else B.contexts[v-1];k=a.address(B,v);key=b'' if not k else B.contexts[k-1];L=len(w);K=len(key)
 # For history length>=L, donor age a0 <= L−write_start ensures
 # donor position always after first eligible write; key also fits.
 cap=min(L-K,L-M.write_start)
 if a.hi is not None:cap=min(cap,a.hi)
 for age in range(a.lo,cap+1):
  i=L-age
  if not K or w[i-K:i]==key:return (M.mask>>w[i])&1
 if a.hi is not None and a.hi<=cap:return 2
 return None

def main():
 p=argparse.ArgumentParser()
 for k in ('moments','remote','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--as-limit',type=int,required=True);a=p.parse_args();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit))
 J=json.loads(Path(a.moments).with_suffix('.json').read_text());R=json.loads(Path(a.remote).with_suffix('.json').read_text());cp=Path(str(a.remote)+'.proposal.private.bin').read_bytes();M=RemoteOdds.read(cp);B=M.base;P=B.parent;bits=J['bits'];S=1<<bits
 if not J['complete']or J['source']!=R['source']or J['corrected_bop_sha256']!=sha(M.old)or R['cp']['sha256']!=sha(cp):raise ValueError('actual same remote/source')
 dep=np.ones(len(P),dtype=np.int64)
 for i in range(1,len(P)):dep[i]+=dep[P[i]]
 start=np.r_[0,np.cumsum(dep)];path=Path(str(a.moments)+'.cells.private.bin')
 with path.open('rb')as f:
  if path.stat().st_size!=40*6*int(start[-1])or hashlib.file_digest(f,'sha256').hexdigest()!=J['cells']['sha256']:raise ValueError('actual immutable same moment packet')
 A=np.memmap(path,mode='r',dtype='<i8').reshape(-1,2,3,5);Q=defaultdict(lambda:defaultdict(lambda:[0]*5));calls=defaultdict(int);leaves=defaultdict(int);varying_cells=0;new=[]
 for v,r in enumerate(M.R):
  if r is None:new.append(None);continue
  if r.lo!=2 or r.hi is not None or M.write_start!=1 or M.warmup!=2:raise ValueError('actual same strict remote source')
  i=int(start[v])+r.step;g=known(M,v,r);z=A[i];local_only=(len(set(r.rates[:3]))==1 and len(set(r.rates[3:]))==1)
  if g is not None:
   if any(int(z[x,y,0])for x in (0,1)for y in (0,1,2)if y!=g):raise ValueError('actual local proof conflicts with source')
   x,y=r.rates[g],r.rates[3+g];new.append(Recipe(0,2,None,(x,x,x,y,y,y)));kind='locally_reconstructible'
  elif local_only:new.append(r);kind='already_local'
  else:new.append(r);kind='history_unresolved'
  leaves[kind]+=1
  for h in (0,1):
   good=[q for q in range(3)if z[h,q,0]>0]
   varied=len({r.rates[h*3+q]for q in good})>1
   if kind=='history_unresolved'and varied:varying_cells+=1
   for q in range(3):
    rate=r.rates[h*3+q]
    if rate==1:continue
    t='observed_history_varying'if kind=='history_unresolved'and varied else kind
    calls[t]+=int(z[h,q,0]);D=Q[t][rate]
    for j in range(5):D[j]+=int(z[h,q,j])
 score={}
 for k,G in Q.items():
  l=h=0
  for r,c in G.items():
   O=OddsMoments(*c,S);l+=O.bound(r,bits,'lower');h+=O.bound(r,bits,'upper')
  score[k]=dict(raw_lower_ticks=l,raw_upper_ticks=h,active_calls=calls[k])
 X=RemoteOdds(M.old,M.mask,new,M.warmup,M.write_start,B);b=X.wire();X=RemoteOdds.read(b)
 # All known leaf replacements are guaranteed on every history; all
 # other recipes are unchanged. Exact current source law equality.
 if len(b)<len(cp):q=atomic_bytes(str(a.out)+'.proposal.private.bin',b)
 else:q=None
 Z=dict(source=J['source'],remote_sha256=sha(cp),bits=bits,leaves=dict(leaves),observed_varying_local_strata=varying_cells,score=score,original_cp_bytes=len(cp),compiled_cp_bytes=len(b),compiled=q,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='all-history locally reconstructible age-address compiler and observed within-current-leaf rate variation; directed source score partition, not causal population gain')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(Z,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in Z.items()if k!='compiled'},sort_keys=True),flush=True)
if __name__=='__main__':main()
