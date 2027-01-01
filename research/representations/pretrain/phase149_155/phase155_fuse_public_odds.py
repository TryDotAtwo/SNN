"""Exact all-history composition of same-provider unquantized public odds.
No source replay: identical causal address/age and hard group features;
nested odds multiply. Physical CP price from actual canonical decoder."""
import argparse,json,resource
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import atomic_bytes
from phase134_role_bound import sha
from remote_odds_model import RemoteOdds,Recipe
from confidence_odds import Model
T0=perf_counter()
def fuse(M):
 if M.Q.cells!=1:raise ValueError('actual unquantized public confidence control only')
 R=M.R;A=[]
 for v,a in enumerate(R.R):
  if a is None:A.append(None);continue
  h=M.ids[v];H=None if not h else M.heads[h-1]
  rates=[]
  for prev in (0,1):
   for g in (0,1,2):
    rate=a.rate(prev,g);r=1 if H is None else H.rate((prev,g,0 if g==2 else 1))
    rates.append(rate*r)
  A.append(Recipe(a.step,a.lo,a.hi,tuple(rates)))
 Z=RemoteOdds(R.old,R.mask,A,R.warmup,R.write_start,R.base)
 # For each actual leaf/feature, check the exact algebraic product;
 # a neutral deleted recipe has ratio1 for every feature. Writes in
 # ROP are by actual old public ancestor addresses at all positions,
 # independent of whether a read recipe is enabled at that position.
 for v,(a,b)in enumerate(zip(A,Z.R)):
  if a is None:
   if b is not None:raise AssertionError('actual same inactive leaf')
   continue
  if b is None:
   if not a.neutral():raise AssertionError('actual same neutral deletion')
  elif a!=b:raise AssertionError('actual same age and feature product')
 return Z
def main():
 p=argparse.ArgumentParser()
 for k in ('proposal','score','old-score','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--as-limit',type=int,required=True);a=p.parse_args();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit))
 J=json.loads(Path(a.proposal).with_suffix('.json').read_text());K=json.loads(Path(a.score).with_suffix('.json').read_text());P=json.loads(Path(a.old_score).with_suffix('.json').read_text());cp=Path(str(a.proposal)+'.no_confidence.proposal.private.bin').read_bytes();M=Model.read(cp);R=M.R
 V=K['result']['no_confidence']['result'];O=P['result']['result'];bits=K['bits'];S=1<<bits
 if not K['complete']or not P['result']['complete']or P['bits']!=K['bits']or J['source']!=K['source']or K['source']!=P['source']or J['best']['no_confidence']['cp']['sha256']!=sha(cp)or V['cp_sha256']!=sha(cp)or V['old_cp_sha256']!=sha(M.old)or P['cp_sha256']!=sha(M.old)or O['old_cp_sha256']!=sha(R.old):raise ValueError('actual same independently scored source control')
 X=fuse(M);b=X.wire();Y=RemoteOdds.read(b)
 if Y.old!=R.old or Y.mask!=R.mask or Y.R!=X.R:raise ValueError('actual canonical portable fused law')
 g=(O['raw_lo']+V['raw_lo'],O['raw_hi']+V['raw_hi']);fee=8*(len(b)-len(R.old))*S
 q=atomic_bytes(str(a.out)+'.proposal.private.bin',b)if len(b)<len(cp)else None
 ret=dict(source=J['source'],nested_cp_sha256=sha(cp),nested_cp_bytes=len(cp),fused_cp_bytes=len(b),fused=q,old_bop_sha256=sha(R.old),bits=bits,recipe_count=len(Y.recipes),source_raw_gain_ticks=g,source_paid_gain_ticks=tuple(x-fee for x in g),fee_ticks=fee,bytes_saved=len(cp)-len(b),accepted=len(b)<len(cp),full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='exact all-history composition of two same-mask proper odds laws at the same causal provider, no probability replay; physical full CP fee')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(ret,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in ret.items()if k!='fused'},sort_keys=True),flush=True)
if __name__=='__main__':main()
