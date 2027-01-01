"""Independent exact native matched BPX full/detached/hard TRAIN scores,
same actual ROP provider and corrected neutral source. Physical CP fee;
no heldout, old or provider replay."""
import argparse,json,math,resource
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from phase134_public_tape import FrozenPublicTape
from frozen_remote_provider import Provider
from frozen_nested_grid import Grid
from broad_provider_overlay import Model
from bpx_forest_native import score_bpx
from latent_role_program import Limits
from predictive_state_operations import Work
from pst_structured_memory_fit import Physical
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','tape','provider','grid','old-proposal','old-score','proposal','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit))
 raw,O,I=meta_source(a.raw,a.meta);dgr=Path(a.base).read_bytes();old=Path(str(a.old_proposal)+'.proposal.private.bin').read_bytes();J=json.loads(Path(a.proposal).with_suffix('.json').read_text());K=json.loads(Path(a.old_score).with_suffix('.json').read_text());N=len(raw);bits=J['bits']
 if J['source']!=I or K['source']!=I or J['old_rop_sha256']!=sha(old)or K['cp_sha256']!=sha(old)or K['old_dgr_sha256']!=sha(dgr)or not K['result']['complete']:raise ValueError('actual same verified ROP source')
 W=Work(math.inf,math.inf,a.seconds);P=Physical(a.as_limit,'as');L=Limits(a.as_limit,N+1,N+1,a.as_limit//8,8*a.as_limit,W);out=[]
 with FrozenPublicTape(a.tape,dgr,raw,O,W)as T,Provider(a.provider,old,raw,O,a.old_score)as H,Grid(a.grid,old,raw,O,a.old_score)as G:
  for q in J['candidates']:
   cp=Path(str(a.proposal)+f'.candidate{q["index"]}.private.bin').read_bytes();M=Model.read(cp)
   if q['cp']['sha256']!=sha(cp)or q['cp']['bytes']!=len(cp)or M.old!=old or M.mode!=0:raise ValueError('actual canonical source candidate')
   cps=tuple(M.with_mode(m).wire()for m in (0,1,2))
   R=score_bpx(a.lib,cps,T,H,G,L,memory=a.as_limit,other_named_bytes=0,seconds=a.seconds-(perf_counter()-T0),gate_cap=L.cells,ref_cap=L.handles,bits=bits,physical_limit=a.as_limit,physical=P)
   if not R['complete']:raise ValueError(('actual complete independent source score',q['index'],R['failure']))
   f,d,h=R['results'];lo,hi=q['detached_moment_bounds']
   if f['raw_lo']<q['jensen'][0] or d['raw_lo']<lo or d['raw_hi']>hi or any(z['fee']!=q['fee']for z in R['results']):raise ValueError('actual independent BPX score inconsistent with directed moment certificate')
   R['full_minus_detached_ticks']=(f['raw_lo']-d['raw_hi'],f['raw_hi']-d['raw_lo'])
   R['full_minus_hard_ticks']=(f['raw_lo']-h['raw_hi'],f['raw_hi']-h['raw_lo'])
   R['index']=q['index'];R['origin']=q['origin'];out.append(R)
   print(json.dumps(dict(index=q['index'],scores=R['results'],full_minus_detached_ticks=R['full_minus_detached_ticks'],full_minus_hard_ticks=R['full_minus_hard_ticks'],seconds=R['seconds']),sort_keys=True),flush=True)
 ret=dict(source=I,old_rop_sha256=sha(old),bits=bits,complete=len(out)==len(J['candidates']),scope=J['scope'],results=out,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,claim='full decoded matched BPX source controls; no latent superiority beyond explicit comparators, no heldout')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(ret,indent=2)+'\n').encode());print(json.dumps(ret,sort_keys=True),flush=True)
if __name__=='__main__':main()
