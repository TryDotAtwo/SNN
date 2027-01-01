"""Independent native full decoded confidence and no-confidence controls
on actual TRAIN ROP source. Same complete parent schedule and original
set mass; no repeated old probability or address observer."""
import argparse,json,math,resource
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from broad_mass_packet import MassPacket
from phase134_public_tape import FrozenPublicTape
from frozen_remote_provider import Provider
from latent_role_program import Limits
from predictive_state_operations import Work
from pst_structured_memory_fit import Physical
from confidence_odds import Model
from confidence_threshold_native import score_rcp
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','mass','tape','provider','old-proposal','old-score','proposal','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit))
 raw,O,I=meta_source(a.raw,a.meta);dgr=Path(a.base).read_bytes();old=Path(str(a.old_proposal)+'.proposal.private.bin').read_bytes();J=json.loads(Path(a.proposal).with_suffix('.json').read_text());K=json.loads(Path(a.old_score).with_suffix('.json').read_text());N=len(raw);bits=J['bits']
 if J['source']!=I or K['source']!=I or J['old_rop_sha256']!=sha(old)or K['cp_sha256']!=sha(old)or K['old_dgr_sha256']!=sha(dgr)or not K['result']['complete']:raise ValueError('actual same verified accepted old source')
 W=Work(math.inf,math.inf,a.seconds);P=Physical(a.as_limit,'as');L=Limits(a.as_limit,N+1,N+1,a.as_limit//8,8*a.as_limit,W);out={}
 with MassPacket(a.mass,a.partition,dgr,raw,O)as G,FrozenPublicTape(a.tape,dgr,raw,O,W)as T,Provider(a.provider,old,raw,O,a.old_score)as H:
  for name in ('no_confidence','confidence'):
   if name not in J['best']:continue
   q=J['best'][name];cp=Path(str(a.proposal)+'.'+name+'.proposal.private.bin').read_bytes();M=Model.read(cp)
   if q['cp']['sha256']!=sha(cp)or q['cp']['bytes']!=len(cp)or M.old!=old or name=='no_confidence'and M.Q.cells!=1:raise ValueError('actual same decoded source classifier/CP')
   R=score_rcp(a.lib,cp,G,T,H,L,memory=a.as_limit,other_named_bytes=0,seconds=a.seconds-(perf_counter()-T0),bits=bits,physical_limit=a.as_limit,physical=P)
   if not R['complete']:raise ValueError(('actual complete native control',name,R['failure']))
   s=R['result'];v=q['score']
   if s['raw_lo']<v['raw_lower_ticks']or s['raw_hi']>v['raw_upper_ticks']or s['fee']!=v['fee_ticks']or s['cp_bytes']!=v['cp_bytes']:raise ValueError('actual independent score outside directed source moment bounds')
   out[name]=R
 ret=dict(source=I,old_rop_sha256=sha(old),bits=bits,complete=set(out)=={'no_confidence','confidence'},result=out,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='actual decoded full confidence and no-confidence source controls on same strongest ROP, no heldout/test')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(ret,indent=2)+'\n').encode());print(json.dumps(ret,sort_keys=True),flush=True)
if __name__=='__main__':main()
