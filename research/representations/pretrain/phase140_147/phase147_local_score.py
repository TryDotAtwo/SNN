"""Independent decoded exact local-only controls: same DGR set mass/public
tape, same nested BOP, no remote-dependent rates, full physical code fee."""
import argparse,json,math,resource
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from broad_mass_packet import MassPacket
from phase134_public_tape import FrozenPublicTape
from latent_role_program import Limits
from predictive_state_operations import Work
from pst_structured_memory_fit import Physical
from remote_odds_model import RemoteOdds
from remote_odds_native import score_rop
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','mass','tape','proposal','remote-score','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit))
 raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();J=json.loads(Path(a.proposal).with_suffix('.json').read_text());R=json.loads(Path(a.remote_score).with_suffix('.json').read_text())
 if J['source']!=I or R['source']!=I or J['remote_sha256']!=R['cp_sha256']or R['old_dgr_sha256']!=sha(old)or not R['result']['complete']:raise ValueError('actual same independent complete root comparison')
 W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');L=Limits(a.as_limit,len(raw)+1,len(raw)+1,a.as_limit//8,8*a.as_limit,W);out={}
 with MassPacket(a.mass,a.partition,old,raw,O)as M,FrozenPublicTape(a.tape,old,raw,O,W)as T:
  for k,n in [('0','global'),('1','matched')]:
   P=J['best'][k];cp=Path(str(a.proposal)+'.'+n+'.proposal.private.bin').read_bytes();D=RemoteOdds.read(cp)
   if P['cp']['sha256']!=sha(cp)or P['cp']['bytes']!=len(cp)or sha(D.old)!=J['old_bop_sha256']or any(r is not None and (len(set(r.rates[:3]))!=1 or len(set(r.rates[3:]))!=1)for r in D.R):raise ValueError('actual complete local only CP')
   A=score_rop(a.lib,cp,M,T,L,memory=a.as_limit,other_named_bytes=0,seconds=a.seconds-(perf_counter()-T0),bits=J['bits'],physical_limit=a.as_limit,physical=phys,output_ids=False);A.require_complete();Z=A.receipt['result'];p=P['score']
   if Z['raw_lo']<p['raw_lower_ticks']or Z['raw_hi']>p['raw_upper_ticks']or Z['fee']!=p['fee_ticks']or A.receipt['native']['active']!=p['active_calls']:raise ValueError('actual independent local score outside moments')
   out[n]=A.receipt
 ret=dict(source=I,old_dgr_sha256=sha(old),remote_cp_sha256=R['cp_sha256'],bits=J['bits'],result=out,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='same actual full TRAIN source, finite reoptimized local-only controls, native decoded score; no heldout or local family exclusion')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(ret,indent=2)+'\n').encode());print(json.dumps(ret,sort_keys=True),flush=True)
if __name__=='__main__':main()
