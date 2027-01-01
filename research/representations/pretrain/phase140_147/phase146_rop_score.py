"""Independent actual decoded ROP1 full likelihood on frozen source.
Original DGR set mass and FNG tape borrowed; exact nested BOP corrections.
Private actual per-event rate IDs enable subsequent new-baseline learning.
"""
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
from remote_odds_native import score_rop
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','mass','tape','proposal','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit))
 raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();J=json.loads(Path(a.proposal).with_suffix('.json').read_text());cp=Path(str(a.proposal)+'.proposal.private.bin').read_bytes()
 if J['source']!=I or J['cp']['sha256']!=sha(cp)or J['cp']['bytes']!=len(cp):raise ValueError('actual verified source proposal')
 W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');L=Limits(a.as_limit,len(raw)+1,len(raw)+1,a.as_limit//8,8*a.as_limit,W)
 with MassPacket(a.mass,a.partition,old,raw,O)as M,FrozenPublicTape(a.tape,old,raw,O,W)as T:
  A=score_rop(a.lib,cp,M,T,L,memory=a.as_limit,other_named_bytes=0,seconds=a.seconds-(perf_counter()-T0),bits=J['bits'],physical_limit=a.as_limit,physical=phys,output_ids=True)
  A.require_complete();A.bind(cp,raw,O);Z=A.receipt['result'];P=J['best']
  if Z['raw_lo']<P['raw_lower_ticks']or Z['raw_hi']>P['raw_upper_ticks']or Z['fee']!=P['fee_ticks']or Z['cp_bytes']!=P['cp_bytes']or A.receipt['native']['active']!=P['active_calls']:raise ValueError('actual independent full score outside certified moments')
  q=atomic_bytes(str(a.out)+'.ids.private.bin',memoryview(A.ids).cast('B'))
 ret=dict(source=I,old_dgr_sha256=sha(old),cp_sha256=sha(cp),cp_bytes=len(cp),bits=J['bits'],result=A.receipt,rate_ids=q,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(ret,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in ret.items()if k!='rate_ids'},sort_keys=True),flush=True)
if __name__=='__main__':main()
