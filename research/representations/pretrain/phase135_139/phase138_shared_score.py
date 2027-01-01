"""Actual decoded shared BRC1 law and matched controls on entire TRAIN."""
import argparse,json,math,resource
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from broad_mass_packet import MassPacket
from phase134_public_tape import FrozenPublicTape
from broad_role_transport import BroadBinary
from broad_channel_native import score_brc
from latent_role_program import Limits
from predictive_state_operations import Work
from pst_structured_memory_fit import Physical
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','mass','tape','proposal','incumbent-receipt','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');J=json.loads(Path(a.incumbent_receipt).read_text());P=json.loads(Path(a.proposal).with_suffix('.json').read_text());cp=Path(str(a.proposal)+'.proposal.private.bin').read_bytes()
 if J['source']!=I or J['old_cp_sha256']!=sha(old)or P['source']!=I or P['old_sha256']!=sha(old)or P['cp_sha256']!=sha(cp)or P['cp_bytes']!=len(cp):raise ValueError('actual source shared BRC CP')
 M=BroadBinary.read(cp);cps=tuple(M.with_mode(i).wire()for i in (0,1,2));tags=tuple(sha(c)for c in cps)
 with MassPacket(a.mass,a.partition,old,raw,O)as packet:
  with FrozenPublicTape(a.tape,old,raw,O,W)as tape:
   head=a.as_limit-phys.extent();L=Limits(max(1,len(raw)),max(1,len(raw)),max(1,len(raw)),max(2,len(raw)),max(1,head*8//len(cps)),W)
   R=score_brc(a.lib,cps,packet,L,memory=a.as_limit,other_named_bytes=0,seconds=a.seconds-(perf_counter()-T0),bits=packet.bits,physical_limit=a.as_limit,physical=phys,public_tape=tape)
   if R['complete']:
    for h,x in zip(tags,R['scores']):x['cp_sha256']=h
    if R['scores'][0]['raw_lo'] is None or R['scores'][0]['raw_lo']<P['neutral_jensen_lower_ticks']:raise ArithmeticError('actual full proper source law violates certified neutral Jensen lower')
   Z=dict(source=I,old_sha256=sha(old),bits=packet.bits,incumbent_lower_ticks=J['verified']['paid_lower'],incumbent_upper_ticks=J['verified']['paid_upper'],proposal_sha256=sha(cp),proposal_neutral_jensen_lower_ticks=P['neutral_jensen_lower_ticks'],proposal_paid_lower_ticks=P['neutral_jensen_paid_lower_ticks'],score=R,scope='actual decoded shared BRC leaf-ID policy, full/detached/hard controls on same frozen q; stronger ordinary public odds and independent heldout unresolved',full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(Z,indent=2)+'\n').encode());print(json.dumps(Z,sort_keys=True),flush=True)
if __name__=='__main__':main()
