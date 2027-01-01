"""Actual decoded BRC1 finite source candidate bank, one shared q/tape pass."""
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
 for k in ('raw','meta','base','partition','mass','tape','simple','context','incumbent-receipt','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');J=json.loads(Path(a.incumbent_receipt).read_text());F0=json.loads(Path(a.simple).with_suffix('.json').read_text());F1=json.loads(Path(a.context).with_suffix('.json').read_text())
 if J['source']!=I or J['old_cp_sha256']!=sha(old)or any(x['source']!=I or x['old_sha256']!=sha(old)for x in (F0,F1)):raise ValueError('actual same source broad CP offers')
 cps=[];tags=[]
 for j in F0['physical_modes']:
  z=Path(str(a.simple)+f".mode{j['mode']}.proposal.private.bin").read_bytes()
  if len(z)!=j['cp_bytes']or sha(z)!=j['cp_sha256']:raise ValueError('actual source fitted simple CP')
  cps.append(z);tags.append(dict(candidate='simple',mode=j['mode'],sha256=sha(z)))
 for j in F1['outcomes']:
  if 'cp_sha256' not in j:continue
  z=Path(str(a.context)+'.'+j['route']+'.proposal.private.bin').read_bytes()
  if len(z)!=j['cp_bytes']or sha(z)!=j['cp_sha256']:raise ValueError('actual source fitted context CP')
  M=BroadBinary.read(z)
  for mode in (0,1,2):
   c=M.with_mode(mode).wire();cps.append(c);tags.append(dict(candidate=j['route'],mode=mode,sha256=sha(c)))
 with MassPacket(a.mass,a.partition,old,raw,O)as packet:
  with FrozenPublicTape(a.tape,old,raw,O,W)as tape:
   head=a.as_limit-phys.extent();L=Limits(max(1,len(raw)),max(1,len(raw)),max(1,len(raw)),max(2,len(raw)),max(1,head*8//max(1,len(cps))),W)
   R=score_brc(a.lib,cps,packet,L,memory=a.as_limit,other_named_bytes=0,seconds=a.seconds-(perf_counter()-T0),bits=packet.bits,physical_limit=a.as_limit,physical=phys,public_tape=tape)
   if R['complete']:
    for q,x in zip(tags,R['scores']):x.update(**q)
   Z=dict(source=I,old_sha256=sha(old),bits=packet.bits,incumbent_lower_ticks=J['verified']['paid_lower'],incumbent_upper_ticks=J['verified']['paid_upper'],candidate_bank=tags,score=R,scope='actual decoded BRC1 source chain and natural suffix policy bank, same frozen old q packet, all full/detached/hard controls; no accepted gain absent complete score and stronger public odds, no heldout',full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(Z,indent=2)+'\n').encode());print(json.dumps(Z,sort_keys=True),flush=True)
if __name__=='__main__':main()
