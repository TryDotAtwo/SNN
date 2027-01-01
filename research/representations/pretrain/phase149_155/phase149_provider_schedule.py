"""One actual no-probability decoded ROP training provider schedule.
Independent prior rate parity on every byte. Never reads test."""
import argparse,json,math,resource,hashlib,mmap,os
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from phase134_public_tape import FrozenPublicTape
from latent_role_program import Limits
from predictive_state_operations import Work
from pst_structured_memory_fit import Physical
from remote_odds_model import RemoteOdds
from remote_odds_native import Result,rate_bank
from confidence_provider_native import provider_schedule
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','tape','proposal','score','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit))
 raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();cp=Path(str(a.proposal)+'.proposal.private.bin').read_bytes();J=json.loads(Path(a.score).with_suffix('.json').read_text());M=RemoteOdds.read(cp);N=len(raw);R=J['result'];w=R['native']['id_width'];q=J['rate_ids']
 if J['source']!=I or J['old_dgr_sha256']!=sha(old)or J['cp_sha256']!=sha(cp)or J['cp_bytes']!=len(cp)or not R['complete']or q['bytes']!=w*N or w not in(1,2,4):raise ValueError('actual same complete accepted source score')
 W=Work(math.inf,math.inf,a.seconds);P=Physical(a.as_limit,'as');L=Limits(a.as_limit,N+1,N+1,a.as_limit//8,8*a.as_limit,W)
 with FrozenPublicTape(a.tape,old,raw,O,W)as T,open(str(a.score)+'.ids.private.bin','rb')as f:
  if os.fstat(f.fileno()).st_size!=q['bytes']or hashlib.file_digest(f,'sha256').hexdigest()!=q['sha256']:raise ValueError('actual immutable source rate ID packet')
  with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)as z:
   ids=memoryview(z).cast({1:'B',2:'H',4:'I'}[w]).toreadonly()
   try:
    E=Result(R,ids,rate_bank(M),cp,raw,O)
    A=provider_schedule(a.lib,cp,T,L,memory=a.as_limit,other_named_bytes=0,seconds=a.seconds-(perf_counter()-T0),physical_limit=a.as_limit,physical=P,expected=E);A.require_complete();A.bind(cp,raw,O)
    if A.receipt['native']['nonneutral']!=R['native']['active']:raise ValueError('actual independent nonneutral parity')
    h=atomic_bytes(str(a.out)+'.parents.private.bin',memoryview(A.remote).cast('B'))
   finally:ids.release()
 ret=dict(source=I,cp_sha256=sha(cp),cp_bytes=len(cp),prior_rate_ids_sha256=q['sha256'],result=A.receipt,parents=h,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='actual full causal source parent ID packet, prior rate parity; no probability query, no test')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(ret,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in ret.items()if k not in('parents','prior_rate_ids_sha256')},sort_keys=True),flush=True)
if __name__=='__main__':main()
