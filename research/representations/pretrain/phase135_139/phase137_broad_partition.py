"""Actual source-born full-alphabet latent partition proposal."""
import argparse,json,math,resource
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from predictive_state_operations import Work
from pst_structured_memory_fit import Physical
from broad_source_partition import learn
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--bits',type=int,required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');out=Path(a.out)
 mask,wire,R=learn(raw,O,W,a.bits,phys)
 if not 0<mask<(1<<256)-1:raise ValueError('actual nontrivial full alphabet code')
 P=atomic_bytes(str(out)+'.mask.private.bin',mask.to_bytes(32,'little'))
 Z=dict(source=I,old_sha256=sha(old),bits=a.bits,partition=R,private_mask=P,physical_mask_bits=256,named_work=W.n,peak_named_records=W.peak,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(out.with_suffix('.json'),(json.dumps(Z,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in Z.items()if k!='private_mask'},sort_keys=True),flush=True)
if __name__=='__main__':main()
