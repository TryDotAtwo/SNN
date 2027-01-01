"""One actual complete old-law set mass packet for learned broad channel.
No duplicate old target probability output, no dense alphabet-row export.
"""
import argparse,json,resource,math
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from dgr_selected_ledger import Schedule,Query,export
from pst_structured_memory_fit import Physical
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));phys=Physical(a.as_limit,'as');raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();out=Path(a.out);J=json.loads(Path(a.partition).with_suffix('.json').read_text());b=Path(str(a.partition)+'.mask.private.bin').read_bytes()
 if J['source']!=I or J['old_sha256']!=sha(old)or len(b)!=32 or sha(b)!=J['private_mask']['sha256']:raise ValueError('actual same source-derived partition')
 mask=int.from_bytes(b,'little')
 if not 0<mask<(1<<256)-1:raise ValueError('actual nontrivial broad partition')
 N=len(raw);t=perf_counter();S=Schedule(raw,O,(Query((mask,),(),True),),((0,N,0),),a.as_limit-phys.extent(),a.seconds-(perf_counter()-T0),physical=phys,physical_limit=a.as_limit);prep=perf_counter()-t
 Z=export(a.lib,old,raw,O,S,a.as_limit-phys.extent(),a.seconds-(perf_counter()-T0),full_targets=False,selected_targets=False,physical=phys,physical_limit=a.as_limit);Z.require_complete()
 try:
  if Z.queries_done!=N or Z.events_done!=N or Z.selected_rows or Z.target_rows!=N or Z.full_requested or Z.nbytes or Z.receipt['valid_full_target_bytes']!=0:raise AssertionError('actual set probability extent without repeated target export')
  v=Z.queries
  if len(v)!=32*N:raise AssertionError('actual complete directed set R32 packet')
  P=atomic_bytes(str(out)+'.mass.private.bin',v);v.release();receipt=Z.receipt
 finally:Z.close()
 R=dict(complete=True,source=I,old_sha256=sha(old),partition_sha256=J['private_mask']['sha256'],bits=J['bits'],query_events=N,query_docs=len(O)-1,mass=P,native=receipt,prepare_seconds=prep,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='actual complete OLD DGR uniform source-born set mass, no duplicate old target packet or full alphabet rows')
 atomic_bytes(out.with_suffix('.json'),(json.dumps(R,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in R.items()if k not in('mass','native','partition_sha256')},sort_keys=True),flush=True)
if __name__=='__main__':main()
