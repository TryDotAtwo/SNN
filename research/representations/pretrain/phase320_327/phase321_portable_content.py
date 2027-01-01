"""Actual full LCT0 reset-boundary portable trained checkpoint and continuation.
No new source acquisition or held-out quality. The actual old RGT0 already
represents all observed source events; LCP latent/key/code state reset.
"""
import json,time,hashlib,resource,sys
from pathlib import Path
from latent_stack_checkpoint import Checkpoint,restore,snapshot
from global_ppm_suffix import Reader as GlobalReader
from jmr_online import Limits as OldLimits
from joint_latent_parse import Limits
from latent_stack_content import Model

def main(out):
 t=time.perf_counter();A=json.loads(Path('phase317_content_runtime.json').read_text());z=Path('phase316_content_birth_fit.proposal.private.bin').read_bytes();assert hashlib.sha256(z).hexdigest()==A['cp_sha256'];b=Path('phase312_global_suffix.trained.private.bin').read_bytes();J=json.loads(Path('phase312_global_suffix.json').read_text());assert hashlib.sha256(b).hexdigest()==J['trained_sha256'];M=Model.read(z);O=lambda:OldLimits(256<<20,2**22,2**63-1,90);L=lambda:Limits(100000000,20000000,90)
 X=Checkpoint.from_old(z,b,owner_certified=True,L=O());w=X.wire();assert X.size==len(w) and X.old_size()==len(b) and X.fields==A['fields'] and X.fields%M.reset==0
 R=restore(w,O(),L());G=GlobalReader.restore(b,O());n=0
 try:
  assert snapshot(R).wire()==w and R.old.law()==G.law();Q=R.law();assert min(Q)>0 and sum(Q)==1
  for mode in ('model_byte','stop','stop'):
   Q=R.law();assert min(Q)>0 and sum(Q)==1 and R.old.law()==G.law();y=max(range(256),key=lambda i:(Q[i],-i))if mode=='model_byte'else 256
   p=R.probability(y);q=G.probability(y);assert p==Q[y] and R.old.probability(y)==q and R.observe(y)==p and G.observe(y)==q;n+=1
  Z=snapshot(R);g=G.snapshot();assert Z.wire()==Checkpoint.from_old(z,g,owner_certified=True,L=O()).wire();Q=R.law();B=G.law();R.close();R=restore(Z.wire(),O(),L());assert snapshot(R).wire()==Z.wire() and R.law()==Q and R.old.law()==B
  p=Path(out+'.trained.private.bin');p.write_bytes(w);fee=8*X.incremental_bytes();q=[x-fee for x in A['actual_raw']]
  R0=dict(scope='actual full portable LCP trained reset-boundary model plus same RGT0 old state once; model-selected byte and explicit two STOP continuation, no new source/heldout',complete=True,initial_bytes=len(z),old_initial_bytes=len(M.old),trained_bytes=len(w),old_trained_bytes=len(b),trained_extra_bytes=X.incremental_bytes(),trained_extra_bits=fee,paid_snapshot_bits=q,old_state_parity=True,full_restored_row_parity=True,extra_mutable_state_at_reset=0,continuation_events=n,trained_sha256=hashlib.sha256(w).hexdigest(),seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(R0,indent=2));return R0
 finally:R.close();G.close()
if __name__=='__main__':print(json.dumps(main(sys.argv[1]),indent=2))
