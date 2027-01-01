"""Portable actual trained natural evidence state and free-byte/STOP runtime check.
Uses the already independently verified old trained PPM/role state; no
new training/heldout data. Selected free continuation is execution
control only, not quality benchmark.
"""
from pathlib import Path
import json,time,sys,resource
from fractions import Fraction as F
from causal_evidence_training import FixedModel
from causal_evidence_checkpoint import Checkpoint
from jmr_online import Limits,STOP
def run(sec):
 t=time.perf_counter();p=Path('phase299_natural_previous_observed_evidence.private.bin').read_bytes();old=Path('phase202_natural_input_trained.private.bin').read_bytes();M=FixedModel.read(p);C=Checkpoint.from_old(p,old,M.machine.initial,mode=0,owner_certified=True);w=C.wire();X=Checkpoint.read(w);assert X==C and X.wire()==w
 L=Limits(512*1024**2,2**22,sys.maxsize,sec);R=X.reader(L);assert X.fields==1122 and R.snapshot()==M.machine.initial
 law=R.law();assert len(law)==257 and sum(law)==1 and min(law)>0
 y=max(range(256),key=lambda a:law[a]);a=R.probability(y);assert a==law[y] and R.observe(y)==a
 b=R.probability(STOP);assert b>0 and R.observe(STOP)==b and R.snapshot()==M.machine.initial
 Path('phase300_natural_fixed_checkpoint.private.bin').write_bytes(w)
 return dict(scope='actual complete 1122-field natural trained portable ECI1 fixed context continuation, prior old states exact and same immutable source, free model-chosen byte+STOP execution only; not independent quality',initial_bytes=len(p),trained_checkpoint_bytes=len(w),old_trained_checkpoint_bytes=len(old),incremental_state_bytes=len(w)-len(old),fields=X.fields,canonical_restore=True,whole_row_normalized=True,free_byte_stop_events=2,exact_prediction_observation_parity=True,reset_state_parity=True,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]));Path('phase300_natural_fixed_checkpoint.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
