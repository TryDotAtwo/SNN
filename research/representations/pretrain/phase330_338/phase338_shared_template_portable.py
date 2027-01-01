"""Actual complete shared-old portable snapshot, source point already
certified by phase336/337. Independent restored exact prefix law checks.
"""
from pathlib import Path
from fractions import Fraction as F
import json,time,sys,resource
from shared_template_span_reader import Model,Reader
from jmr_online import Limits
from causal_completed_span import STOP

def main(sec,cap,bits,work,out):
    t=time.monotonic();P=json.loads(Path('phase337_shared_template_span_fit.json').read_text())['rows'][0];old=Path('phase312_global_suffix.initial.private.bin').read_bytes();s0=Path('phase312_global_suffix.trained.private.bin').read_bytes();M=Model(old,F(P['lambda_num'],P['lambda_den']));cp=M.wire();assert Model.read(cp).wire()==cp;w=M.trained(s0);L=Limits(cap,bits,work,sec);R=Reader.restore(w,L);assert R.snapshot()==w
    # Choose actual model-driven byte, verify full next law and exact
    # all-path complete word projection at explicit stopped span.
    Q=R.law();y=max(range(256),key=lambda y:Q[y]);assert R.probability(y)==Q[y] and R.observe(y)==Q[y];p=R.par;F0=R.F;G=R.E
    Q=R.law();assert R.probability(STOP)==Q[STOP];assert F0.mass(p+(STOP,))==G.mass(bytes(p),0);assert R.observe(STOP)==Q[STOP];Q=R.law();assert R.probability(STOP)==Q[STOP] and R.observe(STOP)==Q[STOP];b=R.snapshot();R2=Reader.restore(b,L);assert R2.law()==R.law()
    Path(out+'.initial.private.bin').write_bytes(cp);Path(out+'.trained.private.bin').write_bytes(w);d=len(cp)-len(old);q=len(w)-len(s0);a,h=P['raw_bits'];B=dict(scope='actual same old complete trained snapshot, exact independently restored proper prefix law and all-path STOP mass; separate initial/full tariffs, no new persistent learned state or heldout',initial_bytes=len(cp),old_initial_bytes=len(old),trained_bytes=len(w),old_trained_bytes=len(s0),raw_bits=[a,h],paid_initial=[a-8*d,h-8*d],paid_trained=[a-8*q,h-8*q],complete_prefix_stop_parity=True,restored_chosen_byte_two_stops_full_law=True,source_full_online_not_replayed=True,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limits=L.receipt());Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
