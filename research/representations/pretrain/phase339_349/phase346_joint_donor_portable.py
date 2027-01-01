"""Physical root-detached local donor control, no extra state at reset.
Source exact phase339/341 chart, actual restored normal laws/active path.
"""
from pathlib import Path
from fractions import Fraction as F
import json,time,sys,resource,struct
from local_donor_joint_reader import Model,Reader
from jmr_online import Limits
from causal_completed_span import STOP
from phase315_content_source import read

def main(sec,cap,bits,work,out):
    t=time.monotonic();Q=json.loads(Path('phase345_link_detached_joint_bound.json').read_text());old=Path('phase338_shared_template_portable.initial.private.bin').read_bytes();s0=Path('phase338_shared_template_portable.trained.private.bin').read_bytes();M=Model(old,tuple(F(a,b)for a,b in Q['weights']));z=M.wire();assert Model.read(z).wire()==z;w=M.trained(s0);L=Limits(cap,bits,work,sec);R=Reader.restore(w,L);assert R.snapshot()==w;J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());Y=read(J['columns']['y']);n=0;active=False
    # First actual source span prefix after a reset; stop at first active
    # nonempty finite donor bank. Not heldout and not a score selection.
    for (y,) in struct.iter_unpack('<H',Y):
        q=R.probability(y);assert R.observe(y)==q;n+=1
        if all(t.root.count for t in R.T) and not R.par:
            A=R.law();assert min(A)>0 and sum(A)==1;y=max(range(257),key=lambda j:A[j]);assert R.probability(y)==A[y]and R.observe(y)==A[y];active=True;break
    assert active
    # Finish actual pair via explicit STOP(s), then independent full law.
    while R.P.fields%2 or R.par or R.last is not None:
        A=R.law();assert R.probability(STOP)==A[STOP]and R.observe(STOP)==A[STOP]
    s=R.snapshot();R2=Reader.restore(s,L);assert R2.law()==R.law();Path(out+'.initial.private.bin').write_bytes(z);Path(out+'.trained.private.bin').write_bytes(w);d=len(z)-len(old);f=len(w)-len(s0);a,b=Q['raw_bits'];B=dict(scope='actual same complete trained old snapshot, physical joint rooted/detached control, exact local active restored law; no extra persistent state at pair reset, no heldout or full source online replay',initial_bytes=len(z),old_initial_bytes=len(old),trained_bytes=len(w),old_trained_bytes=len(s0),raw_bits=[a,b],paid_initial=[a-8*d,b-8*d],paid_trained=[a-8*f,b-8*f],active_prefix_events=n,active_full_law_and_reset_restore=True,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limits=L.receipt());Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
