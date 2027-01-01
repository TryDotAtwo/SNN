"""One actual matched source-only runtime parity control, same complete
RCP1 state and shortest TRAIN source field as prior reference; no heldout
reuse, no quality/speedup generalization or GPU inference claim.
"""
from recovered_online_role_reader import Online as Reference
from hgm_primitive_rcr_adapter import Online as Pooled
from recovered_source_base import fields
from joint_latent_parse import Limits
from pathlib import Path
from fractions import Fraction as F
import time,json,resource,sys

def main(cells):
 Z=Path('phase394_portable_role_checkpoint.private.bin').read_bytes();w=min((a for a,b in fields()),key=len);t0=time.monotonic();A=Reference.read(Z);ta=time.monotonic();X=tuple(A.observe(y)for y in (*w,256));Q=A.law();t1=time.monotonic();L=Limits(sys.maxsize,cells,180);t2=time.monotonic();B=Pooled.read(Z,L,owner_certified=True);tb=time.monotonic();Y=tuple(B.observe(y)for y in (*w,256));R=B.law();t3=time.monotonic();assert X==Y and Q==R and sum(R)==1;receipt=B.receipt();B.close();out=dict(scope='actual matched one TRAIN 79-byte source field + STOP, same trained RCP1, exact observed target probability every byte and full next-query law; one CPU control, no statistical speed/general GPU claim',raw_bytes=len(w),observed_symbols=len(X),exact_per_symbol_parity=True,exact_next_row_parity=True,reference_build_s=ta-t0,reference_observe_and_next_law_s=t1-ta,reference_total_s=t1-t0,pooled_build_s=tb-t2,pooled_observe_and_next_law_s=t3-tb,pooled_total_s=t3-t2,receipt=receipt,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase399_rcr_adapter_check.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main(int(sys.argv[1]))
