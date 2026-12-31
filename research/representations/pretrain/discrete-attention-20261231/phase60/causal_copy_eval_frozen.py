"""Evaluate one frozen CIC1 vs identical CTQ1, fixed external prefix length.
No selection/fit on heldout. Native interval and direct log bounds.
"""
from pathlib import Path
from fractions import Fraction as F
from raw_lexical_odds import get,put
from big_factor_log_intervals import mantissa_bounds
from ctw_quant_eval_frozen import frozen_eval
from time import perf_counter
import hashlib,json,subprocess,sys,resource
def main(raw,rawsha,n,base,base_sha,copy,copy_sha,out,seconds):
    t=perf_counter();B=Path(base).read_bytes();C=Path(copy).read_bytes()
    assert hashlib.sha256(B).hexdigest()==base_sha and hashlib.sha256(C).hexdigest()==copy_sha
    assert C[:4]==b'CIC1';l,p=get(C,4);assert C[p:p+l]==B;p+=l;K,p=get(C,p);a,p=get(C,p);b,p=get(C,p)
    assert p==len(C)and C==b'CIC1'+put(len(B))+B+put(K)+put(a)+put(b)
    baseR=frozen_eval(raw,rawsha,int(n),('CTQ1',base,base_sha),(),out+'_base')
    e=Path(out+'_base.events').read_bytes()[:48];assert e[16:48].hex()==base_sha
    remaining=max(0,float(seconds)-(perf_counter()-t))
    r=subprocess.check_output(['./causal_interval_copy','--frozen',raw,out+'_base.events',str(K),str(a),str(b),str(remaining)],text=True)
    R=json.loads(r);q=1<<32;fee=8*(len(C)-len(B));lo=F(mantissa_bounds(R['lo_m'],32)[0],q)+R['lo_e'];hi=F(mantissa_bounds(R['hi_m'],32)[1],q)+R['hi_e']
    U=baseR['base']['raw_loss_ticks'];p=baseR['base']['tick_bits'];B0=(F(U[0],1<<p),F(U[1],1<<p));Z=(B0[0]-hi,B0[1]-lo)
    H=dict(scope='frozen contiguous unseen suffix as separate BOS, exact causal prefix likelihood, not STOP or online timing',raw_sha256=rawsha,raw_bytes=int(n),base_sha256=base_sha,copy_sha256=copy_sha,base_bytes=len(B),copy_bytes=len(C),K=K,gate=[a,b],raw_gain=[str(lo),str(hi)],paid_gain=[str(lo-fee),str(hi-fee)],paid_gain_display=[float(lo-fee),float(hi-fee)],base_NLL_display=list(map(float,B0)),copy_NLL_display=list(map(float,Z)),base_times=baseR['times'],copy_native=R,total_seconds=perf_counter()-t,peak_child_RSS_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    Path(out+'.json').write_text(json.dumps(H,indent=2));print(json.dumps(H))
if __name__=='__main__':main(*sys.argv[1:])
