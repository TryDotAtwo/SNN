"""Matched sparse exact readout comparator on the same manufactured prefix."""
from pathlib import Path
import hashlib,json,time
from expert_aex import ExactNative
from expert_mixture_deploy import Decoder as Original
from expert_aex_test import FILES,RAW
def check(path):
    cp=Path(path).read_bytes();t=time.perf_counter();N=ExactNative(cp);tc=time.perf_counter()-t;O=Original(cp)
    sec=0.;checks=0;CHECK={0,len(RAW)//3,2*len(RAW)//3,len(RAW)-1}
    for i,y in enumerate(RAW):
        t=time.perf_counter();k=N.greedy();sec+=time.perf_counter()-t
        if i in CHECK:
            a,b=N.exact();c,d=O.exact();assert all(x*d==z*b for x,z in zip(a,c))
            assert k==max(range(256),key=c.__getitem__);checks+=1
        t=time.perf_counter();N.observe(y);sec+=time.perf_counter()-t
        O.observe(y)
        assert N.W==O.W
    t=time.perf_counter();k=N.step();sec+=time.perf_counter()-t
    assert k==O.step() and N.W==O.W
    return {'file':path,'sha256':hashlib.sha256(cp).hexdigest(),
            'exact_projective_state_equal_after_each':len(RAW)+1,'native_vector_checks':checks,
            'candidate_cells':N.candidate_cells,'max_projective_bits':N.maxbits,
            'compile_seconds':tc,'greedy_observe_seconds':sec,
            'scope':'same manufactured192B, matched exact sparse three-coefficient comparator; no real data'}
if __name__=='__main__':print(json.dumps([check(p)for p in FILES],sort_keys=True))
