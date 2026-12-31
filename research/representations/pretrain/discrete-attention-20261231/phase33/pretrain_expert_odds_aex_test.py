"""One frozen-wire manufactured prefix differential; no corpus."""
from pathlib import Path
import hashlib,json,time,struct
from expert_aex import Decoder
from expert_mixture_deploy import Decoder as Exact
FILES=('warpeace_experts_direct_full.bin','warpeace_experts_global_full.bin','warpeace_expert_global_refined_full.bin')
# Deterministic synthetic raw stream, repeated contexts and varied byte IDs.
RAW=bytes(i%7 for i in range(96))+bytes([32])*64+bytes(range(32))
def check(path):
    cp=Path(path).read_bytes()
    t=time.perf_counter();A=Exact(cp);tc0=time.perf_counter()-t
    t=time.perf_counter();B=Decoder(cp,p=64);tc1=time.perf_counter()-t
    choices=[];D={};s0=s1=0.
    CHECK={0,len(RAW)//3,2*len(RAW)//3,len(RAW)-1}
    for i,y in enumerate(RAW):
        t=time.perf_counter();v,d=A.exact();k=max(range(256),key=v.__getitem__);A.observe(y);s0+=time.perf_counter()-t
        choices.append(k)
        if i in CHECK:D[i]=v,d
    for i,y in enumerate(RAW):
        t=time.perf_counter();k=B.greedy();s1+=time.perf_counter()-t
        assert k==choices[i]
        if i in CHECK:
            v,d=B.exact();w,e=D[i];assert sum(v)==d and all(a*e==b*d for a,b in zip(v,w))
        t=time.perf_counter();B.observe(y);s1+=time.perf_counter()-t
    # Both step methods observe their own same next exact greedy symbol.
    assert A.step()==B.step()
    L=B.ledger();m=A.maxbits
    A.reset();B.reset();v,d=A.exact();w,e=B.exact();assert all(a*e==b*d for a,b in zip(v,w))
    return {'file':path,'bytes':len(cp),'sha256':hashlib.sha256(cp).hexdigest(),
            'experts':len(B.E),'states':B.K,'synthetic_bytes':len(RAW),
            'exact_greedy_checks':len(RAW)+1,'full_law_checks':len(CHECK)+1,
            'old_max_projective_integer_bits':m,'new_ledger':L,
            'old_compile_seconds':tc0,'new_compile_seconds':tc1,
            'old_greedy_observe_seconds':s0,'new_greedy_observe_seconds':s1,
            'scope':'CP/source only; one manufactured byte stream; exact law probe cost excluded from greedy timing; no natural/holdout/GPU'}
if __name__=='__main__':print(json.dumps([check(p)for p in FILES],sort_keys=True))
