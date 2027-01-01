"""Actual single decoded clock operation finite source score, chosen by phase371.
Same positive old reserve/full old direct target mass; no all-clock claim.
"""
from pathlib import Path
from fractions import Fraction as F
import json,hashlib,time,sys,resource
from phase371_clock_fast_source import source,events_fast
from learned_causal_clock import Model,Clock,Score
from learned_causal_clock_fast import point
from portable_predictive_instrument import Limits as ALimits
from predictive_state_operations import Work,Refused as WRefused
from joint_latent_parse import Refused

def main(sec,cells,work,limbs,out):
    t=time.monotonic();O,Y,I,V,A,M,old=source(sec);Z=json.loads(Path('phase371_clock_fast_source.json').read_text());cp=Path('phase371_clock_fast_source.proposal.private.bin').read_bytes();assert Z['complete'] and Z['best']['derivative_ticks'][0]>0 and hashlib.sha256(cp).hexdigest()==Z['best']['cp_sha256'];D=Model.read(cp);assert D.old==old and D.wire()==cp
    W=Work(work,cells,sec);L=ALimits(limbs,250000000,250000000,24,W);types=tuple(range(2*len(O.S.pre)*len(O.S.post)*2));score=Score.from_LDP(M);lo=hi=0;n=changed=0;reason=None;active=hit=0
    try:
        for B,Q,R,j in events_fast(O,Y,I,V,A):
            (a,b),T=point(B,Q,R,types,O.old.rates,score,Clock(),D.clock,L,owner_certified=True);assert 0<a<=b;lo+=L.log(a)[0];hi+=L.log(b)[1];changed+=bool(a!=1 or b!=1);active+=sum(bool(x[1][0])for x in T);hit+=sum(bool(x[0][0])for x in T);n+=1
            if n%10000==0:print('complete',n,'seconds',round(time.monotonic()-t,2),flush=True)
    except(Refused,WRefused,MemoryError,TimeoutError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
    complete=n==O.N and reason is None;S=1<<24;fee=8*(len(cp)-len(old));R=dict(scope='actual selected decoded whole source additive clock edit, no other finite points, held-in only',complete=complete,events=n,expected=O.N,reason=reason,cp_bytes=len(cp),old_bytes=len(old),fee_bits=fee,old_active=active,old_hits=hit,changed_target_ratios=changed,raw_bits=[lo/S,hi/S]if complete else None,paid_bits=[lo/S-fee,hi/S-fee]if complete else None,named_work=W.n,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(R,indent=2));return R
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
