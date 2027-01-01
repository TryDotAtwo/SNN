"""One reusable actual aligned natural TRAIN target-only directed inverse ledger.
Private source symbol and R32 endpoint columns; no held-out access.
"""
from pathlib import Path
import hashlib,json,struct,time,resource,sys
from fractions import Fraction as F
from natural_raw_graph_admission_driver import source
from raw_graph_old_mass import masses
from raw_graph_rate_panel import endpoint

def main(out):
    start=time.perf_counter();A,pbi,rli,b=source();old=Path('phase299_natural_previous_observed_evidence.private.bin').read_bytes();N=b['events'];S=bytearray();P=bytearray();stats={}
    for i,j,Q in masses(A,old,pbi,rli,owner_certified=True,stats=stats):
        for y,(a,c) in zip((*A[i][j],256),Q,strict=True):
            S.extend(struct.pack('<H',y));P.extend(struct.pack('<QqQq',*endpoint(c.denominator,c.numerator,False),*endpoint(a.denominator,a.numerator,True)))
    assert len(S)==2*N and len(P)==32*N and stats['ambiguous_old_states']==0
    R=dict(scope='actual complete natural TRAIN target-only inverse old probability bounds; private columns, no input replay or new source',binding=dict(b,old_sha256=hashlib.sha256(old).hexdigest()),events=N,old_state=stats,seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,columns={})
    for label,z in [('y',S),('inverse',P)]:
        p=Path(out+'.'+label+'.private.bin');p.write_bytes(z);R['columns'][label]=dict(path=str(p),bytes=len(z),sha256=hashlib.sha256(z).hexdigest())
    Path(out+'.private.json').write_text(json.dumps(R,indent=2));return R
if __name__=='__main__':print(json.dumps(main(sys.argv[1]),indent=2))
