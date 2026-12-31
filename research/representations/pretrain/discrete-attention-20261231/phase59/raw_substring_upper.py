"""Upper bound on any single raw substring predicate conditional categorical
readout, even allowing the optimal continuous (possibly zero) two-row law.
Use lower physical row wire fee and exact directed factor scores. Train only.
"""
from raw_substring_presence import masks
from raw_substring_stump import row,body,factors
from raw_lexical_odds import put,read_frames
from big_factor_log_intervals import bounded
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
from time import perf_counter
import json,sys,resource

def mle(mask,Y):
    n=mask.bit_count();R=Counter({n:n})
    for y in Y:
        a=(mask&y).bit_count()
        if a:R[a]-=a
    return R
def main(i,a,o):
    t=perf_counter();I,A=read_frames(i,a);S=sorted(set(A));Y=[sum(1<<i for i,a in enumerate(A)if a==s)for s in S];M=(1<<len(A))-1;Q=row(M,Y);base=factors(M,Y,Q)
    D={}
    for ch,k in enumerate(('source','query')):
        E,_=masks([r[k]for r in I])
        for m,b in E.items():
            key=(len(put(len(b)))+len(b),ch,b)
            if m not in D or key<D[m]:D[m]=key
    best=None;positive=0;n=0;uncertain=0
    for m,(c,ch,b) in D.items():
        if m==M or not m:continue
        fee=8*(2+c+2*(1+len(S))-len(body(('leaf',Q))))
        R=base.copy();R.subtract(mle(m,Y));R.subtract(mle(M^m,Y));R[2]-=fee
        l,u,_=bounded(R.items(),F(1,4));n+=1
        if best is None or u>best[1]:best=(l,u,c,m.bit_count())
        if l>0:positive+=1
        elif u>0:uncertain+=1
    R=dict(scope='absolute continuous likelihood upper for single binary substring predicate, minimum physical RSS1 wire',n=n,possible=positive+uncertain,positive_upper=positive,uncertain_upper=uncertain,max_upper_bits=float(best[1]),max_upper_interval_given_candidate=[float(best[0]),float(best[1])],seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(o).write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(*sys.argv[1:])
