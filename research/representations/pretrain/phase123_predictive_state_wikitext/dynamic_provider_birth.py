"""Aggregate-only finite paid dynamic continuation provider birth.

Variable emitted word/length at each causal onset. Singleton shadow
initial law. Exact raw likelihood lower from hard-core positive partition
and discrete convex interpolation in consumed length. No word or raw
source needed; actual DPR1 fee from its declared physical numeric fields.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from itertools import combinations,product
from math import lcm,gcd
from time import perf_counter
from neutral_lift_birth import ep,floorlog,log2lo,inv_ln2_upper
from neutral_lift_em import log2hi
from raw_lexical_odds import put

@dataclass(frozen=True)
class ProgramStats:
    id:int;C:F;E:F;W:F;available:int;bytes:int;length_max:int
    def __post_init__(self):
        if not 0<=self.W<=self.C<=self.available or self.E<0 or self.bytes<self.available or self.bytes>self.available*self.length_max:raise ValueError('provider aggregate')
    @property
    def mu_upper(self):
        # Every matching/strict consumed-length weight≤1 and emitted
        # length upper-bounds consumed span. Total available length is
        # public numeric aggregate, no guessed match length distribution.
        # For true C≥C_lo, mean skip ≤(bytes-available)/C_lo.
        return min(F(self.length_max-1),F(self.bytes-self.available)/self.C)if self.C else F(0)

def code_fields(rates,base_bytes):
    v=lcm(*(t.denominator for t in rates.values()));U={i:int(v*t)for i,t in rates.items()};g=gcd(v,*U.values());v//=g;U={i:u//g for i,u in U.items()}
    if not 0<v<1<<64 or any(not 0<u<1<<64 for u in U.values()):return None
    z=put(v)+put(len(U))+b''.join(put(i)+put(u)for i,u in sorted(U.items()))
    return v,U,4+len(put(base_bytes))+len(put(len(z)))+len(z)

def curved_length(T,mu,p):
    """Integer lengths: f(k)=log(1+T/(1+T)^k) convex decreasing.
    Piecewise linear interpolation of consecutive integers is convex;
    Jensen applies to actual integer-valued skip counts."""
    k=mu.numerator//mu.denominator;f=mu-k
    a=log2lo(1+T/(1+T)**k,p)
    return a if not f else (1-f)*a+f*log2lo(1+T/(1+T)**(k+1),p)

def lower(stats,rates,N,precision):
    T=sum(rates.values());X=tuple(stats[i]for i in rates)
    # At each start total dynamic compatible increment <=T (one word per
    # selected provider). Hard-core ratio upper1+T, then Jensen across
    # provider weights λ=beta/T and chord c∈[0,1].
    H=sum(rates[x.id]/T*x.C*curved_length(T,x.mu_upper,precision)for x in X)
    # Any one fixed-provider optimal nonoverlap schedule remains legal
    # in the union. Do not add independent W values (overlap unknown).
    W=max(x.W*log2lo(1+rates[x.id],precision)for x in X)
    E=sum(rates[x.id]*x.E for x in X)
    Q=N*log2hi(1+E/N,precision) # denominator Jensen upper
    return max(H,W)-Q,H-Q,W-Q

def offers(stats,N,base_bytes):
    p=(64*N).bit_length();best={};work=0;ids=tuple(sorted(stats))
    # Finite native ratios and derived positive-certificate rate limit
    # for simultaneous support. This limit applies to *linear-denom
    # lower proxy* only; to avoid false exclusions with Jensen log
    # denominator we also offer all actual uint64 powers outside it.
    # Standalone inverse-source-event lower rate and positive linear
    # proxy upper yield a finite PROPOSAL menu; not a global dyadic or
    # joint raw exclusion. Tiny total rate is independently checked
    # against actual full code fee.
    for n in range(1,len(ids)+1):
        for S in combinations(ids,n):
            top=None
            # Practical finite offers: powers <=1 plus powers >1 where
            # aggregate derivative/word count can still repay *linear*
            # lower. Higher rates are explicitly not exhausted under
            # Jensen certificate; actual native source score authoritative.
            R=[]
            for i in S:
                x=stats[i]
                if not x.C:R.append(());continue
                m=min(63,max(0,floorlog((2*x.C/max(x.E,F(1,1<<63)))**2)))
                # Mandatory DPR1 min fee only for full single support;
                # for joint smaller individual rate allowed.
                lo=max(-63,1+floorlog(F(1,N))) # proposal-only rate below one inverse-source event omitted
                R.append(tuple(F(2)**k for k in range(lo,m+1)))
            for A in product(*R):
                rates=dict(zip(S,A));z=code_fields(rates,base_bytes)
                if z is None:continue
                v,U,c=z
                if 2*N*sum(A)<=8*c:continue # TRUE raw upper, actual fee
                Q,h,w=lower(stats,rates,N,p);paid=Q-8*c;work+=1
                if top is None or paid>top[0]:top=paid,Q,h,w,v,U,c,rates
            if top is not None:best[S]=top
    return best,dict(rates_scored=work,scope='declared source-derived dyadic proposal menu; no global raw/rate claim')

def actual_main():
    import json,sys
    from pathlib import Path
    st=perf_counter();J=json.loads(Path('phase102_provider_summary.json').read_text());N=J['stats']['events'];base_bytes=int(sys.argv[1]);L=int(sys.argv[2])
    X={int(k):ProgramStats(int(k),ep(v['compatible'][0]),ep(v['expected'][1]),min(ep(v['nonoverlap'][0]),ep(v['compatible'][0])),v['available'],v['bytes'],L)for k,v in J['programs'].items()}
    M,S=offers(X,N,base_bytes);out=[]
    for K,(paid,Q,h,w,v,U,c,rates)in sorted(M.items(),key=lambda kv:-kv[1][0]):
        out.append(dict(programs=U,den=v,rates={i:str(t)for i,t in rates.items()},fee_bytes=c,raw_lower_bits=float(Q),paid_lower_bits=float(paid),hardcore_lower_bits=float(h),schedule_lower_bits=float(w),mean_skip_upper={i:float(X[i].mu_upper)for i in K}))
    Z=dict(source_sha=J['source_sha'],base_sha=J['base_sha'],solver=S,candidates=out,time=perf_counter()-st)
    Path('training_phase102_provider_birth_proposal.json').write_text(json.dumps(Z,indent=2));print(json.dumps(Z,indent=2))
if __name__=='__main__':actual_main()
