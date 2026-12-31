"""Exact resource-aware uncompressed DPR1 scalar all-use Q proposal.

Only directed aggregate J,M,A needed. Conservative Jensen lower is
piecewise concave in log beta; its stationary root is rational.
Cumulative ULEB numerator/denominator rectangle neighbor theorem gives
full surrogate optimum enclosure under actual uncompressed wire fees.
No claim raw likelihood or true Q global optimum.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from neutral_lift_birth import ep,log2lo
from neutral_lift_em import log2hi,width_caps,root_neighbor
from dynamic_provider_birth import code_fields
from raw_lexical_odds import put
from time import perf_counter

@dataclass(frozen=True)
class ScalarAux:
    old:F
    J:tuple
    M:tuple
    A:tuple
    p:int
    def __post_init__(self):
        if self.old<=0 or not 0<self.J[0]<=self.J[1] or not 0<self.M[0]<=self.M[1] or not 0<=self.A[0]<=self.A[1]:raise ValueError('positive aggregate')
        # Actual old posterior has J <= M and beta*A < M; intervals
        # may overlap bounds, no invented certainty.
    def form(self,x):
        d=x-self.old
        return (self.J[0],self.M[1],self.A[1])if d>=0 else(self.J[1],self.M[1],self.A[0])
    def value(self,x):
        if x<=0:raise ValueError('positive active support')
        j,m,a=self.form(x);z=1+(x-self.old)*a/m
        if z<=0:raise ValueError('invalid interval denominator upper')
        r=x/self.old
        return j*log2lo(r,self.p)-m*log2hi(z,self.p),j*log2hi(r,self.p)-m*log2lo(z,self.p)
    def targets(self,L,U):
        R={min(max(self.old,L),U)}
        for inc in(0,1):
            a=self.A[inc];j=self.J[1-inc];m=self.M[1]
            # On side, log denominator is log(c+a*x) with c positive.
            c=m-self.old*a
            l=max(L,self.old)if inc else L;u=U if inc else min(U,self.old)
            if l>u:continue
            R.update((l,u))
            if not a or j>=m:
                # Derivative J−m a x/(c+a x)≥0 if c>0; use endpoints.
                continue
            if c>0:
                x=j*c/(a*(m-j))
                R.add(min(max(x,l),u))
            # c<=0 from interval over-wide: inc domain positive but
            # derivative may not decrease, endpoint maxima suffice.
        return tuple(sorted(R))

def exact_fee_width(base_bytes,program_id,nu,nv):
    # Actual DPR1 noncompressed body, count1, actual wrapper field width.
    n=nv+len(put(1))+len(put(program_id))+nu
    return 4+len(put(base_bytes))+len(put(n))+n

def optimize(old,J,M,A,base_bytes,program_id,old_fee=None,caps=None):
    st=perf_counter();old=F(old);J=tuple(map(F,J));M=tuple(map(F,M));A=tuple(map(F,A))
    C=width_caps()if caps is None else tuple(caps)
    if not C or C!=tuple(sorted(set(C)))or C[0]<1:raise ValueError('ratio bounds')
    C=tuple(sorted(set(C)|{x for x in width_caps()if x<=C[-1]}))
    S=ScalarAux(old,J,M,A,(64*max(1,int(M[1])+1)).bit_length());T=S.targets(F(1,C[-1]),F(C[-1]))
    # Continuous maximum upper of exact conservative lower function.
    hi=max(S.value(x)[1]for x in T)
    v,U,k=code_fields({program_id:old},base_bytes)
    old_fee=k if old_fee is None else old_fee
    best=(F(0),F(0),old,v,U,k);upper=F(0);seen=set();evaluated=pruned=0
    # All actual rectangles in increasing minimum physical price; nearest
    # cumulative rectangle maximizer dominates each exact width plateau.
    plate=[]
    for i,a in enumerate(C):
        for j,b in enumerate(C):
            # Even custom cumulative caps valid by monotone ULEB tariff.
            amin=1 if not i else C[i-1]+1;bmin=1 if not j else C[j-1]+1
            fee=exact_fee_width(base_bytes,program_id,len(put(bmin)),len(put(amin)))
            plate.append((fee,a,b))
    for n,a,b in sorted(plate):
        bound=hi-8*(n-old_fee)
        if bound<=best[0]:
            upper=max(upper,bound);pruned+=1;continue
        R=set()
        for t in T:R.update(root_neighbor(t,a,b))
        for x in R:
            if x in seen:continue
            seen.add(x);z=code_fields({program_id:x},base_bytes)
            if z is None:continue
            v,U,p=z;l,h=S.value(x);l-=8*(p-old_fee);h-=8*(p-old_fee)
            evaluated+=1;upper=max(upper,h)
            if l>best[0]:best=l,h,x,v,U,p
    l,h,x,v,U,p=best
    return dict(den=v,programs=U,old_effective=str(old),new_effective=str(x),fee_bytes=p,fee_delta_bytes=p-old_fee,
        paid_aux_lower_bits=float(l),paid_surrogate_upper_bits=float(max(upper,l)),surrogate_gap_bits=float(max(upper,l)-l),
        continuous_targets=tuple(map(str,T)),rectangles=len(plate),pruned_rectangles=pruned,actual_ratios=evaluated,seconds=perf_counter()-st,
        scope='global conservative lower surrogate enclosure over actual uint64 numerator/denominator rectangles, not raw/Q global; whole actual replay authority')

def from_directed_summary(old,summary,base_bytes,program_id,old_fee=None):
    return optimize(old,tuple(map(ep,summary['boost'])),tuple(map(ep,summary['launch'])),tuple(map(ep,summary['exposure'])),base_bytes,program_id,old_fee)
