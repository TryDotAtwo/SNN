"""Exact grouped direct gate conservative surrogate, adaptive physical widths.
Scope: existing positive relative arm, direct birth same executed word.
Input directed aggregate J_lo, JP_hi per actual probability exponent bin,
M_hi,E_hi independent full available launch sums. No raw required.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from time import perf_counter
from neutral_lift_em import width_caps,root_neighbor
from memory_read_birth import fast_log_lo,fast_log_hi
from raw_lexical_odds import put

@dataclass(frozen=True)
class Grouped:
    beta:F
    groups:tuple # (Jlo, sum J_i P_i hi)
    M:F
    E:F
    def __post_init__(self):
        object.__setattr__(self,'beta',F(self.beta));object.__setattr__(self,'M',F(self.M));object.__setattr__(self,'E',F(self.E));object.__setattr__(self,'groups',tuple((F(j),F(u))for j,u in self.groups if j))
        if self.beta<=0 or self.M<=0 or self.E<=0 or any(j<=0 or u<=0 for j,u in self.groups)or sum(j for j,u in self.groups)>self.M:raise ValueError('directed positive grouped ledger')
    @property
    def A(self):return tuple((j,self.beta*min(F(1),u/j))for j,u in self.groups)
    @property
    def b(self):return self.M/self.E
    @property
    def p(self):return (64*max(1,int(self.M)+1)).bit_length()
    def H(self,x):
        # Exact derivative multiplied by positive (x+b)^2 ln2. Monotone
        # even when some a>b, as long as sum J<=M.
        b=self.b;A=self.A;c=self.M-sum(j for j,a in A)
        return sum((j*(b-a)+j*(b-a)**2/(x+a)for j,a in A),F(0))-c*(x+b)
    def value(self,x):
        x=F(x);b=self.b;p=self.p;A=self.A
        return (sum((j*fast_log_lo(1+x/a,p)for j,a in A),F(0))-self.M*fast_log_hi(1+x/b,p),sum((j*fast_log_hi(1+x/a,p)for j,a in A),F(0))-self.M*fast_log_lo(1+x/b,p))
    def upper(self,l,r):
        return sum((j*fast_log_hi(1+r/a,self.p)for j,a in self.A),F(0))-self.M*fast_log_lo(1+l/self.b,self.p)

def optimize(G,writer_bytes,seconds=None,caps=None):
    """Actual uncompressed DGR1 separate ULEB rate numerator/denominator.
    Exact conservative surrogate enclosure, not true Q/raw global optimum.
    Continuous root bracket refined only to actual current denominator width,
    retaining global upper if refused. Faster cheap-plateau first.
    """
    st=perf_counter();end=None if seconds is None else st+seconds
    C=width_caps()if caps is None else tuple(sorted(set(caps)|{x for x in width_caps()if x<=max(caps)}))
    if not C or C[0]<1 or C[-1]>width_caps()[-1]:raise ValueError('actual uint64 cap')
    def expired():return end is not None and perf_counter()>=end
    def fee(x):return 4+len(put(writer_bytes))+len(put(x.numerator))+len(put(x.denominator))
    if G.H(F(0))<=0:return dict(rate=F(0),lower=F(0),upper=F(0),complete=True,rectangles=len(C)**2,pruned=len(C)**2,ratios=0,iterations=0,seconds=perf_counter()-st)
    l=F(0);r=F(C[-1]);iterations=0
    if G.H(r)>=0:l=r
    else:
        # Exponential bracket only until sign changes (or actual native max).
        r=F(1)
        while r<C[-1]and G.H(r)>0:l=r;r=min(F(C[-1]),2*r)
    best=F(0);hi=F(0);rate=F(0);seen=set();pruned=0;ratios=0;complete=True;U=G.upper(l,r)
    A=[]
    for i,n in enumerate(C):
        for j,d in enumerate(C):
            a=1 if i==0 else C[i-1]+1;b=1 if j==0 else C[j-1]+1
            A.append((4+len(put(writer_bytes))+len(put(a))+len(put(b)),d,n))
    for f,d,n in sorted(A):
        if U-8*f<=best:pruned+=1;continue
        if expired():complete=False;break
        sep=F(1,d*d+1)
        while r-l>=sep:
            if expired():complete=False;break
            x=(l+r)/2;h=G.H(x);iterations+=1
            if h==0:l=r=x;break
            if h>0:l=x
            else:r=x
        U=G.upper(l,r)
        if not complete:break
        if U-8*f<=best:pruned+=1;continue
        R={F(1,d),F(n)}
        for q in (l,r):
            if q>0:R.update(root_neighbor(q,d,n))
        for x in R:
            if x in seen or not 0<x or x.numerator>n or x.denominator>d:continue
            seen.add(x);a,b=G.value(x);a-=8*fee(x);b-=8*fee(x);ratios+=1;hi=max(hi,b)
            if a>best:best=a;rate=x
    if not complete:hi=max(hi,U-8*(4+len(put(writer_bytes))+2))
    return dict(rate=rate,lower=best,upper=max(best,hi),complete=complete,rectangles=len(A),pruned=pruned,ratios=ratios,iterations=iterations,seconds=perf_counter()-st,root_bracket=(l,r))
