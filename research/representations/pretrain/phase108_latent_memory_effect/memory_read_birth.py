"""Finite nonneutral read/effect birth on an old positive latent renewal
graph. Replacement endpoints MUST include full hidden state effects.
Uses only aggregate insertion derivative and exposure; old subpath ratio
cap from actual positive singleton-shadow reserve or tighter local bound.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict
from math import gcd,lcm
from itertools import product
from neutral_lift_birth import ep,log2lo,dyadic_near
from neutral_lift_em import log2hi,root_neighbor,width_caps
from raw_lexical_odds import put
from time import perf_counter

def fast_log_lo(q,p):
    # Rational giant limb powers are unnecessary for log precision.
    # Round positive q>=1 down to a dyadic at requested p+2 bits;
    # monotonic log preserves certificate, actual log error remains
    # O(2^-p), not a floating approximation.
    q=F(q);D=1<<(p+2);n=q.numerator*D//q.denominator
    if n<D:raise ValueError('log argument >=1')
    return log2lo(F(n,D),p)

def fast_log_hi(q,p):
    q=F(q);D=1<<(p+2);n=(q.numerator*D+q.denominator-1)//q.denominator
    if n<D:raise ValueError('log argument >=1')
    return log2hi(F(n,D),p)

@dataclass(frozen=True)
class ReadStats:
    # (observed consumed span length, directed insertion derivative pair)
    # All replaceable new arcs; novel endpoint support may be omitted
    # from numerator but full denominator exposure still mandatory.
    D:tuple
    E:tuple
    M_hi:F
    N:int
    shadow_single:F
    Z_hi:F
    ratios:tuple=() # optional tighter safe aggregate cap by consumed len
    complete_replaceable:bool=False # all offered arcs have old endpoint subpath and valid per-start cap
    def __post_init__(self):
        if not self.D or not 0<self.shadow_single<=1 or self.Z_hi<1 or self.M_hi<=0 or self.N<1 or not 0<=self.E[0]<=self.E[1]or any(type(l)is not int or l<1 or not 0<=a<=b for l,(a,b)in self.D):raise ValueError('directed latent read ledger')
        if tuple(sorted(l for l,_ in self.D))!=tuple(l for l,_ in self.D)or len({l for l,_ in self.D})!=len(self.D):raise ValueError('unique consumed length groups')
    def ratio(self,l):
        u=self.Z_hi**(l-1)/self.shadow_single**l
        if l in dict(self.ratios):u=min(u,F(dict(self.ratios)[l]))
        if u<=0:raise ValueError('positive replacement upper')
        return u
    @property
    def U(self):return max(self.ratio(l)for l,_ in self.D)
    @property
    def L(self):return max(l for l,_ in self.D)
    @property
    def residual(self):return sum(a for l,(a,b)in self.D)-self.E[1]
    @property
    def curvature(self):
        return sum(b*((l-1)*self.U+self.ratio(l)/2)for l,(a,b)in self.D)
    def analytic(self):
        r=self.residual;k=self.curvature
        return r/(2*k)if r>0 and k>0 else None
    def lower(self,beta,p=None):
        beta=F(beta)
        if beta<=0:return F(0)
        p=(64*max(1,self.N,int(self.M_hi)+1)).bit_length()if p is None else p
        T=beta*self.U;H=W=F(0)
        for l,(dlo,dhi)in self.D:
            u=self.ratio(l);H+=dlo/u*fast_log_lo(1+beta*u/(1+T)**(l-1),p)
            W+=dlo/u*fast_log_lo(1+beta*u,p)/self.L
        Q=self.M_hi*fast_log_hi(1+beta*self.E[1]/self.M_hi,p)
        return max(H,W)-Q

def common_odds(old_rates,read_rate):
    A=tuple(map(F,old_rates))+(F(read_rate),)
    if min(A)<=0:raise ValueError('positive active rates')
    v=lcm(*(x.denominator for x in A));U=tuple(int(v*x)for x in A);g=gcd(v,*U);v//=g;U=tuple(u//g for u in U)
    if not 0<v<1<<64 or any(not 0<u<1<<64 for u in U):return None
    return v,U

def propose(stats,price,old_rates=()):
    """All native dyadic rates plus rational neighbours of analytic
    finite birth optimum, including existing denominator plateaus.
    price(den,old_nums,read_num) actual signed extension byte cost,
    or None if actual code refuses. No raw-global optimum.
    """
    st=perf_counter();q=stats.analytic();R={F(2)**k for k in range(-63,64)}
    if q:
        R.update(dyadic_near(q))
        # Exact nearest actual cumulative ULEB rectangle around analytic
        # seed, only one-byte and old shared denominator first; further
        # widths are optional proposal, not hidden pruning.
        R.update(root_neighbor(q,127,127))
        d=lcm(*(F(x).denominator for x in old_rates))if old_rates else 1
        if 0<d<1<<64:
            a=q*d;j=a.numerator//a.denominator
            R.update(F(min((1<<64)-1,max(1,k)),d)for k in(j,j+1))
    best=None;trials=0;excluded=0
    for t in sorted(R):
        z=common_odds(old_rates,t)if old_rates else(t.denominator,(t.numerator,))
        if z is None:continue
        v,U=z
        c=price(v,U[:-1],U[-1])
        if c is None:continue
        # True whole relative likelihood upper from old subpath
        # expansion: ignore retained normalizer penalties and all
        # overlap, per raw start compatible total ratio<=U.
        if stats.complete_replaceable and c>0 and 2*stats.N*t*stats.U<=8*c:excluded+=1;continue
        r=stats.lower(t);paid=r-8*c;trials+=1
        if best is None or paid>best[0]:best=paid,r,t,v,U,c
    if best is None:return None,dict(reason='no admitted actual rate',trials=trials,excluded=excluded)
    a,b,t,v,U,c=best
    return (v,U),dict(rate=str(t),fee_delta_bytes=c,raw_lower_bits=float(b),paid_lower_bits=float(a),
        derivative_residual_lower=float(stats.residual),quadratic_curvature_upper=float(stats.curvature),
        analytic_rate=None if q is None else str(q),replacement_upper_by_length={l:float(stats.ratio(l))for l,_ in stats.D},
        trials=trials,tiny_rate_excluded=excluded,seconds=perf_counter()-st,scope='all native dyadic+declared analytic neighbours; positive old subpaths matching hidden endpoints; exact lower, not raw optimum')
