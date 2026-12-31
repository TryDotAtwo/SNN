"""Exact interval/lazy sampling, rejection, and certified truncation
for regular-conditioned finite path generators. No masked-softmax proxy.
A capped unresolved exact draw is resumable, not selectively discarded.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from time import perf_counter
from collections import Counter
import pretrain_native_regular_condition_20261231 as C
import pretrain_native_lexical_resolvent_20261231 as R
import pretrain_native_fresh_lexical_20261231 as L

STOP=('STOP',);REJECT=('REJECT',)
def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))
def mul(T,x):return tuple(sum((w*x[j] for j,w in row.items()),F(0)) for row in T)
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def witness_potentials(G):
    """One positive shortest stopped path per productive state: cheap
    exact lower certificate (not complete acceptance)."""
    rev=[[] for _ in range(G.n)];dist={i:0 for i,x in enumerate(G.stop) if x}
    for i,row in enumerate(G.rows):
        for w,j,p in row:rev[j].append(i)
    queue=list(dist);p=0
    while p<len(queue):
        j=queue[p];p+=1
        for i in rev[j]:
            if i not in dist:dist[i]=dist[j]+1;queue.append(i)
    if len(dist)!=G.n:raise ValueError('trim productive graph first')
    h=[F(0)]*G.n;ops=0
    for i in sorted(dist,key=dist.get):
        if not dist[i]:h[i]=G.stop[i]
        else:
            V=[]
            for w,j,p in G.rows[i]:
                if dist[j]==dist[i]-1:V.append(p*h[j]);ops+=1
            h[i]=max(V)
    return tuple(h),dict(max_witness_edges=max(dist.values(),default=0),witness_products=ops)

class Bounds:
    """Bellman lower/upper exact rational potentials. With trimmed
    productive substochastic T, gap=T^k 1→0. Optional lower layers for
    exact truncated conditional path law, not a forced stop.
    """
    def __init__(self,G,keep_layers=False):
        self.G=G;n=G.n;self.l=(F(0),)*n;self.u=(F(1),)*n;self.visits=(F(0),)*n;self.j=(F(0),)*n
        self.k=0;self.layers=[self.l] if keep_layers else None;self.exact=None;self.sweep_seconds=0.;self.peak_bits=2;self.extension_ops_upper=0
        t=perf_counter();self.witness,self.witness_stats=witness_potentials(G);self.witness_stats['seconds']=perf_counter()-t
    def step(self,max_bits=None):
        t=perf_counter();G=self.G;r=tuple(y-x for x,y in zip(self.l,self.u))
        l=add(G.stop,mul(G.T,self.l));u=add(G.stop,mul(G.T,self.u))
        j=add(G.stop,mul(G.T,add(self.j,self.l)));v=add(self.visits,r)
        if any(not a<=b<=c<=d for a,b,c,d in zip(self.l,l,u,self.u)):raise AssertionError('monotone potential')
        mx=max((C.bits(x) for x in l+u+j+v),default=0)
        self.extension_ops_upper+=6*sum(map(len,G.T))+6*G.n
        self.sweep_seconds+=perf_counter()-t;self.peak_bits=max(self.peak_bits,mx)
        if max_bits is not None and mx>max_bits:raise L.Limit('potential bit cap')
        self.l,self.u,self.j,self.visits=l,u,j,v;self.k+=1
        if self.layers is not None:self.layers.append(l)
    def potentials(self):return (self.exact,self.exact) if self.exact is not None else (tuple(max(a,b) for a,b in zip(self.l,self.witness)),self.u)
    def accept(self):
        l,u=self.potentials();return dot(self.G.alpha,l),dot(self.G.alpha,u)
    def attempt_interval(self):
        r=tuple(y-x for x,y in zip(self.l,self.u));a=1+dot(self.G.alpha,self.visits);rho=max(r,default=F(0))
        b=a+dot(self.G.alpha,r)*self.k/(1-rho) if self.k and rho<1 else None
        return a,b
    def expected_bounds(self):
        lo,hi=self.accept();a,b=self.attempt_interval()
        if not hi:return dict(accept=(lo,hi),impossible=True)
        accepted_lower=1+dot(self.G.alpha,self.j)/hi
        rej_upper=None if not lo or b is None else b/lo
        return dict(accept=(lo,hi),impossible=False,expected_attempts=(1/hi,1/lo if lo else None),
                    attempt_decisions=(a,b),rejection_decisions=(a/hi,rej_upper),
                    direct_decisions=(accepted_lower,rej_upper),extra_rejection_lower=(1-hi)/hi,
                    extra_rejection_upper=None if rej_upper is None else max(F(0),rej_upper-accepted_lower))
    def tv_bound(self):
        # For finite stopping-decision truncation, use lower layer even
        # after an exact h solve, and actual upper or exact total.
        a=dot(self.G.alpha,self.l);_,b=self.accept()
        return F(1) if not a or not b else 1-a/b
    def stats(self):
        return dict(sweeps=self.k,sweep_seconds=self.sweep_seconds,scalar_bits_peak=self.peak_bits,
                    arithmetic_upper=self.extension_ops_upper,witness=self.witness_stats,retained_layer_records=0 if self.layers is None else len(self.layers)*self.G.n)

@dataclass
class UBits:
    n:int=0
    b:int=0
    def interval(self):return F(self.n,1<<self.b),F(self.n+1,1<<self.b)
    def bit(self,rng):self.n=2*self.n+rng.getrandbits(1);self.b+=1

def cuts(lo,hi):
    """Coupled normalization bounds for cumulative masses. True total
    positive; lower can be zero. Adjacent CDF cut interval contains truth."""
    if not sum(hi,F(0)):raise C.Impossible('zero possible mass')
    L0=sum(lo,F(0));H0=sum(hi,F(0));a=b=F(0);D=[(F(0),F(0))]
    for x,y in zip(lo[:-1],hi[:-1]):
        a+=x;b+=y;c=L0-a;d=H0-b
        if not b:q=(F(0),F(0))
        elif not d:q=(F(1),F(1))
        else:q=(a/(a+d),b/(b+c))
        D.append(q)
    D.append((F(1),F(1)));return tuple(D)
def locate(U,D):
    a,b=U.interval()
    for i in range(len(D)-1):
        if D[i][1]<=a and b<=D[i+1][0]:return i
    return None
def choose(weights,rng,U=None):
    """Exact rational categorical with a shared binary uniform interval,
    no large common denominator or float. U may have prior bits retained."""
    U=U or UBits();D=cuts(weights,weights)
    while True:
        i=locate(U,D)
        if i is not None:return i,U.b
        U.bit(rng)

def options(G,state):
    """(outcome, coefficient, future state); STOP future=-1 has h=1."""
    if state is None:return tuple((i,p,i) for i,p in enumerate(G.alpha) if p)
    a=[]
    if G.stop[state]:a.append((STOP,G.stop[state],-1))
    a.extend(((w,j),p,j) for w,j,p in G.rows[state])
    return tuple(a)

def raw_draw(G,rng):
    """One early-rejection attempt from subprob graph. Rejected partial
    word not delivered. Each attempt finite a.s. for trimmed graph."""
    o=tuple((i,a) for i,a in enumerate(G.alpha) if a)
    miss=1-sum(G.alpha,F(0))
    if miss:o+=((REJECT,miss),)
    j,k=choose(tuple(p for v,p in o),rng);s=o[j][0];bits=k;draws=1;word=bytearray()
    if s==REJECT:return dict(status='rejected',word=None,decisions=draws,bits=bits,emitted_bytes=0)
    while True:
        row=[]
        if G.stop[s]:row.append((STOP,G.stop[s]))
        row.extend(((w,j),p) for w,j,p in G.rows[s]);miss=G.reject(s)
        if miss:row.append((REJECT,miss))
        j,k=choose(tuple(p for w,p in row),rng);v=row[j][0];bits+=k;draws+=1
        if v==STOP:return dict(status='accepted',word=bytes(word),decisions=draws,bits=bits,emitted_bytes=len(word))
        if v==REJECT:return dict(status='rejected',word=None,decisions=draws,bits=bits,emitted_bytes=len(word))
        w,s=v;word+=w

def rejection(G,rng,max_attempts=None,exact_fallback=None):
    """Accepted sample exact. Cap only at completed failed attempts. If
    requested exact fallback is supplied, after failed attempts draw
    from same conditional law independently (unbiased)."""
    if not G.n:raise C.Impossible('zero accepted mass')
    n=dec=y=bits=0
    while max_attempts is None or n<max_attempts:
        a=raw_draw(G,rng);n+=1;dec+=a['decisions'];y+=a['emitted_bytes'];bits+=a['bits']
        if a['status']=='accepted':return a|dict(attempts=n,decisions=dec,bits=bits,emitted_bytes=y,fallback=False)
    if exact_fallback is not None:
        if not isinstance(exact_fallback,C.Direct) or exact_fallback.G is not G:raise ValueError('fallback must be the exact same graph conditional')
        a=raw_draw(exact_fallback.source,rng);assert a['status']=='accepted'
        return a|dict(attempts=n,decisions=dec+a['decisions'],bits=bits+a['bits'],emitted_bytes=y+a['emitted_bytes'],fallback=True)
    return dict(status='unresolved',word=None,attempts=n,decisions=dec,bits=bits,emitted_bytes=y,fallback=False)

def uncompiled_rejection(source,dfa,rng,max_attempts,min_bytes=0,max_bytes=None):
    """Exact fallback without building product graph. Cap required since
    zero acceptance may be unknown. Only complete failed attempts count,
    no biased per-path truncation; success law conditional on format."""
    if type(max_attempts) is not int or max_attempts<1:raise ValueError('explicit attempt cap')
    if type(min_bytes) is not int or min_bytes<0 or max_bytes is not None and (type(max_bytes) is not int or max_bytes<min_bytes):raise ValueError('length contract')
    draws=bits=raw=0
    for n in range(1,max_attempts+1):
        s,k=choose(source.alpha,rng);draws+=1;bits+=k;q=dfa.start;word=bytearray()
        if q not in dfa.live:continue
        while True:
            O=[]
            if source.stop[s]:O.append((STOP,source.stop[s]))
            O.extend(((w,j),p) for w,j,p in source.rows[s])
            j,k=choose(tuple(p for v,p in O),rng);draws+=1;bits+=k;v=O[j][0]
            if v==STOP:
                if q in dfa.accept and len(word)>=min_bytes:
                    return dict(status='accepted',word=bytes(word),attempts=n,decisions=draws,bits=bits,emitted_bytes=raw)
                break
            w,s=v;z=len(word)+len(w)
            if max_bytes is not None and z>max_bytes:break
            q=dfa.advance(q,w)
            if q not in dfa.live:break
            word+=w;raw+=len(w)
    return dict(status='unresolved',word=None,attempts=max_attempts,decisions=draws,bits=bits,emitted_bytes=raw)

class Lazy:
    """Path sampler from bounding potentials, exact almost surely.
    A partial categorical draw keeps the same UBits over refinement and
    direct fallback. Never resample ambiguous U or report partial word.
    """
    def __init__(self,G,bounds=None):
        if not G.n:raise C.Impossible('zero accepted mass')
        self.G=G;self.B=bounds or Bounds(G);self.state=None;self.word=bytearray();self.U=UBits();self.decisions=0;self.bits=0
        self.finished=False;self.fallback=None
    def run(self,rng,max_sweeps=None,max_bits=None,max_decisions=None,exact_fallback=False,max_scc=None,max_factor_records=None,max_potential_bits=None):
        t=perf_counter()
        while not self.finished:
            if max_decisions is not None and self.decisions>=max_decisions:break
            O=options(self.G,self.state);l,u=self.B.potentials()
            lo=tuple(a*(F(1) if j==-1 else l[j]) for x,a,j in O)
            hi=tuple(a*(F(1) if j==-1 else u[j]) for x,a,j in O)
            D=cuts(lo,hi);i=locate(self.U,D)
            if i is not None:
                x=O[i][0];self.decisions+=1;self.U=UBits()
                if self.state is None:self.state=x
                elif x==STOP:self.finished=True
                else:w,self.state=x;self.word+=w
                continue
            gap=max((b-a for a,b in D),default=F(0));w=F(1,1<<self.U.b)
            # Refine the coarser uncertainty, no fixed precision target.
            # Both go to zero if decision remains unresolved.
            if not gap or w>gap:
                if max_bits is not None and self.bits>=max_bits:break
                self.U.bit(rng);self.bits+=1
            else:
                try:
                    if max_sweeps is not None and self.B.k>=max_sweeps:raise L.Limit('sweep cap')
                    self.B.step(max_potential_bits)
                except L.Limit:
                    if not exact_fallback or self.B.exact is not None:break
                    try:D0=C.Direct(self.G,max_scc,max_factor_records)
                    except L.Limit:break
                    self.B.exact=D0.h;self.fallback=D0.report()
        return dict(status='accepted' if self.finished else 'unresolved',word=bytes(self.word) if self.finished else None,
                    decisions=self.decisions,bits=self.bits,sweeps=self.B.k,pending_bits=self.U.b,
                    fallback=self.fallback,seconds=perf_counter()-t)

def truncated(G,B,rng,epsilon):
    """Explicit APPROXIMATION to whole conditional if TV certificate
    permits. Sample exact accepted paths stopping in ≤B.k decisions.
    No forcing stop, no mixing unauthorized different output law."""
    e=C.frac(epsilon);z=dot(G.alpha,B.l);bound=B.tv_bound()
    if not 0<=e<1:raise ValueError('TV tolerance')
    if not z or bound>e:raise L.Limit('truncation not certified')
    if B.layers is None:raise ValueError('retain lower layers for truncated sampling')
    j,b=choose(tuple(a*h for a,h in zip(G.alpha,B.l)),rng);s=j;t=B.k;word=bytearray();draws=1;bits=b
    while True:
        O=options(G,s);weights=tuple(a*(F(1) if j==-1 else B.layers[t-1][j]) for x,a,j in O)
        i,b=choose(weights,rng);x=O[i][0];draws+=1;bits+=b
        if x==STOP:return dict(status='accepted_approx',word=bytes(word),TV_upper=bound,decisions=draws,bits=bits)
        w,s=x;word+=w;t-=1
        if t<1:raise AssertionError('truncated stop')

def price_plan(G,B,samples=1,need_exact_law=False,max_scc=None,max_factor_records=None,max_solve_ops=None,
               max_expected_attempts=None,max_expected_decisions=None,arith_price=None,draw_price=None,epsilon=None):
    """Resource-aware selection from actual structural caps/acceptance
    bounds. Optional explicit scalar tariff for *declared* arithmetic
    operation and categorical decision units, not assumed hardware prices.
    Without tariff, use requirements/feasibility and expose Pareto costs.
    """
    if type(samples) is not int or samples<1:raise ValueError('samples')
    if (arith_price is None)!=(draw_price is None):raise ValueError('declare both prices')
    c=R.shape_cost(G.T);n=G.n;e=sum(map(len,G.rows));q=B.expected_bounds()
    build=c['factor']+c['solve']+6*n+2*e
    eps=C.aggregate(tuple(tuple((w,j,p) for w,j,p in row if not w) for row in G.rows))
    ec=R.shape_cost(eps) if need_exact_law and any(eps) else dict(records=0,max_scc=0,factor=0,solve=0)
    if q.get('impossible'):return dict(acceptance=q,solve_shape=c,direct_build_ops_upper=build,direct_admitted=False,chosen='impossible')
    t=q['expected_attempts'][1];r=q['rejection_decisions'][1]
    if max_expected_attempts is not None and C.frac(max_expected_attempts)<1:raise ValueError('attempt budget below one')
    if max_expected_decisions is not None and C.frac(max_expected_decisions)<0:raise ValueError('negative decision budget')
    reject=t is not None and (max_expected_attempts is None or t<=C.frac(max_expected_attempts)) and (max_expected_decisions is None or r is not None and samples*r<=C.frac(max_expected_decisions))
    du=q['direct_decisions'][1]
    direct_budget=max_expected_decisions is None or du is not None and samples*du<=C.frac(max_expected_decisions)
    check=0 if direct_budget or need_exact_law else c['solve']+8*e+8*n+10
    total_build=build+ec['factor']+check
    # Factor cap per explicit factor object; combined records separately
    # reported because the Doob and cursor can coexist.
    allowed=G.n>0 and (max_scc is None or max(c['max_scc'],ec['max_scc'])<=max_scc) and (max_factor_records is None or max(c['records'],ec['records'])<=max_factor_records) and (max_solve_ops is None or total_build<=max_solve_ops)
    res=dict(acceptance=q,solve_shape=c,epsilon_cursor_shape=ec,direct_build_ops_upper=total_build,
             expectation_check_ops_upper=check,direct_admitted=allowed,rejection_admitted=reject,direct_sampling_budget_certified=direct_budget)
    build=total_build
    if need_exact_law:
        return res|dict(chosen='direct' if allowed else 'unresolved_exact_law',reason='exact raw next-law required; later reversal separately priced')
    if arith_price is not None:
        a,b=C.frac(arith_price),C.frac(draw_price)
        if a<0 or b<0:raise ValueError('nonnegative prices')
        saving=samples*b*q['extra_rejection_lower'];setup=a*build
        res['direct_robust_saving_lower']=saving;res['direct_setup_price_upper']=setup
        # Same declared cost per elementary decision; any additional
        # sampler/rational overhead must be separately priced by caller.
        if allowed and saving>setup:return res|dict(chosen='direct' if direct_budget else 'direct_check_budget',reason='proved amortization in declared decision tariff; check exact expected decisions before sampling if not certified')
        if reject:return res|dict(chosen='rejection',reason='certified expected budget, no proved direct amortization')
    if allowed:return res|dict(chosen='direct' if direct_budget else 'direct_check_budget',reason='exact compiler admitted; no invented relative price; check exact expected decisions if needed')
    if reject:return res|dict(chosen='rejection',reason='exact compiler cap, certified rejection budget')
    if epsilon is not None and B.layers is not None and B.tv_bound()<=C.frac(epsilon) and (max_expected_decisions is None or samples*(B.k+1)<=C.frac(max_expected_decisions)):
        return res|dict(chosen='truncated_approx',TV_upper=B.tv_bound())
    if max_expected_decisions is not None:return res|dict(chosen='unresolved_expected_budget',reason='expected decision budget not certified by any admitted method')
    return res|dict(chosen='lazy_exact_resumable',reason='no admitted direct/rejection certificate; do not falsely normalize')
