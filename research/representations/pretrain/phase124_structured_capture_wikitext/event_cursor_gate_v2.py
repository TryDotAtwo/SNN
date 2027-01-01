"""Exact all-use MOP1/EventPST cursor score and physically paid gate.

Structural provider supplies causal boundary output word or None, not
gold target extent. Each boundary commits AFTER observed event; pos
is exclusive after that byte, end is next pos/doc extent. Pending
word predicts subsequent bytes until completion, first mismatch
(including its debit) or next boundary (which clears/overwrites).
Writer/read effects and cursor trajectory must be independent of gate
ticket values; otherwise generic full causal dynamic replay needed.

Actual positive reserve mixture Gate(b,a), alpha=a/(a+b), b>0,a>0.
Concave raw source log gain; all primitive positive integer ULEB
rates optimized in finite physical width domain without arbitrary
ticket maximum. Actual MOP1 fixed prefix plus u(b)+u(a) exact fee.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from itertools import zip_longest
from predictive_state_operations import ticks,Refused
from reward_transducer_search import uv
from morphology_raw_prequential import ceil
from ctw_quant_row import predecessor

@dataclass(frozen=True)
class Profile:
    matches:tuple # (actual old target p, count), exact grouped
    mismatches:int
    potential:int=0
    boundaries:int=0
    support_upper:int|None=None
    def __post_init__(self):
        D=Counter()
        for p,n in self.matches:
            p=F(p)
            if not 0<p<=1 or type(n)is not int or n<1:raise ValueError('actual old positive target/count')
            D[p]+=n
        if type(self.mismatches)is not int or self.mismatches<0:raise ValueError('actual mismatch debit')
        object.__setattr__(self,'matches',tuple(sorted(D.items())))
        if self.potential and self.active>self.potential:raise ValueError('actual nonoverlapping cursor exposure')
    @property
    def matched(self):return sum(n for p,n in self.matches)
    @property
    def active(self):return self.matched+self.mismatches
    @property
    def key(self):return(self.matches,self.mismatches)
    def value(self,alpha,bits,work=None):
        t=F(alpha)
        if not 0<=t<1:raise ValueError('proper positive reserve')
        lo=hi=0
        for p,n in self.matches:
            if work is not None:work.charge(1,kind='event_cursor_match_score')
            a,b=ticks(1+t*(1/p-1),bits);lo+=n*a;hi+=n*b
        if self.mismatches:
            a,b=ticks(1-t,bits);lo+=self.mismatches*a;hi+=self.mismatches*b
        return lo,hi
    def ceiling(self,bits,work=None):
        u=0
        for p,n in self.matches:
            if work is not None:work.charge(1,kind='event_cursor_raw_ceiling')
            u+=n*ticks(1/p,bits)[1]
        return u if self.support_upper is None else min(u,self.support_upper)
    def derivative(self,alpha,bits,work):
        """Exact sign using directed sum first; exact Fraction fallback
        on undecided interval, no arbitrary tolerance."""
        t=F(alpha);B=1<<bits
        if not 0<=t<1:raise ValueError('interior derivative point')
        lo=hi=0;R=[]
        for p,n in self.matches:
            work.charge(1,kind='event_cursor_derivative')
            u=1/p-1;v=n*u/(1+t*u);q=v*B
            lo+=q.numerator//q.denominator;hi+=ceil(q.numerator,q.denominator);R.append(v)
        v=F(self.mismatches)/(1-t);q=v*B
        lo-=ceil(q.numerator,q.denominator);hi-=q.numerator//q.denominator
        if lo>0:return 1
        if hi<0:return -1
        if lo==hi==0:return 0
        work.charge(len(R)+1,kind='event_cursor_exact_sign')
        z=sum(R,F(0))-v;return (z>0)-(z<0)
    def box_upper(self,l,h,bits,work=None):
        """Monotone positive match/negative mismatch parts, exact
        directed upper over a whole alpha bracket incl h=1."""
        u=0
        for p,n in self.matches:
            if work is not None:work.charge(1,kind='event_cursor_continuous_upper')
            u+=n*ticks(1+h*(1/p-1),bits)[1]
        if self.mismatches:
            if l>=1:raise ValueError('positive reserve bracket')
            u+=self.mismatches*ticks(1-l,bits)[1]
        return u

def profile(source,boundaries,words,bits,work):
    """Actual flat sorted Boundary (.doc,.pos,.end) and aligned
    immutable bytes|None output vector. source.raw docs bytes;
    source.p(d,i) actual old proper positive target probability.
    Optional source.upper(d,a,b) directed old NLL upper ticks.
    No gold target extent: first mismatch is ACTUAL debit, not
    termination label. Each boundary clears old cursor even None.
    """
    D=Counter();m=potential=bn=0;U=0 if hasattr(source,'upper')else None
    prev=None;sentinel=object()
    for B,w in zip_longest(boundaries,words,fillvalue=sentinel):
        if B is sentinel or w is sentinel:raise ValueError('actual boundary/output alignment')
        d,a,b=B.doc,B.pos,B.end
        if not 0<=d<len(source.raw)or not 0<a<=b<=len(source.raw[d]):raise ValueError('causal post-event boundary interval')
        if prev is not None:
            q,x,y=prev
            if d<q or d==q and(a<=x or a!=y)or d!=q and y!=len(source.raw[q]):raise ValueError('complete ordered actual boundary schedule')
        prev=(d,a,b);bn+=1;work.charge(1,kind='event_cursor_boundary')
        if w is None or w==b'':continue
        if type(w)is not bytes:raise ValueError('actual immutable offered word')
        e=min(b,a+len(w));potential+=e-a
        if U is not None:U+=source.upper(d,a,e)
        R=source.raw[d]
        for i in range(a,e):
            work.charge(1,kind='event_cursor_actual_match')
            if R[i]!=w[i-a]:m+=1;break
            p=F(source.p(d,i))
            if not 0<p<=1:raise ValueError('actual old positive law')
            D[p]+=1
    if prev is not None and prev[2]!=len(source.raw[prev[0]]):raise ValueError('actual final boundary extent')
    return Profile(tuple(D.items()),m,potential,bn,U)

def support_upper(source,boundaries,maximum_lengths,rate_upper,bits,work,min_extra_bytes=0):
    """Safe structural domain ceiling over all possible nonempty
    outputs, independent of matches. Every actual potentially active
    site charged once in nonoverlapping boundary intervals. Source
    upper(d,a,b) is actual old NLL upper if supplied; finite gate cap
    can tighten using actual p per site. Unknown words/availability
    may be relaxed to entire causal boundary interval.
    """
    r=F(rate_upper)
    if not 0<=r<=1:raise ValueError('actual gate alpha cap')
    U=0;sentinel=object()
    for B,L in zip_longest(boundaries,maximum_lengths,fillvalue=sentinel):
        if B is sentinel or L is sentinel:raise ValueError('actual support extent')
        d,a,b=B.doc,B.pos,B.end
        if not 0<=d<len(source.raw)or not 0<a<=b<=len(source.raw[d])or L is not None and(type(L)is not int or L<0):raise ValueError('actual causal support range')
        e=b if L is None else min(b,a+L);work.charge(1,kind='event_cursor_support_range')
        if r==1 and hasattr(source,'upper'):U+=source.upper(d,a,e)
        else:
            for i in range(a,e):
                work.charge(1,kind='event_cursor_support_target');p=F(source.p(d,i))
                if not 0<p<=1:raise ValueError('positive old source')
                U+=ticks(1+r*(1/p-1),bits)[1]
    return U-8*min_extra_bytes*(1<<bits)

@dataclass(frozen=True)
class GateResult:
    cp:bytes|None
    tickets:tuple|None # (b,a)
    lower:int # paid ticks incl incumbent
    upper:int|None
    complete:bool # all relevant actual positive widths enclosed
    raw:tuple|None
    fee:int|None
    width_cutoff:int|None
    tiers:int
    points:int
    work:int
    status:str

class Root:
    def __init__(self,P,bits,work):
        self.P=P;self.bits=bits;self.W=work
        s=P.derivative(F(0),bits,work)
        if s<=0:self.lo=self.hi=F(0)
        elif not P.mismatches:self.lo=self.hi=F(1)
        else:
            self.lo=F(0);self.hi=F(P.matched,P.active)
            # d(alpha)<=Nmatch/alpha−Nmismatch/(1-alpha).
            if P.derivative(self.hi,bits,work)==0:self.lo=self.hi
    def step(self):
        if self.lo==self.hi:return
        m=(self.lo+self.hi)/2;s=self.P.derivative(m,self.bits,self.W)
        if not s:self.lo=self.hi=m
        elif s>0:self.lo=m
        else:self.hi=m
    def refine(self,width):
        while self.hi-self.lo>width:self.step()
    def upper(self):return self.P.box_upper(self.lo,self.hi,self.bits,self.W)
    def odds(self,A,B):
        """Exact raw maximizing positive rates for cumulative integer
        rectangle. Concavity in normalized alpha, monotone odds map.
        Distinct reduced odds denominators <=B separated >=1/B²."""
        amin=F(1,B+1);amax=F(A,A+1)
        if self.hi<=amin:return(F(1,B),)
        if self.lo>=amax:return(F(A),)
        while True:
            if self.hi<=amin:return(F(1,B),)
            if self.lo>=amax:return(F(A),)
            l=self.lo/(1-self.lo);h=self.hi/(1-self.hi)
            if h-l<F(1,B*B):break
            self.step()
        Q=set()
        for r in (l,h):
            if r<=0:Q.add(F(1,B));continue
            L=Counter();u=predecessor(B,A,r,1,L);v=predecessor(A,B,1/r,1,L)
            self.W.charge(sum(L.values())+1,kind='event_cursor_exact_rate_lattice')
            if u is not None:Q.add(F(u[1],u[0]))
            if v is not None:Q.add(F(v[0],v[1]))
        Q={q for q in Q if 0<q and q.numerator<=A and q.denominator<=B}
        if not Q:raise AssertionError('actual nearest feasible rates')
        return tuple(sorted(Q))

def fit_gate(P,old_cp,fixed_bytes,encode_gate,bits,work,incumbent=0,cp_cap=None,root_factory=Root):
    """Exact integer physical gate-line optimum enclosure. fixed_bytes
    = actual MOP1 structural prefix length WITHOUT final u(b)+u(a).
    encode_gate(b,a)->actual canonical CP bytes, same other structure.
    Any different outer codec/fee coupling needs full repricer (not
    this monotone physical width theorem). incumbent same-base paid
    lower ticks; OFF external old CP always feasible.

    Finite width cutoff without ticket cap: with N active events,
    choose D=floor(3N/8)+3. For continuous optimum alpha*, sufficiently
    short bracket length <=1/(D-2), let a=ceil((D-2)*upper), b=D-a.
    Both normalized weights >=(1-2/D) optimal weights, so raw regret
    <=N log2(D/(D-2))<8 bits, using 1/ln2<3/2. Primitive reduction only
    decreases code. Any strictly wider gate has worse true paid
    objective than this feasible approximation; if hard/payable cap
    excludes approximation, wider gates excluded by cap. Thus O(log N)
    actual ULEB widths, not guessed maximum, independent of raw ceiling.
    """
    if type(old_cp)is not bytes or type(fixed_bytes)is not int or fixed_bytes<0 or type(bits)is not int or bits<2 or type(incumbent)is not int:raise ValueError('actual structural code/tick contract')
    S=1<<bits;scale=8*S;best=max(0,incumbent);winner=None;rate=None;raw=None;fee0=None;upper=best;start=work.n;tiers=points=0;cut=None;status='complete finite positive physical rate widths (directed interval, ties may overlap)';seen={}
    globalU=None;cost0=scale*(fixed_bytes+2-len(old_cp))
    def point(q):
        nonlocal best,winner,rate,raw,fee0,upper,points
        if q in seen:return seen[q]
        b,a=q.denominator,q.numerator;w=len(uv(b))+len(uv(a))
        z=encode_gate(b,a)
        if type(z)is not bytes or len(z)!=fixed_bytes+w:raise ValueError('actual additive final gate wire tariff')
        work.charge(1,kind='event_cursor_actual_code')
        if cp_cap is not None and len(z)>cp_cap:
            seen[q]=None;return None
        v=P.value(F(a,a+b),bits,work);fee=scale*(len(z)-len(old_cp));L,H=v[0]-fee,v[1]-fee;points+=1;upper=max(upper,H)
        seen[q]=(v,fee)
        if L>best:best=L;winner=z;rate=(b,a);raw=v;fee0=fee
        return seen[q]
    try:
        globalU=P.ceiling(bits,work)
        cap=len(old_cp)+(globalU-best-1)//scale
        if cp_cap is not None:cap=min(cap,cp_cap)
        if fixed_bytes+2>cap:return GateResult(None,None,best,best,True,None,None,0,0,0,work.n-start,'actual payable/physical cap excludes all positive gates')
        R=root_factory(P,bits,work)
        if not R.hi and cost0>=0:return GateResult(None,None,best,best,True,None,None,0,0,0,work.n-start,'exact concave nonpositive source gain')
        D=3*P.active//8+3;R.refine(F(1,D-2));q0=R.hi*(D-2);a=max(1,ceil(q0.numerator,q0.denominator));b=D-a
        q=F(a,b);w=len(uv(q.numerator))+len(uv(q.denominator));cut=min(w,cap-fixed_bytes)
        if w<=cut:point(q)
        for total in range(2,cut+1):
            # Same continuous upper for all rectangles; refinement
            # from previous tiers tightens it monotonically in truth.
            u=min(globalU,R.upper())
            if u-scale*(fixed_bytes+total-len(old_cp))<=best:break
            for wa in range(1,total):
                wb=total-wa;nominal=scale*(fixed_bytes+total-len(old_cp))
                if min(globalU,R.upper())-nominal<=best:continue
                work.charge(1,kind='event_cursor_width_tier');tiers+=1
                A=(1<<(7*wa))-1;B=(1<<(7*wb))-1
                Q=R.odds(A,B);U=None
                for q in Q:
                    r=point(q)
                    if r is None:continue
                    v,_=r;U=v[1] if U is None else max(U,v[1])
                # Cumulative rectangle raw optimum dominates all
                # exact-tier ratios; candidate possibly cheaper actual
                # primitive width, already priced actual above.
                if U is not None:upper=max(upper,U-nominal)
    except (Refused,MemoryError)as e:
        status='resource partial: '+str(e);upper=None if globalU is None else max(best,upper,globalU-cost0)
        return GateResult(winner,rate,best,upper,False,raw,fee0,cut,tiers,points,work.n-start,status)
    return GateResult(winner,rate,best,max(best,upper),True,raw,fee0,cut,tiers,points,work.n-start,status)

