"""Resource-qualified original-vs-pooled APQ score certificate, no shadow
original posterior or histogram. Fixed pool from common reset only."""
from fractions import Fraction as F
from collections import Counter
from bank_layout_codec import width

def clamp(x,l,h):return min(max(x,l),h)
def component(a,b,nS,cS,nlo,nhi):
    a,b=F(a),F(b);assert 0<a<=b and 0<=cS<=nS and 0<=nlo<=nhi<=nS
    nu=clamp(cS,nlo,nhi);nl=clamp(nS-cS,nlo,nhi)
    return (a+max(0,cS-nS+nl))/(b+nl),(a+min(cS,nu))/(b+nu)
def envelope(pars,nS,cS,nlo,nhi,D,weights=None):
    # pars: (a,b) count experts or (p,) exogenous proper providers.
    L=[];H=[]
    for v in pars:
        if len(v)==1:l=h=F(v[0]);assert 0<l<=1
        else:l,h=component(*v,nS,cS,nlo,nhi)
        L.append(l);H.append(h)
    J=len(L);assert D>=J>=1
    if weights is not None:
        assert len(weights)==J and min(weights)>0 and sum(weights)==D
        return sum(w*x for w,x in zip(weights,L))/D,sum(w*x for w,x in zip(weights,H))/D
    return (sum(L)+(D-J)*min(L))/D,(sum(H)+(D-J)*max(H))/D
def original_bounds(pars,nS,cS,nlo,nhi,D,prior,pooled_prob,fixed_from_reset=True,weights=None):
    p=F(pooled_prob);assert 0<p<=1
    if fixed_from_reset and nlo==nhi==nS:
        # All earlier visited source events in this pooled bank were from
        # this q. Same frozen prior and exact observed ticket chronology.
        return p,p
    if fixed_from_reset and nlo==nhi==0:weights=prior
    return envelope(pars,nS,cS,nlo,nhi,D,weights)

class Totals:
    """Retain only chosen exact original q visit totals, not C_q(y), W_q.
    No selection prior. Unknown q uses [0,n_S]. Horizon cap is declared."""
    def __init__(self,K,H,selected=None):
        assert K>=1 and H>=0;self.K=K;self.H=H;self.cw=width(H);self.t=0
        if selected is None:self.all=True;self.mask=b'';self.R=K
        else:
            self.all=False;S=tuple(sorted(set(selected)));assert all(0<=q<K for q in S)
            self.mask=sum(1<<q for q in S).to_bytes((K+7)//8,'little');self.R=len(S)
        self.buf=bytearray(self.R*self.cw)
    def rank(self,q):
        assert 0<=q<self.K
        if self.all:return q
        b=int.from_bytes(self.mask,'little')
        return (b&((1<<q)-1)).bit_count() if b>>q&1 else None
    def get(self,q):
        j=self.rank(q)
        if j is None:return None
        p=j*self.cw;return int.from_bytes(self.buf[p:p+self.cw],'little')
    def bounds(self,q,nS,single=False):
        if single:return nS,nS
        n=self.get(q)
        if n is None:return 0,nS
        assert 0<=n<=nS;return n,n
    def observe(self,q):
        if self.t>=self.H:raise ValueError('declared total-counter horizon')
        j=self.rank(q)
        if j is not None:
            n=self.get(q)+1;p=j*self.cw;self.buf[p:p+self.cw]=n.to_bytes(self.cw,'little')
        self.t+=1
    def ledger(self):return dict(counter_bytes=len(self.buf),index_bytes=len(self.mask),rows=self.R,horizon=self.H)

def floor_log2(x):
    x=F(x);assert x>0;a,b=x.numerator,x.denominator;e=a.bit_length()-b.bit_length()
    if e>=0:
        if a<(b<<e):e-=1
    elif (a<<(-e))<b:e-=1
    return e
def ln_interval(x,m):
    # x in [1,2], z in [0,1/3]. Positive Taylor series and exact tail bound.
    assert 1<=x<=2
    z=(x-1)/(x+1);z2=z*z;p=z;s=F(0)
    for k in range(m):s+=2*p/(2*k+1);p*=z2
    return s,s+2*p/((2*m+1)*(1-z2))
def ceil_f(x):return -((-x.numerator)//x.denominator)
class LogBounds:
    """Outward integer scaled log2 of positive rationals; fixed mantissa
    and convergent rational series, without large input-power products.
    Resolution explicit from caller; log bits and scratch charged."""
    def __init__(self,frac_bits):
        assert isinstance(frac_bits,int)and frac_bits>=0
        self.b=frac_bits;self.S=1<<frac_bits;self.p=frac_bits+3
        # Atanh tail at z=1/3. Derive term count from requested precision.
        m=1
        while F(2,3**(2*m+1)*(2*m+1))*F(9,8)>F(1,1<<self.p):m+=1
        self.m=m;self.L2,self.H2=ln_interval(F(2),m);self.stat=Counter()
    @classmethod
    def for_horizon(cls,H,rounding_error_bits):
        # At most two scaled ticks per endpoint per factor; request total
        # width inflation <= rounding_error_bits across known horizon H.
        e=F(rounding_error_bits);assert H>=0 and e>0
        target=max(1,ceil_f(F(4*H)/e));return cls((target-1).bit_length())
    def interval(self,x):
        x=F(x);e=floor_log2(x);a=x.numerator;b=x.denominator;k=self.p-e
        if k>=0:a<<=k
        else:b<<=-k
        u,r=divmod(a,b);v=u+bool(r);assert (1<<self.p)<=u<=v<=1<<(self.p+1)
        if u==v==1<<self.p:return e*self.S,e*self.S
        l,_=ln_interval(F(u,1<<self.p),self.m);_,h=ln_interval(F(v,1<<self.p),self.m)
        lo=e*self.S+(l*self.S/self.H2).__floor__()
        hi=e*self.S+ceil_f(h*self.S/self.L2)
        assert hi-lo<=2
        self.stat['calls']+=1;self.stat['max_input_bits']=max(self.stat['max_input_bits'],x.numerator.bit_length(),x.denominator.bit_length())
        return lo,hi
class PathLedger:
    """Cumulative original-vs-pooled loss log2(P_original/P_pool). Only
    two additive integers retained, no exact trajectory or giant products."""
    def __init__(self,frac_bits):
        self.log=LogBounds(frac_bits);self.lo=self.hi=0;self.t=0;self.equal=0
    def add(self,L,U,p):
        L,U,p=F(L),F(U),F(p);assert 0<L<=U<=1 and 0<p<=1
        if L==U==p:self.equal+=1
        else:
            a,_=self.log.interval(L/p);_,b=self.log.interval(U/p);self.lo+=a;self.hi+=b
        self.t+=1
    def ledger(self):return dict(scale=self.log.S,lower=self.lo,upper=self.hi,events=self.t,equality_events=self.equal,log_terms=self.log.m,log_stat=dict(self.log.stat))

def before_byte(rows,nS,nlo,nhi,D,prior,log,fixed_from_reset=True):
    """Causal all-output worst-case bound BEFORE seeing next raw byte.
    Each row = (pars_for_y, pooled_count_y, positive pooled_prob_y).
    Complete declared alphabet required; using only realized y would not
    justify a prequential policy switch. Returns max ratio and log upper."""
    assert rows
    R=F(0);mass=F(0)
    for pars,c,p in rows:
        p=F(p);mass+=p
        _,U=original_bounds(pars,nS,c,nlo,nhi,D,prior,p,fixed_from_reset)
        R=max(R,U/p)
    assert mass==1 and R>0
    return R,log.interval(R)[1]
