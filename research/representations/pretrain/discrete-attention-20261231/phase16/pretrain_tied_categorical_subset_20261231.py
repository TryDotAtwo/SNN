"""Tied categorical logit edits: exact positive acceptable-subset objective.
Teacher-forced immutable rows; binary features may be sparse; no fit.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import gcd
from functools import reduce

def cmp(a,b):return (a>b)-(a<b)
def cmp_scaled(a,e,b,f):
    """Compare positive integer a*2^e with b*2^f, exponents may be signed."""
    assert a>0 and b>0
    k=a.bit_length()+e;l=b.bit_length()+f
    if k!=l:return cmp(k,l)
    if e<f:return -cmp_scaled(b,f,a,e)
    if e==f:return cmp(a,b)
    d=e-f;q=b>>d
    if a!=q:return cmp(a,q)
    # Compare low bits without materializing a shifted giant number.
    return -int((b & -b).bit_length()-1 < d)

def balanced(xs):
    a=list(xs)
    while len(a)>1:
        a=[a[i]*a[i+1] if i+1<len(a) else a[i] for i in range(0,len(a),2)]
    return a[0] if a else 1

def twos(a):
    assert a>0;k=(a&-a).bit_length()-1
    return a>>k,k

@dataclass(frozen=True)
class Row:
    e:tuple
    accepted:frozenset
    weights:tuple
    Z:int
    M:int
    scale:int
    def accepted_weight(self,a):return self.weights[a] if a in self.accepted else 0

def prepare_row(e,accepted):
    e=tuple(e);C=frozenset(accepted)
    assert e and all(isinstance(x,int) for x in e)
    assert C and all(isinstance(a,int) and 0<=a<len(e) for a in C)
    m=min(e);v=tuple(1<<(x-m) for x in e)
    Z=sum(v);M=sum(v[a] for a in C)
    return Row(e,C,v,Z,M,m)

class Head:
    def __init__(self,rows):
        # rows are (integer exponent vector, accepted action indices)
        self.rows=tuple(prepare_row(*x) for x in rows)
    def compile(self,incidence):
        """Sparse unique (row_idx, action_idx) pairs for one globally tied
        binary feature. Compile from current frozen exponents; rebuild after
        accepted modifications. Returns score-only histogram groups.
        """
        touched={};seen=set()
        for i,a in incidence:
            assert (i,a) not in seen
            seen.add((i,a));assert 0<=i<len(self.rows)
            r=self.rows[i];assert 0<=a<len(r.e)
            z,m=touched.get(i,(0,0));v=r.weights[a]
            touched[i]=(z+v,m+r.accepted_weight(a))
        H=Counter();flat=0
        for i,(z1,m1) in touched.items():
            r=self.rows[i];z0=r.Z-z1;m0=r.M-m1
            # Constant acceptable-event mass for every edit, including row-common shift.
            if m1*z0==m0*z1:flat+=1;continue
            g=gcd(gcd(z0,z1),gcd(m0,m1))
            H[(z0//g,z1//g,m0//g,m1//g)]+=1
        return Edit(tuple(sorted(H.items())),len(seen),len(touched),flat)

def shifted_pair(v0,v1,delta):
    # Clear common row factor, preserve exact normalization.
    return (v0<<max(-delta,0))+(v1<<max(delta,0))

def ratio_pair(h,delta):
    z0,z1,m0,m1=h
    Z=z0+z1;M=m0+m1
    Z1=shifted_pair(z0,z1,delta);M1=shifted_pair(m0,m1,delta)
    assert Z>0 and M>0 and Z1>0 and M1>0
    return M1*Z,Z1*M

def row_width(h,delta):
    """Safe unsigned sums and products bit budgets, no arithmetic overflow."""
    z0,z1,m0,m1=h
    shifts=(max(-delta,0),max(delta,0))
    def b(v):
        terms=[x.bit_length()+s for x,s in zip(v,shifts) if x]
        return max(terms)+(len(terms)-1).bit_length()
    z=(z0+z1).bit_length();m=(m0+m1).bit_length()
    zz,mm=b((z0,z1)),b((m0,m1))
    return dict(new_mass_bits=max(zz,mm),ratio_factor_bits=max(mm+z,zz+m))

@dataclass(frozen=True)
class Ledger:
    factors:tuple # (odd positive integer>1, nonzero signed multiplicity)
    exponent:int  # stripped powers of two; price not subtracted yet
    def bit_bounds(self):
        # Integer products for odd numerator/denominator; no giant computation.
        lo=[0,0];hi=[0,0]
        for a,m in self.factors:
            i=int(m<0);m=abs(m)
            lo[i]+=m*(a.bit_length()-1);hi[i]+=m*a.bit_length()
        return tuple(lo),tuple(hi)
    def exact(self,price_bits):
        a=balanced(v**m for v,m in self.factors if m>0)
        b=balanced(v**(-m) for v,m in self.factors if m<0)
        return cmp_scaled(a,self.exponent-price_bits,b,0)
    def fraction(self):
        a=balanced(v**m for v,m in self.factors if m>0)
        b=balanced(v**(-m) for v,m in self.factors if m<0)
        if self.exponent>=0:return F(a<<self.exponent,b)
        return F(a,b<<(-self.exponent))

@dataclass(frozen=True)
class Edit:
    hist:tuple
    incidences:int
    touched_rows:int
    invariant_rows:int
    def ledger(self,delta):
        c=Counter();k=0
        for h,m in self.hist:
            a,b=ratio_pair(h,delta);g=gcd(a,b);a//=g;b//=g
            a,x=twos(a);b,y=twos(b);k+=m*(x-y)
            if a>1:c[a]+=m
            if b>1:c[b]-=m
        return Ledger(tuple(sorted((a,m) for a,m in c.items() if m)),k)

    def row_interval(self,h,d0,d1):
        """Exact per-row likelihood gain bounds over integer d0<=d<=d1.
        Since incidence binary, row probability is fractional-linear monotone.
        Global product of mixed directions need not be monotone.
        """
        assert d0<=d1
        a=F(*ratio_pair(h,d0));b=F(*ratio_pair(h,d1))
        return min(a,b),max(a,b)
    def interval_upper(self,d0,d1):
        # Exact bound, may cost full integer product; used only if useful.
        R=F(1)
        for h,m in self.hist:R*=self.row_interval(h,d0,d1)[1]**m
        return R

@dataclass(frozen=True)
class Mant:
    m:int
    e:int
    def shifted(self,k):return Mant(self.m,self.e+k)

def round_mant(x,e,p,up):
    assert x>0 and p>=1
    k=max(0,x.bit_length()-p)
    if not k:return Mant(x,e)
    y=x>>k
    if up and (x&-x).bit_length()-1<k:y+=1
    if y.bit_length()>p:
        assert y==(1<<p)
        y>>=1;k+=1
    return Mant(y,e+k)

def mul(a,b,p,up):
    return round_mant(a.m*b.m,a.e+b.e,p,up)

def mul_power(base,m,p,up):
    a=round_mant(base,0,p,up);v=Mant(1,0)
    while m:
        if m&1:v=mul(v,a,p,up)
        m>>=1
        if m:a=mul(a,a,p,up)
    return v

def product_interval(factors,p):
    # factors iterable of (positive integer, positive multiplicity).
    l=u=Mant(1,0)
    for a,m in factors:
        l=mul(l,mul_power(a,m,p,False),p,False)
        u=mul(u,mul_power(a,m,p,True),p,True)
    return l,u

def certificate(L,price_bits,precisions=(),max_exact_bits=None):
    """Return {-1,0,+1,None} vs price_bits. None is budget/precision failure,
    NOT rejection. Caller supplied admissible precision widths in mantissa
    bits; each product requires up to twice p bits; actual costs charged.
    max_exact_bits bounds EACH fully expanded odd product by conservative
    bit bound (not total scratch/physical resources). None = unrestricted.
    """
    assert isinstance(price_bits,int)
    if not L.factors:return dict(sign=cmp(L.exponent,price_bits),backend='pure-power-two',mantissa_bits=0)
    (la,lb),(ua,ub)=L.bit_bounds();shift=L.exponent-price_bits
    A=tuple((a,m) for a,m in L.factors if m>0);B=tuple((a,-m) for a,m in L.factors if m<0)
    # Empty product exactly1. Otherwise product <=2^hi strictly because all factors <2^bitlen.
    if la+shift>=ub and B:return dict(sign=1,backend='bit-length',mantissa_bits=0)
    if ua+shift<=lb and A:return dict(sign=-1,backend='bit-length',mantissa_bits=0)
    # At least 1 bit for empty products.
    want=max(1,ua,ub)
    exact_allowed=max_exact_bits is None or want<=max_exact_bits
    widths=tuple(sorted(set(precisions)))
    assert all(isinstance(p,int) and p>=1 for p in widths)
    for p in widths:
        # If exact arithmetic fits same mantissa width, avoid redundant enclosure.
        if want<=p and exact_allowed:break
        l,u=product_interval(A,p);r,s=product_interval(B,p)
        l=l.shifted(shift);u=u.shifted(shift)
        if cmp_scaled(l.m,l.e,s.m,s.e)>0:return dict(sign=1,backend='outward-product',mantissa_bits=p)
        if cmp_scaled(u.m,u.e,r.m,r.e)<0:return dict(sign=-1,backend='outward-product',mantissa_bits=p)
        if cmp_scaled(l.m,l.e,u.m,u.e)==0 and cmp_scaled(r.m,r.e,s.m,s.e)==0:
            return dict(sign=cmp_scaled(l.m,l.e,r.m,r.e),backend='exact-mantissa',mantissa_bits=p)
    if exact_allowed:return dict(sign=L.exact(price_bits),backend='balanced-exact',mantissa_bits=want)
    return dict(sign=None,backend='unresolved',mantissa_bits=widths[-1] if widths else 0)

def batch(E,candidates,precisions=(),max_exact_bits=None):
    """candidates iterable of (global delta, exact incremental wire bits).
    Scores each against unchanged incumbent; not a joint multiple-coordinate update.
    """
    out=[]
    for d,b in candidates:
        L=E.ledger(d);r=certificate(L,b,precisions,max_exact_bits)
        out.append(dict(delta=d,price_bits=b,odd_factors=len(L.factors),power2=L.exponent,**r))
    return out

def direct(rows,incidence,delta):
    """Strong full row replay relative likelihood, test only."""
    active=set(incidence);P=F(1)
    for i,(es,C) in enumerate(rows):
        v=prepare_row(es,C);w=prepare_row([e+delta*((i,a) in active) for a,e in enumerate(es)],C)
        P*=F(w.M*v.Z,w.Z*v.M)
    return P

def controls():
    # Complete binary masks over three actions, varied signs and multiplicities;
    # plus cross-row grouping/cancellation and forced low-precision fallback.
    import itertools
    rows=[((-2,0,2),frozenset((0,1))),((1,-1,3),frozenset((2,))),((4,4,-4),frozenset((0,2)))]
    head=Head(rows);n=0;interval=Counter()
    for masks in itertools.product(range(8),repeat=3):
        inc=[(i,a) for i,m in enumerate(masks) for a in range(3) if m>>a&1]
        E=head.compile(inc)
        for d in (-2,-1,0,1,2):
            L=E.ledger(d);R=direct(rows,inc,d)
            assert L.fraction()==R
            for b in (-3,0,3):
                value=R/(F(2)**b);truth=cmp(value,1)
                for cap,ps in [(None,(4,8,16)),(4,(3,))]:
                    r=certificate(L,b,ps,cap);assert r['sign'] is None or r['sign']==truth
                    interval[r['backend']]+=1
                assert L.exact(b)==truth
                n+=1
    return dict(exact_ratio_price_controls=n,certificate_paths=dict(interval))


def compare_ledgers(A,price_A,B,price_B,precisions=(),max_exact_bits=None):
    H=Counter(dict(A.factors));H.subtract(dict(B.factors))
    L=Ledger(tuple(sorted((a,m) for a,m in H.items() if m)),A.exponent-B.exponent)
    return certificate(L,price_A-price_B,precisions,max_exact_bits)

def select_best(E,candidates,precisions=(),max_exact_bits=None):
    """Select exact best wire-priced candidate when comparisons resolve.
    Include (0,0) in candidates for explicit no-op. Input order tie break.
    A returned tentative winner is NOT globally certified if unresolved
    competitors remain. Accepting it against a no-op requires its own sign.
    """
    C=tuple(candidates);assert C
    L=[E.ledger(d) for d,b in C];best=0;unresolved=[]
    for i in range(1,len(C)):
        v=compare_ledgers(L[i],C[i][1],L[best],C[best][1],precisions,max_exact_bits)
        if v['sign'] is None:unresolved.append(i)
        elif v['sign']>0:best=i
    # All discarded candidates are <= a previous known best, hence <= final.
    # Unresolved remain uncertain; do not silently accept a global ranking.
    d,b=C[best];r=certificate(L[best],b,precisions,max_exact_bits)
    return dict(index=best,delta=d,price_bits=b,globally_certified=not unresolved,
                unresolved_indices=unresolved,vs_noop=r)

def initial_width(exponents):
    """Safe preallocation bound from row span and number of actions."""
    E=tuple(exponents);assert E
    return max(E)-min(E)+len(E).bit_length()


@dataclass(frozen=True)
class WeightedRow:
    e:tuple
    weights:tuple
    Z:int
    M:int  # integer weighted mass numerator using common reward denominator
    scale:int
    reward_num:tuple
    reward_den:int
    def accepted_weight(self,a):return self.weights[a]*self.reward_num[a]
    def probability(self):return F(self.M,self.reward_den*self.Z)

def prepare_weighted_row(e,rewards):
    """Fixed rational continuation/acceptance rewards, not edit-dependent."""
    from math import lcm
    e=tuple(e);r=tuple(rewards)
    assert len(e)==len(r) and e
    assert all(isinstance(x,(int,F)) for x in r)
    r=tuple(F(x) for x in r);assert all(0<=x<=1 for x in r) and any(r)
    base=prepare_row(e,range(len(e)))
    D=lcm(*(x.denominator for x in r));a=tuple(x.numerator*(D//x.denominator) for x in r)
    M=sum(w*v for w,v in zip(base.weights,a))
    return WeightedRow(e,base.weights,base.Z,M,base.scale,a,D)

class WeightedHead(Head):
    """Same exact tied edit ledger, fixed rational reward per allowed action.
    Can contract mixed hierarchical targets under a change confined to this
    head, with fixed downstream reward under that change. No independent
    latent path product when multiple dependent queries share edited feature.
    """
    def __init__(self,rows):self.rows=tuple(prepare_weighted_row(*x) for x in rows)
