"""Exact rational finite-Hankel-rank relative kernel classifier.
Input finite rational linear realization (possibly signed), or
certified dimension-bound sequence windows. No finite sample proof of
global positivity; theorem assumes nonnegative kernel on all lags.
"""
from collections import defaultdict
from fractions import Fraction as F
from math import isqrt,lcm
from time import perf_counter
import pretrain_native_fresh_lexical_20261231 as L

def frac(x):
    if isinstance(x,F):return x
    if type(x) is int:return F(x)
    raise ValueError('explicit rational data')
def row(v,n):
    D=defaultdict(F)
    for i,w in v:
        if type(i) is not int or not 0<=i<n:raise ValueError('coordinate')
        D[i]+=frac(w)
    return tuple(sorted((i,w) for i,w in D.items() if w))
class Realization:
    def __init__(self,P,U,R,prior,nonnegative_contract=False):
        self.n=len(P);self.P=tuple(row(v,self.n) for v in P);self.U=tuple(row(v,self.n) for v in U);self.R=tuple(row(v,self.n) for v in R)
        self.prior=tuple(tuple(frac(x) for x in v) for v in prior)
        if not self.U or not self.R or len(self.prior)!=len(self.R) or not self.prior[0] or any(len(v)!=len(self.prior[0]) or any(x<=0 for x in v) for v in self.prior):raise ValueError('finite domains/positive prior')
        self.K=len(self.U);self.Q=len(self.R);self.A=len(self.prior[0]);self.positive_by_representation=all(w>0 for V in (self.P,self.U,self.R) for v in V for i,w in v)
        if not self.positive_by_representation and not nonnegative_contract:raise ValueError('signed realization requires external all-lag nonnegativity contract')
        self.contract=bool(nonnegative_contract or self.positive_by_representation)
    def windows(self):
        """Exact first 2n values per scalar sequence for known n-state
        realization; verification of recurrence uses actual finite
        dimension bound, not universal inference from observations."""
        t=perf_counter();S=[[[] for k in self.U] for q in self.R];ops=0;peak=0
        for k,u in enumerate(self.U):
            v=dict(u)
            for d in range(2*self.n):
                for q,r in enumerate(self.R):
                    x=sum((w*v.get(i,F(0)) for i,w in r),F(0));ops+=2*len(r)
                    if x<0:raise ValueError('negative observed kernel contradicts contract')
                    S[q][k].append(x)
                if d+1<2*self.n:
                    z=defaultdict(F)
                    for i,w in v.items():
                        if w:
                            for j,p in self.P[i]:z[j]+=w*p;ops+=2
                    v={j:x for j,x in z.items() if x}
                    peak=max(peak,sum(abs(x.numerator).bit_length()+x.denominator.bit_length() for x in v.values()))
        return tuple(tuple(tuple(a) for a in v) for v in S),dict(window_terms=2*self.n*self.K*self.Q,scalar_ops=ops,peak_sparse_vector_integer_bits=peak,seconds=perf_counter()-t)

def min_poly(sequences,n):
    """Exact first dependence of n-row Hankel columns, concatenated
    across sequences. Caller GUARANTEES annihilator degree <=n from
    actual realization. First n residual zeros imply all lags by
    original recurrence/Cayley-Hamilton. Monic x^r + ... coefficients
    low-to-high. No positivity assertion from this finite check."""
    if type(n) is not int or n<0 or any(len(v)<2*n for v in sequences):raise ValueError('known dimension window')
    sequences=tuple(tuple(frac(x) for x in v[:2*n]) for v in sequences);E={};ops=0;t=perf_counter()
    for j in range(n+1):
        v=[x for S in sequences for x in S[j:j+n]];p=[F(0)]*j+[F(1)]
        for i,(a,b) in sorted(E.items()):
            c=v[i]
            if not c:continue
            for h,x in enumerate(a):
                if x:v[h]-=c*x;ops+=2
            for h,x in enumerate(b):
                if x:p[h]-=c*x;ops+=2
        i=next((i for i,x in enumerate(v) if x),None)
        if i is None:
            assert p[-1]==1
            # Explicit complete window verification, not a fitted
            # recurrence validity claim beyond supplied dimension bound.
            for S in sequences:
                if any(sum((a*S[k+h] for h,a in enumerate(p)),F(0)) for k in range(n)):raise ArithmeticError('annihilator verification')
            return tuple(p),dict(degree=j,scalar_elimination_ops=ops,basis_records=sum(len(a)+len(b) for a,b in E.values()),seconds=perf_counter()-t)
        c=v[i];a=tuple(x/c for x in v);b=tuple(x/c for x in p);ops+=len(v)+len(p);E[i]=(a,b)
    raise ValueError('declared dimension bound violated')

def divisors(n):
    a=[]
    for x in range(1,isqrt(n)+1):
        if n%x==0:
            a.append(x)
            if x*x!=n:a.append(n//x)
    return tuple(sorted(a))
def mobius(n):
    t=2;s=1
    while t*t<=n:
        if n%t==0:
            n//=t;s=-s
            if n%t==0:return 0
        t+=1
    return -s if n>1 else s
def cyclotomic(m,d):
    if m==1:return (-1,1),0
    # Truncated product (1-z^a)^mu(m/a) through exact degree phi(m).
    # Formal power series multiplication/division, not numerical roots.
    v=[1]+[0]*d;ops=0
    for a in divisors(m):
        if a>d:break
        mu=mobius(m//a)
        if mu==1:
            for j in range(d,a-1,-1):v[j]-=v[j-a];ops+=1
        elif mu==-1:
            for j in range(a,d+1):v[j]+=v[j-a];ops+=1
    if v[-1]!=1:raise ArithmeticError('cyclotomic monic')
    return tuple(v),ops
def divide_monic(a,b):
    d=len(a)-len(b)
    if d<0:return None,0
    R=list(a);Q=[0]*(d+1);ops=0
    for i in range(d,-1,-1):
        x=R[i+len(b)-1];Q[i]=x
        if x:
            for j,y in enumerate(b):
                if y:R[i+j]-=x*y;ops+=2
    return (tuple(Q) if not any(R) else None),ops
def classify(p,max_order_scan=None,max_poly_ops=None):
    """Sharp trichotomy conditional on MINIMAL monic rational recurrence
    and nonnegative kernel/full exact probability consumer.
    All root tests exact. Integer p with remaining noncyclotomic factor
    necessarily Archimedean bad by Kronecker, no tolerance."""
    t=perf_counter();p=tuple(frac(x) for x in p);n=len(p)-1
    if n<0 or p[-1]!=1:raise ValueError('monic recurrence')
    bad=next(((i,x) for i,x in enumerate(p) if x.denominator!=1),None)
    if bad:return dict(memory='linear',place='nonarchimedean',nonintegral_coefficient=bad,degree=n,seconds=perf_counter()-t)
    a=tuple(int(x) for x in p);e=0
    while len(a)>1 and not a[0]:a=a[1:];e+=1
    if len(a)==1:return dict(memory='constant',zero_multiplicity=e,cyclotomic=(),degree=n,seconds=perf_counter()-t)
    # phi(m)^2 >= m/2 by prime-power product. Finite order bound on
    # any cyclotomic factor, even repeated/non-squarefree p.
    N=2*(len(a)-1)**2
    if max_order_scan is not None and N>max_order_scan:raise L.Limit('cyclotomic order scan cap')
    phi=list(range(N+1));sieve=0
    for i in range(2,N+1):
        if phi[i]==i:
            for j in range(i,N+1,i):phi[j]-=phi[j]//i;sieve+=1
    out=[];ops=0;tested=0
    for m in range(1,N+1):
        if len(a)==1:break
        d=phi[m]
        if not 0<d<=len(a)-1:continue
        b,z=cyclotomic(m,d);ops+=z;tested+=1;c=0
        while len(a)>=len(b):
            q,z=divide_monic(a,b);ops+=z
            if max_poly_ops is not None and ops>max_poly_ops:raise L.Limit('cyclotomic arithmetic cap')
            if q is None:break
            a=q;c+=1
        if c:out.append((m,c))
    good=len(a)==1
    return dict(memory='logarithmic' if good else 'linear',place=None if good else 'archimedean',
                degree=n,zero_multiplicity=e,cyclotomic=tuple(out),remainder=tuple(a),order_scan_bound=N,sieve_updates=sieve,
                tested_cyclotomics=tested,poly_ops=ops,seconds=perf_counter()-t)

class Analysis:
    def __init__(self,M,max_order_scan=None,max_poly_ops=None):
        self.M=M;self.S,self.windows_stats=M.windows();Seq=tuple(v for qq in self.S for v in qq)
        self.p,self.recurrence=min_poly(Seq,M.n)
        try:self.g=classify(self.p,max_order_scan,max_poly_ops)
        except L.Limit as e:self.g=dict(memory='unknown',reason=str(e))
        self.bad_pair=None
        if self.g['memory']=='linear':
            # A bad factor of the common minimal polynomial must occur
            # in one scalar minimal polynomial (LCM property). Identify
            # one exact scalar witness; no observed prefix fitting.
            for q in range(M.Q):
                for k in range(M.K):
                    p,s=min_poly((self.S[q][k],),M.n)
                    # Common bad class already exact; scalar witness can
                    # use the same finite bound (<=common degree) but
                    # if a tighter caller arithmetic cap interrupts,
                    # report witness unavailable rather than misclassify.
                    try:g=classify(p,max_order_scan,max_poly_ops)
                    except L.Limit:continue
                    if g['memory']=='linear':
                        self.bad_pair=dict(query=q,key=k,polynomial=p,classification=g,recurrence=s);break
                if self.bad_pair is not None:break
            if self.bad_pair is None and max_order_scan is None and max_poly_ops is None:raise ArithmeticError('common vs scalar minimal polynomial')
    def report(self):return dict(original_dimension=self.M.n,common_minimal=self.p,classification=self.g,windows=self.windows_stats,recurrence=self.recurrence,
                                 bad_pair=self.bad_pair,positive_by_representation=self.M.positive_by_representation,
                                 nonnegative_contract=self.M.contract)
