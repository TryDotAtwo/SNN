"""Agnostic predictable raw gain confidence, actual prefix-free code
complexity, no true-model-class assumption. Exact rational directed
score ledger with adaptive dyadic concentration parameter priced by
its actual prefix-free exponent record. No source replay for λ choice.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from raw_predictive_certify import uv,blob,wireq,interval,positive_threshold

def signed(k):return 2*k if k>=0 else -2*k-1
def fee(k):return 8*len(uv(signed(k)))
def p2(k):return F(1<<k)if k>=0 else F(1,1<<(-k))
def floor_log2(q):
    q=F(q)
    if q<=0:raise ValueError("positive")
    n,d=q.numerator,q.denominator;j=n.bit_length()-d.bit_length()
    if (n<d<<j if j>=0 else n<<(-j)<d):j-=1
    return j
def ceil_log2(q):
    j=floor_log2(q);return j if F(q)==p2(j)else j+1
def penalty(k,V,c):
    q=p2(k);return q*V/8+F(c+fee(k))/q
def best_parameter(V,c):
    """Global exact minimum over all integer exponents λ=2^k with
    actual ULEB exponent-code prior. Incumbent k0 bounds finite range;
    on each constant-code-width plateau test two neighboring dyadics
    to continuous optimum. No arbitrary finite lambda menu."""
    V=F(V)
    if V<0 or type(c)!=int or c<=0:raise ValueError("confidence contract")
    if not V:return None,F(0),0
    best=(penalty(0,V,c),0);P=best[0];lo=ceil_log2(F(c+8)/P);hi=floor_log2(8*P/V)
    if not lo<=0<=hi:raise RuntimeError("positive incumbent range")
    trials=0
    def visit(a,b,width):
        nonlocal best,trials
        a=max(lo,a);b=min(hi,b)
        if a>b:return
        j=floor_log2(F(8*(c+8*width))/V)//2
        for k in sorted({max(a,min(b,j)),max(a,min(b,j+1))}):
            trials+=1;z=penalty(k,V,c)
            if (z,abs(k),k)<(best[0],abs(best[1]),best[1]):best=(z,k)
    B=max(len(uv(signed(lo))),len(uv(signed(hi))))
    for w in range(1,B+1):
        low=0 if w==1 else 1<<(7*(w-1));high=(1<<(7*w))-1
        # zigzag 2k for k>=0, 2|k|−1 for k<0.
        visit((low+1)//2,high//2,w)
        visit(-(high+1)//2,-max(1,(low+2)//2),w)
    return best[1],best[0],trials

def log_ratio_bounds(B,Q,log,bits):
    """Actual positive base and candidate conditional probabilities
    enclosed BEFORE raw outcome. Finite log range requires positive
    lower support; otherwise explicit refusal or separate reserve."""
    b0,b1=interval(B);q0,q1=interval(Q)
    if not b0 or not q0:raise ValueError("finite proper gain range needs positive support")
    a=log(q0/b1,bits)[0];b=log(q1/b0,bits)[1];d=1<<bits
    return F(a,d),F(b,d)
def row_ranges(B,Q,log,bits):
    B=tuple(map(interval,B));Q=tuple(map(interval,Q))
    if not B or len(B)!=len(Q)or any(not sum(a for a,b in R)<=1<=sum(b for a,b in R)for R in (B,Q)):raise ValueError("actual proper row enclosures")
    R=tuple(log_ratio_bounds(b,q,log,bits)for b,q in zip(B,Q))
    return min(a for a,b in R),max(b for a,b in R),R
@dataclass(frozen=True)
class Stat:
    lo:F=F(0);hi:F=F(0);V:F=F(0);count:int=0
    def step(self,r,z):
        a,b=r;c,d=z
        if a>b or c>d or max(a,c)>min(b,d):raise ValueError("actual observed gain enclosure")
        return Stat(self.lo+max(a,c),self.hi+min(b,d),self.V+(b-a)**2,self.count+1)
class Ledger:
    """Each CP is literally declared fixed causal predictor (including
    online training algorithm if used). B is known independently or
    part of same actual coded pair. Universal length-framing prior on
    raw CP bytes fixed in advance, not a code assigned post hoc.
    Every selected gain interval issued predictably before outcome.
    """
    def __init__(self,codes,delta):
        C=tuple(map(bytes,codes))
        if not C or len(set(C))!=len(C):raise ValueError("actual distinct CPs")
        self.ids=tuple(sha256(w).digest()for w in C);self.lengths=tuple(8*len(blob(w))for w in C);self.delta=F(delta);self.K=positive_threshold(self.delta);self.A=[Stat()for w in C];self.pending=None
    @staticmethod
    def bounds(R):
        a,b=map(F,R)
        if a>b:raise ValueError("predictable gain range")
        return a,b
    def issue(self,ranges):
        if self.pending is not None:raise ValueError("one causal outcome/window")
        P={i:self.bounds(r)for i,r in ranges.items()}
        if any(type(i)!=int or not 0<=i<len(self.A)for i in P):raise ValueError("actual coded candidate")
        self.pending=P
    def settle(self,observed):
        if self.pending is None or set(observed)!=set(self.pending):raise ValueError("settle every issued model, no selective outcome omission")
        A=list(self.A)
        for i,R in self.pending.items():A[i]=A[i].step(R,self.bounds(observed[i]))
        self.A=A;self.pending=None
    def confidence(self,i):
        S=self.A[i];k,p,trials=best_parameter(S.V,self.lengths[i]+self.K)
        return dict(model=i,observed_gain_bits=(S.lo,S.hi),predictable_expected_gain_lower=S.lo-p,
            confidence_penalty_bits=p,variance_range_budget=S.V,selected_dyadic_exponent=k,parameter_trials=trials,
            code_prior_bits=self.lengths[i],count=S.count,delta=self.delta)
    def wire_state(self):
        z=b'RGL1'+uv(len(self.A))+wireq(self.delta)+uv(self.K)
        for h,L,S in zip(self.ids,self.lengths,self.A):z+=h+uv(L)+wireq(S.lo)+wireq(S.hi)+wireq(S.V)+uv(S.count)
        if self.pending is None:return z+b'\0'
        return z+b'\1'+uv(len(self.pending))+b''.join(uv(i)+wireq(a)+wireq(b)for i,(a,b)in sorted(self.pending.items()))
    def report(self):
        return dict(models=len(self.A),actual_external_framed_cp_bytes=sum(self.lengths)//8,named_state_bytes=len(self.wire_state()),
            scope='predictable cumulative source advantage, not target correctness',results=tuple(self.confidence(i)for i in range(len(self.A))))

