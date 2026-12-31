"""Resource-adaptive global positive evidence bounds for independent
latent observed-event effect coins and overlapping raw read factors.
KEL specialization computes exact local moments by latest-write status
polynomials, never multiplies independent per-read posterior scores.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from math import comb
from reward_transducer_search import Refuse
from keyed_observed_chart import Read,Write,signed_log
import causal_keyed_writer as K

def plus(A,B):
    n=max(len(A),len(B));return tuple((A[i]if i<len(A)else 0)+(B[i]if i<len(B)else 0)for i in range(n))
def conv(A,B,C):
    R=[0]*(len(A)+len(B)-1)
    for i,a in enumerate(A):
        if a:
            for j,b in enumerate(B):
                if b:C.charge();R[i+j]+=a*b
    return tuple(R)
def status(H,C):
    """H chronological bool matches for one key's actual prior write
    events. Coefficients count subsets with k skips. Latest successful
    write j forces m−1−j later skips, itself present, earlier free."""
    m=len(H);A=[[0]*(m+1)for _ in range(3)];A[0][m]=1
    for j,hit in enumerate(H):
        d=m-1-j;s=1 if hit else 2
        for k in range(j+1):C.charge();A[s][d+k]+=comb(j,k)
    R=tuple(map(tuple,A))
    if any(sum(r[k]for r in R)!=comb(m,k)for k in range(m+1)):raise RuntimeError("status subset partition")
    return R

def split(B,x,C):
    """Exact de Casteljau restriction of standard Bernstein controls."""
    B=tuple(B);L=[B[0]];R=[B[-1]]
    while len(B)>1:
        C.charge(len(B)-1);B=tuple((1-x)*a+x*b for a,b in zip(B,B[1:]));L.append(B[0]);R.append(B[-1])
    return tuple(L),tuple(reversed(R))
def restrict(B,l,h,C):
    l,h=F(l),F(h)
    if not 0<=l<=h<=1:raise ValueError("actual skip interval")
    if l==1:return (B[-1],)
    A=B if l==0 else split(B,l,C)[1]
    return A if h==1 else split(A,(h-l)/(1-l),C)[0]
def value(B,x,C):
    return split(B,x,C)[0][-1]
@dataclass(frozen=True)
class Factor:
    scope:tuple
    histories:tuple # (actual rate, chronological observable match bits)
    old:F
    inverse:F
    upper:F
    lower:F

def factors(M,D,C):
    """Exact read factor dependencies from one fixed observed document.
    A Write.rows entry is ONE independent atomic module coin. Each
    read queries at most one key/module, so local key histories
    consume pairwise disjoint coin sets. Shared events across reads
    remain shared in scopes and are charged by generalized Holder."""
    H=defaultdict(list);out=[];n=0;last=dict(D.last)
    for e in D.events:
        C.charge()
        if isinstance(e,Write):
            for j,W in e.rows:
                for k,v in W:C.charge();H[k].append((n,v))
                n+=1
            continue
        A=[];E=set();N=Z=F(1);bmax=F(0);allrates=F(0)
        for j,key in e.keys:
            k=j,key;R=H.get(k,())
            if not R:continue
            C.charge(len(R));b=M.modules[j].rate;allrates+=b;bits=tuple(K.match(v,e.residual)for u,v in R);ids={u for u,v in R}
            if len(ids)!=len(R)or E&ids:raise ValueError("local coin scopes not independent")
            E.update(ids);A.append((b,bits));Z+=b
            if bits[-1]:N+=b*e.inverse
            if any(bits):bmax+=b
            if last[k]==e.at:H.pop(k,None)
        if not E:continue
        old=N/Z;upper=(1+bmax*e.inverse)/(1+bmax)/old;lower=1/((1+allrates)*old)
        out.append(Factor(tuple(sorted(E)),tuple(A),old,e.inverse,upper,lower))
    degree=Counter(u for a in out for u in a.scope)
    return tuple((a,max(degree[u]for u in a.scope))for a in out)

class Local:
    def __init__(self,F0,p,C,max_records=None,max_bits=None):
        self.F=F0;self.p=p;self.C=C;self.limbs=max_bits
        if type(p)!=int or p<1:raise ValueError("integer Holder exponent")
        G={(F(0),F(0)):(1,)};m=0
        for b,H in F0.histories:
            S=status(H,C);m+=len(H);Q={}
            for (z,n),A in G.items():
                for k,B in enumerate(S):
                    if not any(B):continue
                    C.charge();r=(z+(b if k else 0),n+(b if k==1 else 0));P=conv(A,B,C)
                    Q[r]=plus(Q[r],P)if r in Q else P
                    size=len(Q)*(m+1);C.charge(0,size)
                    if max_records is not None and size>max_records:raise Refuse("local moment polynomial records")
            G=Q
        self.degree=m;B=[F(0)]*(m+1);self.out=[]
        for (z,n),A in G.items():
            r=(1+F0.inverse*n)/(1+z)/F0.old
            if max_bits is not None and p*max(r.numerator.bit_length(),r.denominator.bit_length())>max_bits:raise Refuse("Holder power limb estimate")
            a=r**p;self.out.append((r,tuple(F(x,comb(m,k))for k,x in enumerate(A))))
            for k,x in enumerate(A):
                C.charge();B[k]+=a*x
                if max_bits is not None and max(B[k].numerator.bit_length(),B[k].denominator.bit_length())>max_bits:raise Refuse("local positive polynomial coefficient cap")
        self.B=tuple(x/comb(m,k)for k,x in enumerate(B))
        if self.B[0]!=1 or any(x<=0 for x in self.B)or any(sum(A[k]for r,A in self.out)!=1 for k in range(m+1)):raise RuntimeError("normalized local gate moment controls")
    def bound(self,l,h):
        return max(restrict(self.B,l,h,self.C))
    def jensen(self,x,bits):
        lo=hi=F(0)
        for r,A in self.out:
            p=value(A,x,self.C);a,b=signed_log(r,bits);lo+=p*a;hi+=p*b
        return lo.numerator//lo.denominator,-((-hi.numerator)//hi.denominator)

class Bound:
    """Every successful local moment consumes fractional capacity 1/p.
    On any local compilation cap, pointwise supremum is valid p=∞ and
    frees capacity; no unsafe marginal independence. Actual work sunk.
    No candidate raw result or sampler claimed."""
    def __init__(self,M,docs,C,*,max_local_records=None,max_bits=None):
        self.C=C;self.X=[];self.stats=Counter()
        for d in docs:
            for A,p in factors(M,d,C):
                try:
                    B=Local(A,p,C,max_local_records,max_bits);self.X.append((A,B));self.stats['moment_factors']+=1;self.stats['controls']+=len(B.B);self.stats['max_exponent']=max(self.stats['max_exponent'],p)
                except Refuse:self.X.append((A,None));self.stats['pointwise_fallback']+=1
    def log_upper(self,l,h,bits):
        total=0
        for A,B in self.X:
            self.C.charge()
            if B is None:total+=signed_log(A.upper,bits)[1];continue
            try:u=B.bound(l,h);p=B.p
            except Refuse:u=A.upper;p=1
            v=signed_log(u,bits)[1];t=-((-v)//p);w=signed_log(A.upper,bits)[1]
            total+=min(t,w) # replacing one factor by sup preserves inequality
        return total
    def jensen_lower(self,x,bits):
        q=F(x)
        if not 0<=q<=1:raise ValueError("actual skip probability")
        total=0
        for A,B in self.X:
            self.C.charge()
            if B is None:total+=signed_log(A.lower,bits)[0];continue
            try:a,b=B.jensen(q,bits);total+=a
            except Refuse:total+=signed_log(A.lower,bits)[0]
        return total

