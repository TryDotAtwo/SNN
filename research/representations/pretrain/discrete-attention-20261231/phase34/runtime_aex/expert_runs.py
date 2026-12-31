"""Menu-independent run sufficient statistics for causal alpha/beta experts.
p_j(y)=(alpha B(y)+c(y)+beta C(y))/(alpha+n+beta N).
All alpha>0, beta>=0, common fixed positive B, observed exogenous counts.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from math import prod
from expert_dyadic import Arithmetic,Box,Limit

def prior(v):
    v=tuple(map(F,v));assert v and all(x>=0 for x in v)and sum(v)==1;return v
def experts(E):
    E=tuple((F(a),F(b))for a,b in E);assert E and all(a>0 and b>=0 for a,b in E);return E
def append_run(L,k,d):
    assert isinstance(k,int)and isinstance(d,int)and k>=0 and d>=0
    if L:
        a,b,m=L[-1];assert a+m==k and b<=d
        if b==d:L[-1]=(a,b,m+1);return
    L.append((k,d,1))

class Runs:
    def __init__(self,B,keep_external=True):
        self.B=prior(B);assert all(x>0 for x in self.B)
        self.n=0;self.c=[0]*len(self.B);self.start_n=0;self.start_c=tuple(self.c);self.keep_external=keep_external
        self.den=[];self.num=[[]for _ in self.B]
    def reset_projective(self):
        """Only after caller proves all relevant earlier odds equal.
        Retain actual exogenous counts and start indices, erase odds history.
        """
        self.start_n=self.n;self.start_c=tuple(self.c);self.den.clear();self.num=[[]for _ in self.B]
    def observe(self,y,N,C):
        assert len(C)==len(self.c) and isinstance(y,int)and 0<=y<len(C)
        assert isinstance(N,int)and N>=self.n and C[y]>=self.c[y]
        if self.keep_external:
            append_run(self.den,self.n,N-self.n)
            append_run(self.num[y],self.c[y],C[y]-self.c[y])
        self.n+=1;self.c[y]+=1
    def vector(self,E,N,C):
        assert N>=self.n and len(C)==len(self.c)and sum(C)==N and all(isinstance(x,int)and x>=y for x,y in zip(C,self.c))
        out=[]
        for a,b in E:
            z=a+self.n+b*N
            r=tuple((a*p+c+b*d)/z for p,c,d in zip(self.B,self.c,C))
            assert all(x>0 for x in r)and sum(r)==1;out.append(r)
        return tuple(out)
    def one_factor(self,E,y,N,C):
        # Exact current observed factor; no full alphabet distribution needed.
        return tuple((a*self.B[y]+self.c[y]+b*C[y])/(a+self.n+b*N)for a,b in E)
    @staticmethod
    def shift(E,B,k,d):
        a,b=E;return k+(a*B+b*d)/(1+b)
    def ranges(self,E):
        """Absolute evidence rising factors with signed multiplicity ±1.
        Common factor (1+beta)^n canceled exactly. For beta=0 use only counts.
        """
        a,b=E
        if not b:
            for y,k in enumerate(self.c):
                j=self.start_c[y]
                if k>j:yield a*self.B[y]+j,k-j,1
            if self.n>self.start_n:yield a+self.start_n,self.n-self.start_n,-1
            return
        assert self.keep_external,"external history not retained for beta>0"
        for y,L in enumerate(self.num):
            for k,d,m in L:yield self.shift(E,self.B[y],k,d),m,1
        for k,d,m in self.den:yield self.shift(E,F(1),k,d),m,-1
    def pairs(self,E,R):
        """Paired rising factors for evidence ratio E/R on same causal route."""
        if E==R:return
        if not E[1]and not R[1]:
            for y,k in enumerate(self.c):
                j=self.start_c[y]
                if k>j:yield E[0]*self.B[y]+j,R[0]*self.B[y]+j,k-j
            if self.n>self.start_n:yield R[0]+self.start_n,E[0]+self.start_n,self.n-self.start_n
            return
        assert self.keep_external
        for y,L in enumerate(self.num):
            for k,d,m in L:yield self.shift(E,self.B[y],k,d),self.shift(R,self.B[y],k,d),m
        for k,d,m in self.den:yield self.shift(R,F(1),k,d),self.shift(E,F(1),k,d),m
    def key(self,E,R):
        if E==R:return ()
        return range_key(list(self.ranges(E))+[(a,n,-s)for a,n,s in self.ranges(R)])
    def footprint(self):
        return dict(local_count_symbols=sum(bool(x)for x in self.c),
                    denominator_runs=len(self.den),numerator_runs=sum(map(len,self.num)),
                    observations=self.n,retained_odds_observations=self.n-self.start_n,keep_external=self.keep_external)

def range_key(ranges):
    """Exact signed overlap cancellation of arithmetic-progression factors.
    Group by fractional part and interval-sweep integer indices.
    Key equality is sufficient, not necessary, for exact product equality.
    """
    G=defaultdict(Counter)
    for x,n,s in ranges:
        x=F(x);assert x>0 and isinstance(n,int)and n>=0 and isinstance(s,int)
        if not n or not s:continue
        k=x.numerator//x.denominator;f=x-k
        G[f][k]+=s;G[f][k+n]-=s
    Z=[]
    for f,T in sorted(G.items()):
        c=0;last=None
        for k,w in sorted((k,w)for k,w in T.items()if w):
            if c and last is not None and k>last:
                # The unit factor 1 contributes exactly no weight.
                a=last
                if not f and a==1:a+=1
                if k>a:Z.append((f,a,k-a,c))
            c+=w;last=k
        assert not c
    return tuple(Z)

def int_progression(a,b,n):
    # Exact divide/conquer integer product; no per-factor Fraction gcd.
    if not n:return 1
    if n==1:return a
    m=n//2
    return int_progression(a,b,m)*int_progression(a+b*m,b,n-m)
def rising(x,n):
    x=F(x);assert x>0 and n>=0
    return F(int_progression(x.numerator,x.denominator,n),x.denominator**n)
def exact_key(K):
    z=F(1)
    for f,k,n,m in K:z*=rising(f+k,n)**m
    return z
def key_size(K):
    """Upper bound on expanded numerator/denominator bits before rational
    cancellation, plus abstract direct product operation count.
    """
    a=b=1;ops=0
    for f,k,n,m in K:
        x=f+k;u=(x.numerator+(n-1)*x.denominator).bit_length()*n*abs(m)
        v=x.denominator.bit_length()*n*abs(m)
        if m<0:u,v=v,u
        a+=u;b+=v;ops+=max(0,n-1)+2*abs(m).bit_length()+1
    return a,b,ops

def paired_block(a,b,n,A,target=None):
    """Exact enclosures of (a)_n/(b)_n using symmetric pairs.
    If target given, recursively refine if m*(u/l-1)>target.
    target=2^-p means block-shape uncertainty comparable to p-bit rounding
    (when m*delta<1, (1+delta)^m<=1/(1-m*delta)).
    """
    a,b=F(a),F(b);assert a>0 and b>0 and n>=0
    A.charge('block_nodes')
    if a==b or not n:return A.one
    if n<=2:return A.exact(prod((a+i)/(b+i)for i in range(n)))
    c=F(n-1,2);r=(a+c)/(b+c)
    u=a*(a+n-1)/(b*(b+n-1));v=r*r
    l,h=min(u,v),max(u,v);m=n//2
    if target is not None and m*(h/l-1)>target:
        k=n//2
        return A.mul(paired_block(a,b,k,A,target),paired_block(a+k,b+k,n-k,A,target))
    A.log['bounded_run_terms']+=n
    x,y=A.exact(l),A.exact(h);z=A.power(Box(x.lo,y.hi),m)
    return A.mul(z,A.exact(r))if n%2 else z

