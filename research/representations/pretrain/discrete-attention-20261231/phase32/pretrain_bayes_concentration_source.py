"""Exact finite concentration selection and true finite-alphabet Dirichlet hierarchy.
All state counts from strictly earlier observations. No corpus.
None denotes infinite concentration (flat: base only; hierarchy: shared θ0).
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from math import prod,factorial
import mixture_power as P

def rising(a,n):
    a=F(a);z=F(1)
    for j in range(n):z*=a+j
    return z
def rise_row(a,n):
    a=F(a);R=[F(1)]
    for j in range(n):R.append(R[-1]*(a+j))
    return R
def prob(B):
    B=tuple(map(F,B));assert B and all(x>=0 for x in B)and sum(B)==1;return B
def counts_ok(C,K):
    C=tuple(C);assert len(C)==K and all(isinstance(x,int)and x>=0 for x in C);return C
def alpha_grid(D,scale=1):
    """Declared integer ticket budget, scale in count units (must be priced).
    t/(D-t)*scale, including 0 and infinity endpoints.
    """
    scale=F(scale);assert isinstance(D,int)and D>0 and scale>0
    return [(t,None if t==D else scale*t/(D-t))for t in range(D+1)]
def predictive(C,B,alpha):
    B=prob(B);C=counts_ok(C,len(B));N=sum(C)
    assert alpha is None or F(alpha)>=0
    if alpha is None or not N:return B
    a=F(alpha)
    return tuple((a*b+n)/(a+N)for b,n in zip(B,C))
def realized(b,c,N,alpha):
    b=F(b);assert 0<=b<=1 and isinstance(c,int)and isinstance(N,int)and 0<=c<=N
    assert alpha is None or F(alpha)>=0
    if alpha is None or not N:return b
    a=F(alpha)
    return (a*b+c)/(a+N)
def flat_evidence(counts,B,alpha):
    """Likelihood of an ORDERED causal outcome path, not histogram probability.
    B[q] fixed conditional prior, q_t predictable and ignorable routing.
    """
    assert alpha is None or F(alpha)>=0
    z=F(1)
    for q,C in counts.items():
        a=prob(B[q]);C=counts_ok(C,len(a));N=sum(C)
        if not N:continue
        if alpha is None:z*=prod(x**n for x,n in zip(a,C))
        elif not alpha:
            I=[j for j,n in enumerate(C)if n]
            if len(I)>1:return F(0)
            z*=a[I[0]]
        else:z*=prod(rising(F(alpha)*x,n)for x,n in zip(a,C))/rising(alpha,N)
    return z

class FlatBank:
    """All concentration candidates from final count histograms, B fixed.
    Group repeated rising factorial factors using suffix count histograms.
    """
    def __init__(self,counts,B):
        H=defaultdict(Counter);T=Counter();S=Counter();Z=[];mixed=False
        self.ledger=Counter()
        for q,C in counts.items():
            b=prob(B[q]);C=counts_ok(C,len(b));N=sum(C)
            if not N:continue
            self.ledger['states']+=1;self.ledger['observations']+=N;T[N]+=1
            I=[y for y,n in enumerate(C)if n];self.ledger['observed_state_symbols']+=len(I)
            if len(I)>1:mixed=True
            else:Z.append((b[I[0]],1))
            for y,n in enumerate(C):
                if n:H[b[y]][n]+=1;S[b[y]]+=n
        self.inf=tuple(S.items());self.zero=((F(0),1),)if mixed else tuple(Z)
        self.num=[];self.den=[]
        def suffix(H):
            m=0;z=[]
            for j in range(max(H,default=0)-1,-1,-1):
                m+=H.get(j+1,0);z.append((j,m))
            return z
        for b,h in H.items():
            self.num.extend((b,j,m)for j,m in suffix(h))
        self.den=suffix(T)
        self.ledger['unique_num_factors']=len(self.num);self.ledger['unique_den_factors']=len(self.den)
    def terms(self,alpha):
        if alpha is None:return iter(self.inf)
        a=F(alpha);assert a>=0
        if not a:return iter(self.zero)
        return iter([(a*b+j,w)for b,j,w in self.num]+[(F(1)/(a+j),w)for j,w in self.den])
    def score(self,alpha,bits=0):return P.product(self.terms(alpha),bits)

class CausalBank:
    """Observed proper predictive factors when B_t may vary causally.
    NOT generally a static Dirichlet marginal; no final histogram sufficiency.
    rows=(actual realized B_t(y), earlier count_y, earlier total, multiplicity).
    """
    def __init__(self,rows):
        self.R=Counter()
        for b,c,n,w in rows:
            b=F(b);assert 0<=b<=1 and 0<=c<=n and isinstance(c,int)and isinstance(n,int)and isinstance(w,int)and w>0
            self.R[b,c,n]+=w
    def score(self,alpha,bits=0):
        return P.product(((realized(b,c,n,alpha),w)for (b,c,n),w in self.R.items()),bits)

def select(bank,menu,wire_bits,allowed=lambda key,alpha:True):
    """Exact finite menu full priced optimum, caller supplies actual code costs
    and feasible resource-domain rule. No arbitrary resource scalarization.
    """
    best=None;ans=None;n=0
    for key,a in menu:
        if not allowed(key,a):continue
        b=wire_bits(key,a);assert isinstance(b,int)and b>=0
        z=bank.score(a,b);n+=1
        if best is None or z>best:best,ans=z,(key,a,b)
    return best,ans,n

def conv(A,B,log=None):
    R=[F(0)]*(len(A)+len(B)-1)
    for i,a in enumerate(A):
        if not a:continue
        for j,b in enumerate(B):
            if b:R[i+j]+=a*b
    if log is not None:log['convolution_pairs']+=len(A)*len(B)
    return tuple(R)
def int_rising_poly_many(ns):
    """Each occupied cell contributes mandatory z. Store only residual
    polynomial after exact extraction of z^shift (not truncation)."""
    A=[1];shift=0
    for n in ns:
        if not n:continue
        shift+=1
        for r in range(1,n):
            R=[0]*(len(A)+1)
            for i,a in enumerate(A):R[i]+=r*a;R[i+1]+=a
            A=R
    return shift,tuple(A)
def rise_shift(a,shift,n):
    """Rising factorials from shifted index shift through shift+n."""
    a=F(a);R=[rising(a,shift)]
    for j in range(shift,shift+n):R.append(R[-1]*(a+j))
    return R
class Node:
    def __init__(self,coeff,left=None,right=None,y=None):
        self.c=coeff;self.left=left;self.right=right;self.y=y
def tree(Ps,log):
    T=[Node(p,y=y)for y,p in enumerate(Ps)]
    while len(T)>1:
        B=[]
        for j in range(0,len(T),2):
            if j+1==len(T):B.append(T[j]);continue
            a,b=T[j:j+2];B.append(Node(conv(a.c,b.c,log),a,b))
        T=B
    return T[0]
def reverse(node,u,mass,log):
    assert len(node.c)==len(u)
    if node.y is not None:
        mass[node.y]=sum(j*a*v for j,(a,v)in enumerate(zip(node.c,u)));return
    A,B=node.left,node.right
    x=tuple(sum(b*u[i+j]for j,b in enumerate(B.c))for i in range(len(A.c)))
    y=tuple(sum(a*u[i+j]for i,a in enumerate(A.c))for j in range(len(B.c)))
    log['reverse_pairs']+=2*len(A.c)*len(B.c)
    reverse(A,x,mass,log);reverse(B,y,mass,log)

class Hierarchy:
    """Finite alphabet true generative hierarchy:
    θ0~Dir(β B0), independent θ_q|θ0~Dir(α θ0).
    Positive B0 required (restrict alphabet to support otherwise).
    """
    def __init__(self,counts,B0,beta):
        self.B0=prob(B0);self.K=len(self.B0);self.beta=F(beta)
        assert self.beta>0 and all(x>0 for x in self.B0)
        self.b=tuple(self.beta*x for x in self.B0);self.C={q:counts_ok(c,self.K)for q,c in counts.items()}
        self.Nq=[sum(c)for c in self.C.values()if sum(c)]
        self.N=sum(self.Nq);self.M=len(self.Nq)
        self.global_counts=tuple(sum(c[y]for c in self.C.values())for y in range(self.K))
        self.log=Counter()
        # Symbol polynomials independent of α; alpha powers inserted once at evidence/read.
        S=[];self.shift=[]
        for y in range(self.K):
            ns=[c[y]for c in self.C.values()if c[y]]
            m,s=int_rising_poly_many(ns);R=rise_shift(self.b[y],m,len(s)-1)
            S.append(tuple(a*b for a,b in zip(s,R)));self.shift.append(m)
            self.log['symbol_coefficients']+=len(s)
        self.root=tree(S,self.log);self.H=self.root.c
        self.min_degree=sum(self.shift);self.residual_degree=self.N-self.min_degree
        assert len(self.H)==self.residual_degree+1 and self.H[0]>0
        self.rb=rise_shift(self.beta,self.min_degree,self.residual_degree+1)
        self.E=tuple(x/r for x,r in zip(self.H,self.rb))
        self.excess=self.min_degree-self.M
        assert self.excess>=0
        self.log.update(total=self.N,nonempty_states=self.M,min_tables=self.min_degree,
                        residual_degree=self.residual_degree,root_coefficients=len(self.H))
    def numerator_reduced(self,a):
        """F_N(a)/a^min_degree; all coefficients positive."""
        z=F(0)
        for x in reversed(self.E):z=z*a+x
        return z
    def numerator(self,a):
        return F(a)**self.min_degree*self.numerator_reduced(F(a))
    def evidence(self,a):
        if a is None:return self.E[-1]
        a=F(a);assert a>=0
        if not a:
            if self.excess:return F(0)
            return self.E[0]/prod(factorial(n-1)for n in self.Nq)
        # Common a factors cancel exactly, no unnecessary large monomials.
        return a**self.excess*self.numerator_reduced(a)/prod(rising(a+1,n-1)for n in self.Nq)
    def score(self,a,bits=0):
        assert a is None or F(a)>=0
        if a is None or not a:return P.product(((self.evidence(a),1),),bits)
        a=F(a)
        return P.product([(self.numerator_reduced(a),1),(a,self.excess)]+[(1/rising(a+1,n-1),1)for n in self.Nq],bits)
    def mean(self,a):
        if a is None:
            return tuple((b+n)/(self.beta+self.N)for b,n in zip(self.b,self.global_counts))
        a=F(a);assert a>=0
        if not a:
            assert self.evidence(a)>0,"zero evidence endpoint, no posterior"
            T=[0]*self.K
            for c in self.C.values():
                if sum(c):T[next(j for j,v in enumerate(c)if v)]+=1
            return tuple((b+n)/(self.beta+self.M)for b,n in zip(self.b,T))
        z=self.numerator_reduced(a);assert z>0
        u=tuple(a**m/self.rb[m+1]for m in range(self.residual_degree+1))
        T=sum(v*w for v,w in zip(self.H,u));Y=[F(0)]*self.K
        reverse(self.root,u,Y,self.log)
        B=tuple(((b+m)*T+y)/z for b,m,y in zip(self.b,self.shift,Y))
        assert all(p>=0 for p in B)and sum(B)==1
        return B
    def predict(self,q,a):
        B=self.mean(a);C=self.C.get(q,(0,)*self.K)
        return predictive(C,B,a)

def select_hierarchy(counts,B0,betas,alphas,wire_bits,allowed=lambda beta,key,a:True):
    """Compile α-independent polynomial once per supplied β; exact finite grid.
    Actual architecture and resources still determined by caller.
    """
    best=None;ans=None;ledger=Counter()
    alphas=list(alphas)
    for b in betas:
        menu=[(key,a)for key,a in alphas if allowed(b,key,a)]
        if not menu:continue
        H=Hierarchy(counts,B0,b)
        ledger.update(H.log)
        for key,a in menu:
            c=wire_bits(b,key,a);assert isinstance(c,int)and c>=0
            z=H.score(a,c);ledger['candidates']+=1
            if best is None or z>best:best,ans=z,(b,key,a,c)
    return best,ans,dict(ledger)

def prefix_prior(lengths,fallback):
    """Actual prefix-code weights; Kraft ≤1 required; leftover to given proper fallback."""
    assert all(isinstance(x,int)and x>=0 for x in lengths)and 0<=fallback<len(lengths)
    w=[F(2)**(-x)for x in lengths];assert sum(w)<=1
    w[fallback]+=1-sum(w);return tuple(w)
def effective_concentration(C,B,alphas,w):
    """Posterior mixture over alpha models with IDENTICAL B and count state.
    Returns proper exact law and effective α; None=all base or unseen.
    """
    B=prob(B);C=counts_ok(C,len(B));w=prob(w);N=sum(C);assert len(w)==len(alphas)
    if not N:return B,None
    assert all(a is None or F(a)>=0 for a in alphas)
    v=sum(x/(F(a)+N)for a,x in zip(alphas,w)if a is not None)
    if not v:return B,None
    t=1-N*v;assert 0<=t<=1
    alpha=t/v
    z=tuple(t*b+v*c for b,c in zip(B,C))
    assert sum(z)==1 and z==predictive(C,B,alpha)
    return z,alpha
def parameter_update(C,B,y,alphas,w):
    """Bayesian posterior on fixed menu; observed y used AFTER prediction."""
    w=prob(w);assert len(w)==len(alphas)
    q=tuple(x*predictive(C,B,a)[y]for a,x in zip(alphas,w));z=sum(q);assert z>0
    return z,tuple(x/z for x in q)
