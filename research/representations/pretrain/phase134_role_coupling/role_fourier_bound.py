"""All-rate source bound for proper uniform finite binary-role programs.

For a FIXED observed raw public provider graph, neutral role draws are
independent uniform on F_2^width, and each proper causal conditional
factor defines a normalized joint prior Q. The full density ratio
R=dQ/dpi has Walsh coefficients E_Q[chi], magnitude<=1. Its support
lies in the GF(2) span of actual possible factor characters. Source
ratio is sum Rhat(v) product actual neutral posterior moments.

Intersect that span with per-role NONZERO posterior moment support spans
(outer if wider than one bit). Information-set projection bounds the
absolute sum by product of selected role moment L1 norms. Weighted sparse
row elimination obtains exact minimum-weight bit information set for
one-bit roles, one valid block information set for wider correlated roles.
No latent enumeration, no data/run; actual physical fee separate.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from predictive_state_operations import Refused,ticks

def rat(x):
    if isinstance(x,bool)or not isinstance(x,(int,F)):raise ValueError('exact moment interval')
    return F(x)

def xor(A,B):
    C=dict(A)
    for i,v in B.items():
        q=C.get(i,0)^v
        if q:C[i]=q
        elif i in C:del C[i]
    return C

def insert_mask(B,v):
    while v:
        j=v.bit_length()-1
        if j in B:v^=B[j]
        else:B[j]=v;return True
    return False

def residual(B,v):
    # Linear normal form modulo actual local support span.
    for j in sorted(B,reverse=True):
        if v>>j&1:v^=B[j]
    return v

@dataclass(frozen=True)
class Moment:
    width:int
    values:tuple # sorted (nonzero character mask,(lo,hi)); missing exact0
    def __post_init__(self):
        if type(self.width)is not int or self.width<1:raise ValueError('actual finite binary role width')
        D={};B={}
        for a,p in self.values:
            if type(a)is not int or not 0<a<(1<<self.width)or a in D:raise ValueError('actual character mask')
            l,h=tuple(map(rat,p))
            if not -1<=l<=h<=1:raise ValueError('actual character moment bounds')
            if not l==h==0:D[a]=(l,h);insert_mask(B,a)
        if tuple(sorted(D.items()))!=self.values:raise ValueError('canonical nonzero moment support')
        object.__setattr__(self,'D',D);object.__setattr__(self,'B',B)
        object.__setattr__(self,'cost',1+sum((max(abs(l),abs(h))for l,h in D.values()),F(0)))
    def pair(self,a):
        return (F(1),F(1))if not a else self.D.get(a,(F(0),F(0)))
    def quotient(self,a):return residual(self.B,a)

class Spectrum:
    """Sparse actual role moments, exact absent=zero producer
    contract. widths default1; no per-unobserved-role object needed."""
    def __init__(self,N,moments,widths=None):
        if type(N)is not int or N<0:raise ValueError('actual role extent')
        self.N=N;self.D=dict(moments);self.W={}if widths is None else dict(widths)
        if any(type(i)is not int or not 0<=i<N or not isinstance(M,Moment)for i,M in self.D.items())or any(type(i)is not int or not 0<=i<N or type(w)is not int or w<1 for i,w in self.W.items()):raise ValueError('actual role support extent')
        if any(M.width!=self.W.get(i,1)for i,M in self.D.items()):raise ValueError('actual same role width')
        self.records=sum(len(M.D)+len(M.B)+1 for M in self.D.values())+len(self.W)
    def check(self,i,a):
        if type(i)is not int or not 0<=i<self.N or type(a)is not int or a<0 or a.bit_length()>self.W.get(i,1):raise ValueError('actual role character')
    def row(self,values):
        D={}
        for i,a in values:
            self.check(i,a);z=D.get(i,0)^a
            if z:D[i]=z
            elif i in D:del D[i]
        return D
    def cost(self,i):return self.D[i].cost if i in self.D else F(1)
    def pair(self,i,a):
        self.check(i,a)
        if not a:return F(1),F(1)
        return self.D[i].pair(a)if i in self.D else(F(0),F(0))
    def quotient(self,V):
        D={}
        for i,a in V.items():
            if i in self.D:q=self.D[i].quotient(a)
            else:q=a
            if q:D[i]=q
        return D
    def product(self,V):
        l=h=F(1)
        for i,a in V.items():
            x,y=self.pair(i,a);Z=(l*x,l*y,h*x,h*y);l=min(Z);h=max(Z)
            if l==h==0:break
        return l,h

def lowbit(x):return (x&-x).bit_length()-1

class Basis:
    """Two-stage sparse role-mask elimination. First eliminate
    forbidden local quotient coordinates; zero quotient rows span
    exactly V intersect product observable support spans. Observed
    basis pivots ordered by actual role L1 cost, so for width1 get
    matroid-optimal information set without a column matrix pass.
    Wider roles grouped once in final product; safe not optimal.
    """
    def __init__(self,S,W,cap):
        self.S=S;self.W=W;self.cap=cap;self.U={};self.V={};self.records=0;self.processed=0
    def admit(self,n,work,kind):
        if self.S.records+self.records+n>self.cap:raise Refused('actual sparse Fourier basis named record cap')
        self.W.charge(work,self.S.records+self.records+n,kind)
    def combine(self,A,B):
        self.admit(len(A)+len(B),len(A)+len(B),'actual sparse GF2 elimination XOR')
        return xor(A,B)
    def qkey(self,Q):
        i=min(Q);return i,lowbit(Q[i])
    def vkey(self,V):
        i=min(V,key=lambda i:(self.S.cost(i),i));return i,lowbit(V[i])
    def add(self,row):
        X=self.S.row(row);Q=self.S.quotient(X)
        self.admit(len(X)+len(Q),len(X)+len(Q),'actual source Fourier support row')
        while Q:
            p=self.qkey(Q)
            if p not in self.U:
                n=len(X)+len(Q);self.admit(n,1,'actual forbidden projection pivot')
                self.U[p]=(X,Q);self.records+=n;self.processed+=1;return
            Y,R=self.U[p];X=self.combine(X,Y);Q=self.combine(Q,R)
        while X:
            p=self.vkey(X)
            if p not in self.V:
                n=len(X);self.admit(n,1,'actual observed Fourier pivot')
                self.V[p]=X;self.records+=n;self.processed+=1;return
            X=self.combine(X,self.V[p])
        self.processed+=1
    @property
    def rank(self):return len(self.V)
    @property
    def pivot_roles(self):return frozenset(i for i,j in self.V)

def weighted_cost(S,roles,bits,W):
    c=Counter(S.cost(i)for i in roles);h=0
    for x,n in c.items():
        W.charge(1,len(c),'actual source Fourier info-set log tariff')
        h+=n*ticks(x,bits)[1]
    return h

def rank_bound(S,rows,W,bits,*,records,total_rows=None):
    """rows contain ALL possible factor characters of a candidate
    or safe branch superset. total_rows optional actual upper on
    generator count, for stronger partial bound on refusal. Never
    treat a partial basis as full exclusion.
    """
    if type(records)is not int or records<0 or type(bits)is not int or bits<2 or total_rows is not None and(type(total_rows)is not int or total_rows<0):raise ValueError('actual Fourier resource contract')
    scale=1<<bits
    fallback=sum(M.width for M in S.D.values())*scale
    try:fallback=min(fallback,weighted_cost(S,S.D,bits,W))
    except (Refused,MemoryError):pass
    B=Basis(S,W,records);done=False;reason=None
    try:
        for x in rows:
            if total_rows is not None and B.processed>=total_rows:raise ValueError('actual declared generator upper violated')
            B.add(x)
        done=True
    except (Refused,MemoryError)as e:reason=str(e)
    U=fallback;I=B.pivot_roles
    remain=0 if done else None if total_rows is None else total_rows-B.processed
    if remain is not None:
        U=min(U,(B.rank+remain)*scale)
        try:
            a=weighted_cost(S,I,bits,W)
            # Existing information-set columns remain independent
            # in any enlarged observed subspace and can extend by
            # <=remaining new bit pivots, hence <=that many new
            # role blocks. Largest remaining costs safe.
            E=sorted((S.cost(i)for i in S.D if i not in I),reverse=True)[:remain]if remain else()
            for x,n in Counter(E).items():
                W.charge(1,kind='actual possible info-set extension')
                a+=n*ticks(x,bits)[1]
            U=min(U,a)
        except (Refused,MemoryError):pass
    return dict(raw_upper=U,bits=bits,complete=done,processed=B.processed,observed_rank=B.rank,
        forbidden_rank=len(B.U),pivot_roles=len(I),records=B.records,remaining_upper=remain,reason=reason,
        scope='all proper coefficients/rates with Fourier support in complete offered generator span; partial uses safe completion/fallback')

def factor_character(S,target,parents,mask=None):
    """Actual monomial incidence target character and odd parent
    selector bundle characters. Repeated actual handles XOR, not
    independent copies. mask is caller actual target character."""
    i,a=target if mask is None else(target,mask)
    V=[(i,a)]
    for P in parents:V.extend(P)
    return tuple(sorted(S.row(V).items()))

def arbitrary_call_span(S,target,selectors):
    """For arbitrary proper conditional on actual selector parity
    values, span of all centered target Fourier monomials is
    contained in span of target bit characters and each selector
    parity vector. No enumerating 2^arity terms. All-required
    absent call must be omitted by caller."""
    w=S.W.get(target,1)
    for j in range(w):yield ((target,1<<j),)
    for V in selectors:
        q=S.row(V)
        if q:yield tuple(sorted(q.items()))

def branch_span(S,active,partial,remaining):
    """Safe potential span for one monomial argument program
    descendant: active is actual currently callable target IDs,
    partial target->parity map, remaining iterable selector maps
    (target -> character bundle when available). New required
    selector may disable calls, never re-enable. Potential rows
    e_target xor partial plus all optional future parity changes
    span every descendant's actual factor characters.
    """
    active=frozenset(active)
    if any(S.W.get(i,1)!=1 for i in active):raise ValueError('actual one-bit target monomial branch; use arbitrary_call_span for wider targets')
    for i in active:yield factor_character(S,(i,1),(partial.get(i,()),))
    for R in remaining:
        for i,V in R.items():
            if i in active:
                q=S.row(V)
                if q:yield tuple(sorted(q.items()))
