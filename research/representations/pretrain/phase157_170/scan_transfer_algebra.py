"""Minimal graded two-sided observable transfer algebra for arbitrary
finite stochastic Scan banks. Exact semantics of FRESH resampling.
No new checkpoint or fixed matrix family. All coefficients derived
from the actual finite kernels, exact rational resource-refusal path.

A live uncertain bundle is represented by E[chosen transfer monomials],
not mean transfer followed by nonlinear reuse. Correlations between
different bundles require their actual joint mixed moments.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations_with_replacement
from math import comb
from predictive_state_operations import Refused
from causal_observable_moments import total,dot,prod,inverse


class Cap:
    """Named numerical/reference geometry; not a host RSS guarantee."""
    def __init__(self,L,cap,retained=0):
        if type(cap)is not int or cap<1 or type(retained)is not int or retained<0:raise ValueError("actual transfer geometry")
        self.L=L;self.cap=min(cap,L.cells);self.live=retained;self.peak=retained;self.check(0)
    def check(self,n):
        if n<0 or self.live+n>self.cap:raise Refused("actual graded transfer payload")
        self.peak=max(self.peak,self.live+n)
    def save(self,n):self.check(n);self.live+=n


@dataclass(frozen=True)
class Chart:
    pivots:tuple
    inv:tuple # inverse E[pivot coordinate, actual witness row]
    def coeff(self,x,L):
        a=tuple(x[i]for i in self.pivots)
        return tuple(dot(r,a,L)for r in self.inv)


class Grow:
    """Incremental exact rank. Only actual generated words retained."""
    def __init__(self,d,C):
        self.d=d;self.C=C;self.rows=[];self.e=[];self.p=[]
    def add(self,row):
        L=self.C.L
        if len(row)!=self.d:raise ValueError("actual transfer feature width")
        if len(self.rows)==self.d:return False
        self.C.check((2*len(self.rows)+3)*self.d)
        R=tuple(map(L.checked,row));v=list(R)
        for i,z in zip(self.p,self.e):
            a=v[i]
            if a:v=[L.add(x,-L.mul(a,y))for x,y in zip(v,z)]
            L.work(self.d,self.C.live+2*len(self.rows)*self.d,"actual transfer exact span")
        i=next((i for i,a in enumerate(v)if a),None)
        if i is None:return False
        self.rows.append(R);self.p.append(i);a=v[i];self.e.append(tuple(L.div(x,a)for x in v));return True
    def chart(self):
        n=len(self.rows);self.C.check(2*n*self.d+4*n*n)
        E=tuple(tuple(r[i]for r in self.rows)for i in self.p)
        return Chart(tuple(self.p),inverse(E,self.C.L))


def algebra_dims(D):
    D=tuple(D)
    if not D or any(type(d)is not int or d<1 for d in D):raise ValueError("actual typed scan widths")
    return D

def starts(D):
    i=0
    for d in D:yield i,d;i+=d*d

def unit(D):return tuple(F(int(i==j))for d in D for i in range(d)for j in range(d))
def multiply(D,a,b,L):
    y=tuple(total((L.mul(a[o+i*d+k],b[o+k*d+j])for k in range(d)),L)for o,d in starts(D)for i in range(d)for j in range(d))
    L.work(sum(d*d*d for d in D),len(y),"actual typed transfer composition")
    return y

def from_bank(bank,op_ids,K,L,cap):
    """Actual finite Scan operators (state,letter)->state."""
    I=tuple(op_ids)
    if not I or any(type(i)is not int or not 0<=i<len(bank.ops)for i in I):raise ValueError("actual finite scan operation IDs")
    O=tuple(bank.ops[i]for i in I);D=algebra_dims(op.output for op in O)
    if type(K)is not int or K<1 or any(op.inputs!=(d,K)for op,d in zip(O,D)):raise ValueError("actual typed scan input")
    if K*sum(d*d for d in D)>min(cap,L.cells):raise Refused("actual raw scan matrices")
    G=[]
    for k in range(K):G.append(tuple(x for op,d in zip(O,D)for a in range(d)for x in op.row((a,k),L)))
    return D,tuple(G)

def find_words(e,G,mul,feature,d,C,word_width):
    X=[];R=Grow(d,C)
    def put(x):
        C.check((2*len(R.rows)+3)*d+(len(X)+1)*word_width)
        if R.add(feature(x)):
            X.append(x);C.check(2*len(R.rows)*d+len(X)*word_width)
    put(e);i=0
    while i<len(X):
        for g in G:put(mul(X[i],g))
        i+=1
    return tuple(X),R

def trans(A):return tuple(zip(*A))
def matvec(A,x,L):return tuple(dot(r,x,L)for r in A)
def matmul(A,B,L):
    T=trans(B);return tuple(tuple(dot(r,c,L)for c in T)for r in A)


@dataclass(frozen=True)
class Core:
    unit:tuple
    letters:tuple
    readouts:tuple # actual requested linear readout on observer coordinates
    reps:tuple # actual witness-word observer points
    inv:tuple
    products:tuple # actual product witness points, row-major
    cells:int
    peak:int
    token:object=None
    scan_shape:object=None # complete transfer readout contract if present
    @property
    def width(self):return len(self.unit)
    def mul(self,x,y,L):
        n=self.width
        if len(x)!=n or len(y)!=n:raise ValueError("actual observer algebra chart")
        a=matvec(self.inv,x,L);b=matvec(self.inv,y,L);z=[F(0)]*n
        for i,u in enumerate(a):
            for j,v in enumerate(b):
                if u and v:
                    p=L.mul(u,v);z=[L.add(x,L.mul(p,w))for x,w in zip(z,self.products[i*n+j])]
        L.work(2*n*n+n*n*n,n,"actual observable algebra product")
        return tuple(z)

def compile_core(dims,letters,L,cap,readouts=None,token=None):
    """Two-sided observational algebra: minimal LINEAR chart capable
    of arbitrary known concatenation and all declared linear reads.
    Default readouts complete actual transfer matrix entries."""
    D=algebra_dims(dims);d=sum(x*x for x in D);C=Cap(L,cap)
    G0=tuple(letters);C.check(len(G0)*d)
    G=tuple(tuple(map(L.checked,g))for g in G0)
    if not G or any(len(g)!=d for g in G):raise ValueError("actual finite scan letter matrices")
    C.save(len(G)*d+3*d)
    for g in G:
        for o,k in starts(D):
            for i in range(k):
                a=g[o+i*k:o+(i+1)*k]
                if min(a)<0 or total(a,L)!=1:raise ValueError("actual proper row transfer")
    e=unit(D);m=lambda a,b:multiply(D,a,b,L)
    X,R=find_words(e,G,m,lambda x:x,d,C,d);n=len(X)
    C.save(3*n*d);Q=R.chart();C.save(n*n+n)
    # Actual reachable multiplication by every letter on each side.
    C.check(2*len(G)*n*n+n)
    T=tuple(tuple(Q.coeff(m(g,x)if side else m(x,g),L)for x in X)for g in G for side in(0,1))
    C.save(2*len(G)*n*n)
    if readouts is None:
        C.check(d*n)
        A=tuple(tuple(x[j]for x in X)for j in range(d))
    else:
        C.check(len(readouts)*(d+n))
        F0=tuple(tuple(map(L.checked,r))for r in readouts)
        if any(len(r)!=d for r in F0):raise ValueError("actual declared transfer readout")
        A=tuple(tuple(dot(r,x,L)for x in X)for r in F0);C.save(len(F0)*d)
    C.save(len(A)*n);V=Grow(n,C);V.add((F(1),)*n)
    for f in A:V.add(f)
    i=0
    while i<len(V.rows):
        for U in T:V.add(tuple(dot(V.rows[i],x,L)for x in U))
        i+=1
    q=len(V.rows);C.save(2*q*n);J=V.chart();C.save(q*q+q)
    obs=tuple(J.coeff(f,L)for f in A);C.save(len(obs)*q)
    def y(x):
        v=Q.coeff(x,L);return tuple(dot(f,v,L)for f in V.rows)
    # Quotient witness words form a basis, all product points exact.
    Z=Grow(q,C);P=[]
    for x in X:
        if Z.add(y(x)):P.append(x)
    C.save(2*q*q+q*d);U=Z.chart();C.save(q*q)
    if len(P)!=q or U.pivots!=tuple(range(q)):
        # Pivots may be unsorted. Recompute inverse of full coordinate
        # E, not inverse of pivot-ordered evaluation rows.
        if len(P)!=q:raise AssertionError("actual quotient rank")
    reps=tuple(y(x)for x in P);C.check(q*q*q+q*q+len(G)*q+q)
    inv=inverse(trans(reps),L);prod0=tuple(y(m(a,b))for a in P for b in P)
    Y=tuple(y(g)for g in G);z=y(e);ret=q*q*q+2*q*q+(len(Y)+len(obs)+1)*q
    return Core(z,Y,obs,reps,inv,prod0,ret,C.peak,token,D if readouts is None else None)


@dataclass(frozen=True)
class Poly:
    terms:tuple # rational coefficient, tuple core observable indices
    def __post_init__(self):
        A=[]
        for a,I in self.terms:
            if isinstance(a,bool)or not isinstance(a,(int,F)):raise ValueError("actual exact polynomial coefficient")
            I=tuple(sorted(I))
            if any(type(i)is not int or i<0 for i in I):raise ValueError("actual observer monomial")
            if a:A.append((F(a),I))
        object.__setattr__(self,"terms",tuple(A))
    @property
    def degree(self):return max((len(I)for a,I in self.terms),default=0)
    def eval(self,x,L):
        if any(i>=len(x)for a,I in self.terms for i in I):raise ValueError("actual polynomial observable domain")
        return total((L.mul(a,prod((x[i]for i in I),L))for a,I in self.terms),L)
    @classmethod
    def linear(cls,r):return cls(tuple((a,(i,))for i,a in enumerate(r)))
    def times(self,other,L,cap):
        if len(self.terms)*len(other.terms)>cap:raise Refused("actual polynomial read factor cap")
        return Poly(tuple((L.mul(a,b),I+J)for a,I in self.terms for b,J in other.terms))


@dataclass(frozen=True)
class Level:
    core:Core
    degree:int
    coords:tuple # independent monomials, first constant (coordinate 0)
    reps:tuple # actual witness words in core observer chart
    inv:tuple # inverse selected monomial evaluation columns
    cells:int
    peak:int
    @property
    def width(self):return len(self.coords)
    def point(self,x,L):
        if len(x)!=self.core.width:raise ValueError("actual deterministic transfer point")
        return tuple(prod((x[i]for i in I),L)for I in self.coords)
    def check(self,target):
        if target.core is not self.core:raise ValueError("actual same immutable learned observable algebra")
    def weighted(self,target,poly,L,cap):
        """Exact (unnormalized) moment map for actual read likelihood
        polynomial. Output first coordinate is actual normalization."""
        self.check(target)
        if not isinstance(poly,Poly)or target.degree+poly.degree>self.degree:raise ValueError("actual retained query degree insufficient")
        self.admit(target.width*self.width*3,L,cap)
        U=tuple(tuple(L.mul(a,poly.eval(x,L))for a in target.point(x,L))for x in self.reps)
        return matmul(trans(U),self.inv,L)
    def project(self,target,L,cap):return self.weighted(target,Poly(((1,()),)),L,cap)
    def admit(self,n,L,cap):
        if n>min(cap,L.cells):raise Refused("actual transfer runtime scratch cap")
    def concat_joint(self,joint,L,cap):
        """Actual joint E[phi(U)_i phi(V)_j], not two marginals.
        Works with arbitrary aliases/correlations when supplied
        actual sufficient joint moments. Linear on external slices."""
        n=self.width
        if len(joint)!=n or any(len(r)!=n for r in joint):raise ValueError("actual mixed bundle moment chart")
        self.admit(5*n*n+3*n+self.core.width,L,cap)
        C=matmul(matmul(self.inv,joint,L),trans(self.inv),L);out=[F(0)]*n
        for i,a in enumerate(self.reps):
            for j,b in enumerate(self.reps):
                c=C[i][j]
                if c:
                    x=self.point(self.core.mul(a,b,L),L);out=[L.add(y,L.mul(c,z))for y,z in zip(out,x)]
        L.work(n*n*n,n,"actual graded correlated concat")
        return tuple(out)
    def repeated(self,target,k,L,cap):
        """Same latent bundle repeated k times, not independent copies.
        Degree must cover actual repeated references."""
        self.check(target)
        if type(k)is not int or k<0 or target.degree*k>self.degree:raise ValueError("actual aliased concat degree demand")
        self.admit(target.width*self.width*3+3*self.core.width,L,cap)
        def power(x):
            y=self.core.unit;j=k
            while j:
                if j&1:y=self.core.mul(y,x,L)
                j>>=1
                if j:x=self.core.mul(x,x,L)
            return target.point(y,L)
        return matmul(trans(tuple(power(x)for x in self.reps)),self.inv,L)

def level(core,r,L,cap,external=0):
    """Homogeneous powers incl constant coordinate generate all
    degree <=r; reachable rank yields exact minimal linear dimension."""
    if type(r)is not int or r<0 or type(external)is not int or external<0:raise ValueError("actual finite read-use degree contract")
    C=Cap(L,cap,core.cells+external);q=core.width
    C.check(r+1);n=1;k=min(r,q-1);a=q+r-1
    for i in range(1,k+1):
        n=n*(a-k+i)//i;C.check(n*(r+1))
    C.save(n*(r+1));M=tuple(combinations_with_replacement(range(q),r))
    def feat(x):
        L.work(n*(r+1),n,"actual graded observer monomials")
        return tuple(prod((x[i]for i in I),L)for I in M)
    X,R=find_words(core.unit,core.letters,lambda a,b:core.mul(a,b,L),feat,n,C,q)
    w=len(X);C.save(2*w*n+w*q);J=R.chart();I=tuple(M[i]for i in J.pivots)
    if I[0]!=(0,)*r:raise AssertionError("actual normalized moment constant")
    ret=w*w+w*(r+q+1)
    return Level(core,r,I,X,J.inv,ret,C.peak)

@dataclass(frozen=True)
class Finite:
    core:Core
    states:tuple
    append:tuple # deterministic summaries, state x letter
    cells:int
    def bank(self,L,cap,*,concatenate=False):
        """Exact portable categorical resampling summary. Complete
        actual scan output rows required, not arbitrary partial reads.
        Source program keeps one summary per bundle, stochastic
        readout creates a fresh result on every invocation."""
        from broad_categorical_roles import Operation
        from persistent_broad_roles import Bank
        from shared_random_scan import tickets
        D=self.core.scan_shape
        if D is None:raise Refused("actual partial observer is not a full scan probability contract")
        N=self.states;n=len(N);K=len(self.core.letters);I={x:i for i,x in enumerate(N)}
        cells=n+n*n*K+n*sum(d*d for d in D)+(n*n*n if concatenate else 0)
        if self.cells+self.core.cells+2*cells+3*n>min(cap,L.cells):raise Refused("actual finite resampling operation table payload")
        def point(j,m):return tuple(int(i==j)for i in range(m))
        seed=Operation((),n,(point(0,n),));step=Operation((n,K),n,tuple(point(i,n)for r in self.append for i in r))
        R=[seed,step];F0=self.core.readouts
        for p,d in starts(D):
            A=tuple(tickets(tuple(dot(F0[p+a*d+b],x,L)for b in range(d)),L)for x in N for a in range(d))
            L.work(n*d*d,self.cells+cells,"actual finite transfer stochastic read");R.append(Operation((n,d),d,A))
        if concatenate:
            R.append(Operation((n,n),n,tuple(point(I[self.core.mul(a,b,L)],n)for a in N for b in N)))
            L.work(n*n*n,self.cells+cells,"actual finite transfer composition")
        return Bank(tuple(R))

def finite(core,L,cap,external=0):
    """Only successful exact finite semigroup closure certifies
    permanent summary carrier. Cap refusal says nothing about
    finiteness; preserve original exact list or bounded degree route."""
    C=Cap(L,cap,core.cells+external);q=core.width;K=len(core.letters);X=[];I={};T=[]
    def put(y):
        i=I.get(y)
        if i is None:
            C.check((2*q+K+1)*(len(X)+1)+K+q);i=len(X);I[y]=i;X.append(y)
        return i
    put(core.unit);i=0
    while i<len(X):
        T.append(tuple(put(core.mul(X[i],g,L))for g in core.letters))
        L.work(K,(2*q+K+1)*len(X),"actual finite observable transfer closure");i+=1
    return Finite(core,tuple(X),tuple(T),(q+K+1)*len(X))

def position_action(core,mapping,L,cap,external=0):
    """Actual letter substitution on every position (e.g. a supplied
    finite relative-position phase action). Return its linear action
    on this observable chart iff it exists. None means current
    chart is insufficient, not an obstruction to richer state.
    General positional selectors remain direct fallback."""
    M=tuple(mapping);K=len(core.letters);q=core.width
    if len(M)!=K or any(type(i)is not int or not 0<=i<K for i in M):raise ValueError("actual finite positional letter action")
    C=Cap(L,cap,core.cells+external);e=core.unit+core.unit
    G=tuple(a+core.letters[i]for a,i in zip(core.letters,M));C.save(2*K*q)
    def mul(a,b):return core.mul(a[:q],b[:q],L)+core.mul(a[q:],b[q:],L)
    X,R=find_words(e,G,mul,lambda x:x,2*q,C,2*q)
    # Core's deterministic word points span its q-dimensional chart.
    # Graph of a linear map iff pair span still has exactly rank q.
    if len(X)!=q:return None
    C.check(12*q*q)
    return matmul(trans(tuple(x[q:]for x in X)),inverse(trans(tuple(x[:q]for x in X)),L),L)

def level_action(source,target,T,L,cap):
    """Same word action on any demanded degree, no extra degree.
    T must be the actual certified linear positional transform."""
    source.check(target);q=source.core.width
    if target.degree>source.degree or len(T)!=q or any(len(r)!=q for r in T):raise ValueError("actual positional degree/chart")
    source.admit(3*source.width*target.width+q,L,cap)
    return matmul(trans(tuple(target.point(matvec(T,x,L),L)for x in source.reps)),source.inv,L)

