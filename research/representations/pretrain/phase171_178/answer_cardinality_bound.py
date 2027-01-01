"""Exact/relaxed categorical row-cardinality likelihood upper.

For indivisible actual source groups, free Bernoulli rows have optimal
contiguous clusters in empirical probability order. Exact rational MLE
products + Monge divide-and-conquer avoid approximate argmax assumptions.
Arbitrary categorical labels use the entropy chain rule on a deterministic
binary partition tree, relaxing each conditional split independently to
at most the same number of output rows. No source internal target labels.

Caller supplies actual groups of full stopped answer counts, and actual
physical distinct-row tariff. MLE is a raw ceiling, not a model price or
transfer result. Named work/records/limb forecasts are not hard AS.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from heapq import heappush,heappop
from itertools import count
from predictive_state_operations import Refused,ticks


def mle_ticks(a,b,bits):
    if a<0 or b<0 or a+b<1:raise ValueError('actual nonempty binary group')
    n=a+b;L=H=0
    for x in(a,b):
        if x:
            l,h=ticks(F(x,n),bits);L+=x*l;H+=x*h
    return L,H

def mle_product(a,b):
    n=a+b
    return F(pow(a,a)*pow(b,b),pow(n,n)) if a and b else F(1)

def full_mle(groups,bits):
    L=H=0
    for R in groups:
        n=sum(R.values())
        if n<1:continue
        for c in R.values():
            if c:
                l,h=ticks(F(c,n),bits);L+=c*l;H+=c*h
    return L,H

@dataclass(frozen=True)
class Curve:
    lo:tuple
    hi:tuple
    route:str
    complete:bool # exact binary relaxed optimum curve (within directed ticks)
    groups:int
    distinct:int
    source_count:int
    def upper(self,m):
        if type(m)is not int or m<1:raise ValueError('positive row capacity')
        return self.hi[min(m,len(self.hi))-1]

class Binary:
    def __init__(self,groups,W,bits,records,bit_cap):
        self.W=W;self.bits=bits;self.cap=records;self.bit_cap=bit_cap
        A=defaultdict(lambda:[0,0]);count=0
        for a,b in groups:
            if type(a)is not int or type(b)is not int or min(a,b)<0 or a+b<1:raise ValueError('actual positive integer binary group')
            v=A[F(a,a+b)];v[0]+=a;v[1]+=b;count+=1
            self.admit(2*len(A),1,'binary answer profile pooling')
        self.G=count;self.A=tuple(tuple(A[q])for q in sorted(A));self.n=len(self.A)
        if not self.n:raise ValueError('nonempty actual binary panel')
        L=[0];H=[0]
        for a,b in self.A:L.append(L[-1]+a);H.append(H[-1]+b)
        self.L=tuple(L);self.H=tuple(H);self.N=L[-1]+H[-1];self.base=4*self.n+2
        self.admit(self.base);a=b=0
        for x,y in self.A:l,h=mle_ticks(x,y,bits);a+=l;b+=h
        self.independent=(a,b)
    def admit(self,r,w=1,k='binary row cardinality'):
        if r>self.cap:raise Refused('binary cluster logical records')
        self.W.charge(w,r,k)
    def counts(self,i,j):return self.L[j]-self.L[i],self.H[j]-self.H[i]
    def exact(self,M):
        """Weighted 1D Bregman Monge optimization. Compare exact rational
        likelihood products (not rounded log upper), choose smallest split
        on ties; monotone argmax is sound. At most O(M G log G) comparisons.
        All numerator/denom products involve <=N observed integer counts;
        N*bit_length(N) bounds un-reduced numerator and denominator limbs.
        """
        n=self.n;M=min(M,n);limb=self.N*max(1,self.N.bit_length())
        if limb>self.bit_cap:raise Refused('exact binary product limb forecast')
        # No quadratic retained cost table; memo each pooled count only if
        # actual named capacity permits. Exact direct recompute fallback.
        base=self.base+2*(n+1)+2*M;self.admit(base)
        C={};prev=[None]*(n+1);prev[0]=F(1);out=[]
        def score(i,j):
            q=self.counts(i,j)
            if q in C:return C[q]
            v=mle_product(*q)
            if base+3*(len(C)+1)<=self.cap:C[q]=v
            return v
        for k in range(1,M+1):
            cur=[None]*(n+1)
            def fill(l,r,a,b):
                if l>r:return
                j=(l+r)//2;lo=max(k-1,a);hi=min(j-1,b);best=None;arg=None
                for i in range(lo,hi+1):
                    if prev[i] is None:continue
                    self.admit(base+3*len(C),1,'exact monotone binary split')
                    x=prev[i]*score(i,j)
                    if best is None or x>best:best=x;arg=i
                if arg is None:raise ArithmeticError('empty monotone split range')
                cur[j]=best;fill(l,j-1,a,arg);fill(j+1,r,arg,b)
            fill(k,n,k-1,n-1);out.append(ticks(cur[n],self.bits));prev=cur
        return Curve(tuple(a for a,b in out),tuple(b for a,b in out),'exact rational Monge DP',True,self.G,self.n,self.N)
    def directed(self,M):
        """Generic quadratic interval DP (no rounded Monge claim). Both
        lower and upper max independently. Cost interval cached only if
        actual record admission permits. Exact finite relaxed score enclosure."""
        n=self.n;M=min(M,n);base=self.base+4*(n+1)+2*M;self.admit(base);C={};P=[None]*(n+1);P[0]=(0,0);out=[]
        for k in range(1,M+1):
            Q=[None]*(n+1)
            for j in range(k,n+1):
                L=H=None
                for i in range(k-1,j):
                    if P[i] is None:continue
                    self.admit(base+3*len(C),1,'directed binary split')
                    p=self.counts(i,j);ab=C.get(p)
                    if ab is None:
                        ab=mle_ticks(*p,self.bits)
                        if base+3*(len(C)+1)<=self.cap:C[p]=ab
                    a,b=ab;x,y=P[i];L=a+x if L is None else max(L,a+x);H=b+y if H is None else max(H,b+y)
                Q[j]=(L,H)
            out.append(Q[n]);P=Q
        return Curve(tuple(a for a,b in out),tuple(b for a,b in out),'directed full interval DP',True,self.G,self.n,self.N)
    def curve(self,M):
        if type(M)is not int or M<1:raise ValueError('positive actual row capacity')
        M=min(M,self.n)
        if self.n==1 or M==1:
            a,b=mle_ticks(*self.counts(0,self.n),self.bits);return Curve((a,),(b,),'one proper row',True,self.G,self.n,self.N)
        if self.N*self.N.bit_length()<=self.bit_cap:
            try:return self.exact(M)
            except (Refused,MemoryError,RecursionError):pass
        # Work/time caps are explicit; if the exact product route refused
        # and no full DP work remains, retain unconditional independent upper.
        work=M*self.n*(self.n+1)//2
        if work<=max(0,self.W.cap-self.W.n):
            try:return self.directed(M)
            except (Refused,MemoryError):pass
        a,b=mle_ticks(*self.counts(0,self.n),self.bits)
        # One-cluster is feasible for all m; independent rows safely upper.
        return Curve((a,)*M,(b,)+(self.independent[1],)*(M-1),'unresolved independent-row ceiling',False,self.G,self.n,self.N)


def huffman_tree(groups):
    """Actual group-label support count selects one deterministic tree.
    Huffman minimizes weighted leaf depth for this cost proxy (not bound
    tightness); every tree provides a valid entropy-chain relaxation."""
    C=Counter()
    for G in groups:
        for y,n in G.items():
            if n:C[y]+=1
    Q=[];serial=count()
    for y,n in sorted(C.items()):heappush(Q,(n,next(serial),(y,)))
    if not Q:return None
    while len(Q)>1:
        n,_,a=heappop(Q);m,_,b=heappop(Q);heappush(Q,(n+m,next(serial),(a,b)))
    return Q[0][2]

def leaves(t):
    if len(t)==1:return t
    a,b=t;return leaves(a)+leaves(b)

@dataclass(frozen=True)
class CategoricalCurve:
    upper:tuple
    exact_binary:bool
    routes:tuple
    groups:int
    labels:int
    def at(self,m):return self.upper[min(m,len(self.upper))-1]


def categorical(groups,M,bits,W,records,bit_cap):
    """Actual indivisible source histograms, arbitrary categorical labels.
    U_m bounds max log-likelihood over ANY assignment to <=m distinct
    proper answer rows. For >2 categories, split-tree independent
    allocations relax coupling (chain rule), so only upper authority.
    All raw answer groups independent ceiling is always available.
    """
    G=tuple({y:n for y,n in R.items()if n}for R in groups)
    if type(M)is not int or M<1 or any(not R or any(type(n)is not int or n<1 for n in R.values())for R in G):raise ValueError('actual nonempty categorical groups/capacity')
    if not G:return CategoricalCurve((0,)*M,True,(),0,0)
    labels=tuple(sorted(set(y for R in G for y in R)));K=len(labels);M=min(M,len(G));_,iid=full_mle(G,bits)
    if K==1:return CategoricalCurve((0,)*M,True,('one observed category',),len(G),K)
    C=Counter()
    for R in G:C.update(R)
    common=full_mle((C,),bits)[1]
    if M==1:return CategoricalCurve((common,),True,('one proper categorical row',),len(G),K)
    # If every observed group is already pure, K row distributions attain
    # independent ceiling exactly; avoid meaningless cluster work at >=K.
    if all(len(R)==1 for R in G):
        if K==2:return CategoricalCurve((common,)+(0,)*(M-1),True,('pure binary groups',),len(G),K)
    tree=huffman_tree(G);route=[];U=[0]*M;complete=True;Q=[tree];base=sum(1+len(R)for R in G)
    if base>records:return CategoricalCurve((common,)+(iid,)*(M-1),False,('independent ceiling: caller record cap',),len(G),K)
    try:
        while Q:
            t=Q.pop()
            if len(t)==1:continue
            a,b=t;A=set(leaves(a));B=set(leaves(b));R=[]
            for g in G:
                x=sum(n for y,n in g.items()if y in A);z=sum(n for y,n in g.items()if y in B)
                if x+z:R.append((x,z))
            W.charge(sum(len(g)for g in G),base+2*len(R),'actual entropy conditional split')
            P=Binary(R,W,bits,records-base,bit_cap).curve(M)
            for j in range(1,M+1):
                # Curve truncates at distinct empirical probabilities;
                # any extra row cannot improve this split further.
                U[j-1]+=P.upper(j)
            route.append(P.route);complete&=P.complete;Q.extend((a,b))
        U=[min(iid,x)for x in U];U[0]=min(U[0],common)
        if K>2 and all(len(R)==1 for R in G):
            for j in range(K-1,M):U[j]=min(U[j],0)
        return CategoricalCurve(tuple(U),K==2 and complete,tuple(route),len(G),K)
    except (Refused,MemoryError,RecursionError):
        # Already solved conditional split losses are nonpositive; omitted
        # entropy terms relax to zero. This partial chain is safe (never
        # invent unavailable exact completion). Independent ceiling separate.
        U=[min(iid,x)for x in U];U[0]=min(common,U[0]);return CategoricalCurve(tuple(U),False,tuple(route)+('partial chain ceiling',),len(G),K)
