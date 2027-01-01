"""Actual portable confidence type map construction, not source ID
labels. Arbitrary type reuse across discontiguous confidence regions.
Linear decision probes over simplex recipe, exact interval-safe
source classifier cost over offered probes; arbitrary finite exact
point sets have injective projection fallback. No raw or query."""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd,lcm
from functools import reduce
from bisect import bisect_right
from causal_native_package import u,blob,Reader as Code,finish,index
from leaf_role_policy import ref_codec,read_refs
from confidence_quantizer import exact,prob,box,linear_extreme
from predictive_state_operations import Refused
from pim_gate_select import pred

def weights(A):
    A=tuple(map(exact,A))
    if not A:raise ValueError('actual confidence feature width')
    z=min(A);B=tuple(a-z for a in A);d=lcm(*(a.denominator for a in B));B=tuple(int(a*d)for a in B);g=reduce(gcd,B)
    if not g:return (0,)*len(A),z,F(1)
    return tuple(a//g for a in B),z,F(d,g)
def _r(q):
    q=exact(q)
    if q<0:raise ValueError('actual nonnegative confidence cutoff')
    return u(q.numerator)+u(q.denominator)
def _read(R):return F(R.uint(),R.uint())
def _weights_wire(A):
    P=tuple((i,a)for i,a in enumerate(A)if a)
    return u(len(A))+u(len(P))+b''.join(u(i)+u(a)for i,a in P)
def _weights_read(R):
    K=R.uint();A=[0]*K;prev=-1
    for _ in range(R.uint()):
        i,v=R.uint(),R.uint()
        if not prev<i<K or not v:raise ValueError('actual primitive sparse confidence projection')
        A[i]=v;prev=i
    if K<1 or reduce(gcd,A) not in (0,1)or min(A)!=0:raise ValueError('actual zero-shift primitive confidence projection')
    return tuple(A)

def separator(a,b,W):
    """Exact cheapest rational direct cut in (a,b], arbitrary
    nonnegative projection range, not only unit scalar."""
    a,b=map(exact,(a,b))
    if not 0<=a<b:raise ValueError('actual projection separation')
    q=b;fee=len(_r(b))
    for i in range(1,fee):
        for j in range(1,fee-i+1):
            z=pred(b,(1<<(7*i))-1,(1<<(7*j))-1,W)
            if z is not None and a<z<=b and (len(_r(z)),_r(z))<(len(_r(q)),_r(q)):q=z
    return q

@dataclass(frozen=True)
class Probe:
    A:tuple
    t:F
    def __post_init__(self):
        B,z,d=weights(self.A);t=(exact(self.t)-z)*d
        if not 0<t<=max(B):raise ValueError('actual nonconstant linear simplex probe')
        object.__setattr__(self,'A',B);object.__setattr__(self,'t',t)
    def wire(self):return _weights_wire(self.A)+_r(self.t)
    @classmethod
    def read(cls,w):
        R=Code(w);A=_weights_read(R);t=_read(R);X=cls(A,t);finish(R,X.wire());return X
    def eval(self,P):
        P=prob(P)
        if len(P)!=len(self.A):raise ValueError('actual observed carrier')
        return sum(x*a for x,a in zip(P,self.A))<self.t
    def possible(self,B):
        a=linear_extreme(B,self.A,False);b=linear_extreme(B,self.A,True)
        return a<self.t,b>=self.t # left/right; ambiguous can be both

class Types:
    """One general learned linear projection + reuse type labels across
    discontiguous cells. No representative pmfs charged for public
    type code. Equality on full source intervals only."""
    def __init__(self,A,cuts,ids,K):
        B,z,d=weights(A);C=tuple((exact(x)-z)*d for x in cuts);V=tuple(ids)
        if type(K)is not int or K<1 or not V or len(V)!=len(C)+1 or any(type(x)is not int or not 0<=x<K for x in V)or tuple(sorted(set(C)))!=C or any(not 0<x<=max(B)for x in C):raise ValueError('actual projection type code')
        X=[];Y=[V[0]]
        for c,v in zip(C,V[1:]):
            if v!=Y[-1]:X.append(c);Y.append(v)
        self.A=B if X else (0,)*len(B);self.cuts=tuple(X);self.ids=tuple(Y);self.K=K;self.width=len(B)
    @property
    def state_bits(self):return (self.K-1).bit_length()
    def wire(self):
        return b'LTC1'+u(self.K)+_weights_wire(self.A)+u(len(self.cuts))+b''.join(map(_r,self.cuts))+ref_codec(self.ids,self.K)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'LTC1':raise ValueError('actual linear type checkpoint')
        K=R.uint();A=_weights_read(R);C=tuple(_read(R)for _ in range(R.uint()));V=read_refs(R,len(C)+1,K)
        X=cls(A,C,V,K);finish(R,X.wire());return X
    def type(self,P):
        P=prob(P)
        if len(P)!=self.width:raise ValueError('actual observed type carrier')
        return self.ids[bisect_right(self.cuts,sum(a*p for a,p in zip(self.A,P)))]
    def possible(self,B):
        B=box(B,self.width);l=linear_extreme(B,self.A,False);h=linear_extreme(B,self.A,True)
        return frozenset(self.ids[bisect_right(self.cuts,l):bisect_right(self.cuts,h)+1])
    def certified(self,B):
        A=self.possible(B)
        if len(A)!=1:raise Refused('actual confidence type unresolved')
        return next(iter(A))

def from_projection(boxes,labels,A,K,W,records):
    """Exact robust source map in this one projection if required
    different labels never have overlapping projection intervals.
    Same type across separate intervals uses repeated code IDs."""
    A,z,d=weights(A);B=tuple(boxes);L=tuple(labels)
    if len(B)!=len(L)or not B or len(B)>records or any(type(x)is not int or not 0<=x<K for x in L):raise ValueError('actual type materialization atoms')
    W.charge(len(B)*len(A)*max(1,len(B).bit_length()),len(B)*3,'actual source projection support')
    T=sorted((linear_extreme(p,A,False),linear_extreme(p,A,True),y)for p,y in zip(B,L))
    D=[]
    for l,h,y in T:
        if D and l<=D[-1][1]:
            a,b,v=D[-1]
            if y!=v:return None # robust projection impossible only
            D[-1]=(a,max(b,h),v)
        elif D and y==D[-1][2]:
            a,b,v=D[-1];D[-1]=(a,h,v)
        else:D.append((l,h,y))
    C=tuple(separator(a[1],b[0],W)for a,b in zip(D,D[1:]))
    return Types(A,C,tuple(x[2]for x in D),K)

def injective_projection(points,W,records):
    """General finite EXACT point fallback. For two distinct vectors,
    dot((1,t,...,t^(d-1)),p-q) nonzero polynomial, ≤d−1 roots.
    ≤ choose(n,2)*(d−1) bad integer t; least accepted t from actual
    point collision test. All simplex shifts preserve differences.
    This is a source representation possibility, not small code or
    arbitrary robust interval separation."""
    P=tuple(map(prob,points))
    if not P:raise ValueError('actual nonempty exact points')
    n=len(P);d=len(P[0])
    if n>records or any(len(p)!=d for p in P)or len(set(P))!=n:raise ValueError('actual distinct exact point set')
    if n==1:return (0,)*d
    B=n*(n-1)//2*(d-1)
    for t in range(B+1):
        A=tuple(t**i for i in range(d));S={sum(a*p for a,p in zip(A,Q))for Q in P}
        W.charge(n*d,n*d,'actual finite injective projection test')
        if len(S)==n:return weights(A)[0]
    raise ArithmeticError('actual polynomial root count')

@dataclass(frozen=True)
class Test:
    probe:Probe
    L:int # actual possible-left atom bitset
    R:int # actual possible-right atom bitset

def tests(boxes,directions,W,records):
    """Every support-changing cut for actual offered operation/
    observable projection directions (not a preset mask menu).
    At a threshold equal endpoint, change occurs just ABOVE it,
    so one shortest actual rational cut in each (a,b] suffices."""
    B=tuple(boxes);n=len(B);full=(1<<n)-1;D={};used=0
    for A in directions:
        A,_,_=weights(A)
        if not any(A):continue
        Q=tuple((linear_extreme(x,A,False),linear_extreme(x,A,True))for x in B)
        X=tuple(sorted({F(0),F(max(A)),*(l for l,h in Q),*(h for l,h in Q)}))
        # Sweep actual changes: at t in (a,b], L includes all
        # minima <=a; R retains maxima >a. Bitsets are source proof.
        lo=defaultdict(int);hi=defaultdict(int)
        for i,(l,h)in enumerate(Q):lo[l]|=1<<i;hi[h]|=1<<i
        L=0;R=full
        for a,b in zip(X,X[1:]):
            L|=lo.get(a,0);R&=~hi.get(a,0)
            if L|R!=full:raise ArithmeticError('actual possible probe outcome cover')
            if not L or not R or L==full or R==full:continue
            p=Probe(A,separator(a,b,W));k=L,R
            if k not in D:
                used+=2*((n+63)//64)+len(A)+1
                if used>records:raise Refused('actual finite source probe bitsets')
            if k not in D or (len(p.wire()),p.wire())<(len(D[k].probe.wire()),D[k].probe.wire()):D[k]=Test(p,L,R)
            W.charge(1,used,'actual observable projection support sweep')
    return tuple(D.values())
from collections import defaultdict

def leaf(v):return b'\0'+u(v)
def branch(p,L,R):return b'\1'+blob(p.wire())+blob(L)+blob(R)
class Decision:
    """Actual executable finite confidence-probe type tree. Source
    min inline tree only, shared DAG codec can be compared outside."""
    def __init__(self,K,width,node):
        if type(K)is not int or K<1 or type(width)is not int or width<1:raise ValueError('actual type tree extent')
        self.K=K;self.width=width;self.node=bytes(node)
        self.T=self._read(self.node)
    def _read(self,w):
        R=Code(w);t=R.raw(1)[0]
        if t==0:
            v=R.uint();index(v,self.K);X=(0,v);finish(R,leaf(v))
        elif t==1:
            p=Probe.read(R.blob());L=R.blob();H=R.blob()
            if len(p.A)!=self.width:raise ValueError('actual type probe carrier')
            X=(1,p,self._read(L),self._read(H));finish(R,branch(p,L,H))
        else:raise ValueError('actual type tree opcode')
        return X
    def wire(self):return b'DTC1'+u(self.K)+u(self.width)+blob(self.node)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'DTC1':raise ValueError('actual confidence type tree')
        X=cls(R.uint(),R.uint(),R.blob());finish(R,X.wire());return X
    @property
    def state_bits(self):return (self.K-1).bit_length()
    def type(self,P):
        P=prob(P)
        if len(P)!=self.width:raise ValueError('actual type carrier')
        x=self.T
        while x[0]:x=x[2]if x[1].eval(P)else x[3]
        return x[1]
    def possible(self,B):
        B=box(B,self.width);Q=[self.T];A=set()
        while Q:
            x=Q.pop()
            if not x[0]:A.add(x[1]);continue
            l,h=x[1].possible(B)
            if l:Q.append(x[2])
            if h:Q.append(x[3])
        return frozenset(A)
    def certified(self,B):
        A=self.possible(B)
        if len(A)!=1:raise Refused('actual confidence type tree unresolved')
        return next(iter(A))

def min_tree(boxes,labels,K,offered,W,records):
    """Exact minimum inline decision tree on offered actual probes
    and the RECTANGULAR abstraction of each atom's individual probe
    outcomes (exact for point atoms). Ambiguous outcomes on distinct
    tests can be correlated; path-aware exact fallback below. In this
    abstraction a no-progress branch (same subset) is removable with
    positive inline code cost. Actual source map, not all-history
    semantic equality."""
    B=tuple(boxes);L=tuple(labels);P=tuple(offered);n=len(B)
    if not n or len(L)!=n or any(type(x)is not int or not 0<=x<K for x in L):raise ValueError('actual source type labels')
    full=(1<<n)-1;C={}
    for i,v in enumerate(L):C[v]=C.get(v,0)|(1<<i)
    M={};used=0;units=(n+63)//64;U=0
    for p in P:
        if not isinstance(p,Test)or p.L|p.R!=full or p.L&~full or p.R&~full:raise ValueError('actual complete probe possible support')
    def go(s):
        nonlocal used
        if not s:return leaf(0)
        if s in M:return M[s]
        q=None
        for v,V in C.items():
            if s&~V==0:q=leaf(v);break
        if q is None:
            for p in P:
                a,b=s&p.L,s&p.R
                W.charge(1,used+units,'actual source type tree subset')
                if a==s or b==s:continue
                l=go(a)
                if l is None:continue
                h=go(b)
                if h is None:continue
                z=branch(p.probe,l,h)
                if q is None or (len(z),z)<(len(q),q):q=z
        used+=units+1+(0 if q is None else len(q))
        if used>records:raise Refused('actual type tree support/byte records')
        M[s]=q;return q
    w=go(full)
    if w is None:return None # offered robust probe grammar only
    X=Decision(K,len(B[0]),w)
    for p,y in zip(B,L):
        if X.certified(p)!=y:raise ArithmeticError('actual decoded type tree source witness')
    return X

def exact_path_tree(boxes,labels,K,probes,feasible,W,records):
    """Complete finite OFFERED actual probe tree search with exact
    path feasibility, not independent possible outcome masks.

    feasible(B, tuple((Probe,left_bool),...))->bool must certify
    nonempty box/simplex intersection with all path inequalities.
    For strict left tests maximize common slack δ>=0 under
    w·μ<=t−δ, other nonstrict constraints, exact rational LP;
    feasible iff max δ>0 (no strict tests: ordinary feasibility).
    Finite exact points need no LP. No invented epsilon.
    Repeated deterministic test on path redundant; empty branch
    removable for source-inline-minimum, not unseen semantics.
    """
    B=tuple(boxes);Y=tuple(labels);P=tuple(probes);n=len(B)
    if not n or len(Y)!=n or any(type(y)is not int or not 0<=y<K for y in Y)or any(not isinstance(p,Probe)or len(p.A)!=len(B[0])for p in P):
        raise ValueError('actual finite path classifier atoms/probes')
    if len({p.wire()for p in P})!=len(P):raise ValueError('actual unique offered probe codes')
    M={};A={};used=0;units=(n+63)//64
    def check(extra=0,work=1):
        if used+extra>records:raise Refused('actual path-aware type classifier records')
        W.charge(work,used+extra,'actual exact path type classifier')
    def active(Q):
        nonlocal used
        if Q in A:return A[Q]
        R=tuple((P[i],v)for i,v in Q);s=0
        for i,x in enumerate(B):
            check(len(Q)*2+units,1)
            z=feasible(x,R)
            if type(z)is not bool:raise ValueError('actual certified path feasibility')
            if z:s|=1<<i
        used+=len(Q)*2+units+1;check(0);A[Q]=s;return s
    def go(Q):
        nonlocal used
        if Q in M:return M[Q]
        s=active(Q);V={Y[i]for i in range(n)if s>>i&1};best=None
        if len(V)<=1:best=leaf(next(iter(V))if V else 0)
        else:
            U={i for i,v in Q}
            for i,p in enumerate(P):
                if i in U:continue
                L=tuple(sorted(Q+((i,True),)));R=tuple(sorted(Q+((i,False),)))
                if not active(L)or not active(R):continue
                l=go(L)
                if l is None:continue
                h=go(R)
                if h is None:continue
                z=branch(p,l,h)
                if best is None or (len(z),z)<(len(best),best):best=z
        used+=len(Q)*2+1+(0 if best is None else len(best));check(0);M[Q]=best;return best
    q=go(())
    if q is None:return None
    X=Decision(K,len(B[0]),q)
    # Independent actual decoded path witness, including impossible
    # combinations that the rectangular approximation would retain.
    for b,y in zip(B,Y):
        R=[(X.T,())]
        while R:
            t,Q=R.pop();check(len(Q)*2+len(R))
            if not feasible(b,Q):continue
            if not t[0]:
                if t[1]!=y:raise ArithmeticError('actual exact source path witness')
            else:
                p=t[1];R.append((t[2],Q+((p,True),)));R.append((t[3],Q+((p,False),)))
    return X

def path_feasible(B,path,W,records,*,max_pivots=None,max_bits=None):
    """Exact general rational box/simplex + strict/non-strict path
    feasibility. Cheap actual point/individual-cert branch first.
    Strict common slack ≥1/D with D vertex determinant bound, never
    a numerical epsilon. Positive LP fallback uses existing PhaseOne.
    Named work/records and optional limb/pivot contracts only."""
    B=box(B);d=len(B);P=tuple(path)
    for p,s in P:
        if not isinstance(p,Probe)or len(p.A)!=d or type(s)is not bool:raise ValueError('actual path test')
    certain=True
    for p,s in P:
        a,b=p.possible(B);z=a if s else b;other=b if s else a
        if not z:return False
        certain &= not other
        W.charge(d,kind='actual path independent probe feasibility')
    if certain:return True
    strict=any(s for p,s in P);n=d+int(strict);A=[]
    def unit(i,v):
        return tuple(F(v if k==i else 0)for k in range(n))
    for i,(a,b)in enumerate(B):A.extend(((unit(i,1),b),(unit(i,-1),-a)))
    v=tuple(F(1 if i<d else 0)for i in range(n));A.extend(((v,F(1)),(tuple(-x for x in v),F(-1))))
    for p,s in P:
        w=tuple(F(x if s else -x)for x in p.A)+((F(int(s)),)if strict else ())
        A.append((w,p.t if s else -p.t))
    if strict:
        A.append((unit(d,1),F(1)))
        # Every nonzero maximum slack attained at an actual vertex
        # with denominator bounded by n! M^n after row scaling.
        M=1
        for a,b in A:
            z=lcm(*(x.denominator for x in a+(b,)))
            M=max(M,*(abs(int(x*z))for x in a))
        if max_bits is not None and n*(M.bit_length()+max(1,n.bit_length()))>max_bits:
            raise Refused('actual strict path determinant width')
        from math import factorial
        D=factorial(n)*M**n
        A.append((unit(d,-1),-F(1,D)))
    m=len(A);r=m*(n+m+1)
    if r>records:raise Refused('actual path LP records')
    W.charge(r,r,'actual positive path LP preparation')
    from native_convex_lp import PhaseOne
    T=tuple(a+tuple(F(int(i==j))for j in range(m))for i,(a,b)in enumerate(A))
    q=PhaseOne(T,tuple(b for a,b in A),max_records=records,max_pivots=max_pivots)
    W.charge(q.scalar_ops,q.records,'actual exact path simplex work')
    if q.feasible is None:raise Refused(q.reason or 'actual path simplex refusal')
    if not q.feasible:return False
    x=tuple(q.solution.get(i,F(0))for i in range(n));mu=prob(x[:d])
    if any(sum(a*z for a,z in zip(c,x))>b for c,b in A)or any(p.eval(mu)!=s for p,s in P):
        raise ArithmeticError('actual exact strict path witness')
    return True

