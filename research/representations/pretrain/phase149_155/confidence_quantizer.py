"""Deterministic confidence codebooks, actual physical tariff and
universal one-sided loss certificate. No corpus/query.

Any finite confidence cell C has optimal robust representative
u/sum(u), u_z=sup_C mu_z, beta=1/sum(u). Source weights are actual
future emission-factor incidences, not arbitrary regularization.
Scalar exact DP uses the actual separable ordered interval cover;
general finite calibrated tree quantizers and exact identity fallback.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import reduce
from math import gcd,lcm
from bisect import bisect_right
from causal_native_package import u,blob,Reader as Code,finish
from predictive_state_operations import Refused,ticks
from pim_gate_select import pred,succ

def exact(x):
    if type(x)is not int and not isinstance(x,F):raise ValueError('actual exact rational required')
    return F(x)
def prob(P):
    P=tuple(map(exact,P))
    if not P or min(P)<0 or sum(P)!=1:raise ValueError('actual normalized confidence row')
    return P
def box(B,K=None):
    B=tuple(tuple(map(exact,z))for z in B)
    if not B or K is not None and len(B)!=K or any(not 0<=a<=b<=1 for a,b in B)or sum(a for a,b in B)>1 or sum(b for a,b in B)<1:raise ValueError('actual nonempty simplex box')
    return B
def supremum(B):
    B=box(B);s=sum(l for l,h in B)
    return tuple(min(h,1-s+l)for l,h in B)
def cell_envelope(boxes):
    U=None
    for B in boxes:
        a=supremum(B)
        if U is not None and len(a)!=len(U):raise ValueError('actual same confidence carrier')
        U=a if U is None else tuple(max(x,y)for x,y in zip(U,a))
    if U is None:raise ValueError('actual nonempty cell')
    return U
def optimal(U):
    U=tuple(map(exact,U));z=sum(U)
    if not U or min(U)<0 or max(U)>1 or z<1:raise ValueError('actual confidence cell upper')
    return tuple(x/z for x in U),1/z
def retention(U,P):
    P=prob(P);U=tuple(map(exact,U))
    if len(P)!=len(U)or min(U)<0 or max(U)>1 or sum(U)<1:raise ValueError('actual confidence cell')
    return min(p/a for a,p in zip(U,P)if a)
def linear_extreme(B,w,upper):
    """Sharp box/simplex linear extrema, no independent midpoint."""
    B=box(B);w=tuple(map(exact,w))
    if len(B)!=len(w):raise ValueError('actual linear confidence test')
    s=1-sum(a for a,b in B);r=sum(a*z for(a,b),z in zip(B,w))
    for i in sorted(range(len(w)),key=w.__getitem__,reverse=upper):
        a,b=B[i];v=min(s,b-a);r+=v*w[i];s-=v
    if s:raise ArithmeticError('actual simplex box')
    return r

def rw(q):
    q=exact(q)
    if not 0<=q<=1:raise ValueError('actual unit rational')
    return u(q.numerator)+u(q.denominator)
def rr(R):return F(R.uint(),R.uint())
def sw(x):return u(2*x if x>=0 else -2*x-1)
def sr(R):
    x=R.uint();return (x>>1)if not x&1 else -(x>>1)-1
def pmf_wire(P):
    P=prob(P);d=lcm(*(p.denominator for p in P));A=tuple(int(p*d)for p in P)
    z=reduce(gcd,A);A=tuple(x//z for x in A)
    a=b'\0'+b''.join(map(u,A))
    Q=tuple((i,x)for i,x in enumerate(A)if x)
    b=b'\1'+u(len(Q))+b''.join(u(i)+u(x)for i,x in Q)
    return min((a,b),key=lambda z:(len(z),z))
def pmf_read(w,K):
    R=Code(w);t=R.raw(1)[0]
    if t==0:A=tuple(R.uint()for _ in range(K))
    elif t==1:
        A=[0]*K;prev=-1
        for _ in range(R.uint()):
            i,v=R.uint(),R.uint()
            if not prev<i<K or not v:raise ValueError('actual sparse confidence code')
            A[i]=v;prev=i
    else:raise ValueError('actual confidence row code')
    z=sum(A)
    if z<=0:raise ValueError('actual nonempty confidence tickets')
    p=tuple(F(x,z)for x in A);finish(R,pmf_wire(p));return p

def tree(K,x):
    if x[0]==0:
        P=prob(x[1])
        if len(P)!=K:raise ValueError('actual leaf carrier')
        return (0,P)
    if x[0]!=1 or len(x)!=5:raise ValueError('actual confidence tree')
    A,t,L,R=x[1:];A=tuple(map(exact,A));t=exact(t)
    if len(A)!=K:raise ValueError('actual confidence probe width')
    # Canonical affine test on sum(mu)=1: remove common constant,
    # scale to primitive nonnegative integer coefficients.
    z=min(A);A=tuple(a-z for a in A);t-=z
    d=lcm(*(a.denominator for a in A));B=tuple(int(a*d)for a in A);g=reduce(gcd,B)
    if not g:return tree(K,L if 0<t else R)
    B=tuple(a//g for a in B);t=t*d/g
    if t<=0:return tree(K,R)
    if t>max(B):return tree(K,L)
    L=tree(K,L);R=tree(K,R)
    return L if L==R else (1,B,t,L,R)
def leaves(x):
    if not x[0]:yield x[1]
    else:
        yield from leaves(x[3]);yield from leaves(x[4])
def tree_wire(x,D):
    if not x[0]:return b'\0'+u(D[x[1]])
    _,A,t,L,R=x
    return b'\1'+u(len([a for a in A if a]))+b''.join(u(i)+u(a)for i,a in enumerate(A)if a)+u(t.numerator)+u(t.denominator)+tree_wire(L,D)+tree_wire(R,D)
def tree_read(R,K,P):
    t=R.raw(1)[0]
    if t==0:
        i=R.uint()
        if i>=len(P):raise ValueError('actual confidence leaf reference')
        return 0,P[i]
    if t!=1:raise ValueError('actual confidence probe code')
    A=[0]*K;prev=-1
    for _ in range(R.uint()):
        i,v=R.uint(),R.uint()
        if not prev<i<K or not v:raise ValueError('actual canonical probe support')
        A[i]=v;prev=i
    z=F(R.uint(),R.uint())
    return 1,tuple(A),z,tree_read(R,K,P),tree_read(R,K,P)

class Quantizer:
    def __init__(self,K,tag=0,data=None):
        if type(K)is not int or K<1 or type(tag)is not int or tag not in(0,1,2):raise ValueError('actual confidence representation')
        self.K=K;self.tag=tag;self.cuts=();self.T=None
        if tag==0:self.rep=()
        elif tag==1:
            if K!=2:raise ValueError('actual scalar binary confidence')
            C,P=map(tuple,data);C=tuple(map(exact,C));P=tuple(map(exact,P))
            if not P or len(P)!=len(C)+1 or any(not 0<c<=1 for c in C)or tuple(sorted(set(C)))!=C or any(not 0<=p<=1 for p in P):raise ValueError('actual scalar ordered quantizer')
            # Distinct actual cell IDs matter to a public code reader,
            # even when two stored representative pmfs coincide.
            self.cuts=C;self.rep=tuple((1-p,p)for p in P)
        else:
            self.T=tree(K,data);P=set(leaves(self.T));self.rep=tuple(sorted(P,key=pmf_wire))
        self.I={p:i for i,p in enumerate(self.rep)}
    @classmethod
    def scalar(cls,cuts,values):return cls(2,1,(cuts,values))
    def wire(self):
        if not self.tag:return b'\0'+u(self.K)
        if self.tag==1:return b'\1'+u(len(self.rep))+b''.join(map(rw,self.cuts))+b''.join(rw(p[1])for p in self.rep)
        return b'\2'+u(self.K)+u(len(self.rep))+b''.join(blob(pmf_wire(p))for p in self.rep)+tree_wire(self.T,self.I)
    @classmethod
    def read(cls,w):
        R=Code(w);t=R.raw(1)[0]
        if t==0:Q=cls(R.uint())
        elif t==1:
            n=R.uint();Q=cls.scalar(tuple(rr(R)for _ in range(n-1)),tuple(rr(R)for _ in range(n)))
        elif t==2:
            K=R.uint();P=tuple(pmf_read(R.blob(),K)for _ in range(R.uint()));Q=cls(K,2,tree_read(R,K,P))
        else:raise ValueError('actual quantizer code')
        finish(R,Q.wire());return Q
    @property
    def state_bits(self):
        return None if self.tag==0 else (len(self.rep)-1).bit_length()
    def identify(self,P):
        P=prob(P)
        if len(P)!=self.K:raise ValueError('actual observed carrier')
        if not self.tag:return None
        if self.tag==1:return bisect_right(self.cuts,P[1])
        x=self.T
        while x[0]:x=x[3]if sum(a*p for a,p in zip(x[1],P))<x[2]else x[4]
        return self.I[x[1]]
    def possible(self,B):
        B=box(B,self.K)
        if not self.tag:raise ValueError('actual identity confidence has no finite codebook')
        if self.tag==1:
            l=max(B[1][0],1-B[0][1]);h=min(B[1][1],1-B[0][0])
            return tuple(range(bisect_right(self.cuts,l),bisect_right(self.cuts,h)+1))
        A=set();Q=[self.T]
        while Q:
            x=Q.pop()
            if not x[0]:A.add(self.I[x[1]]);continue
            if linear_extreme(B,x[1],False)<x[2]:Q.append(x[3])
            if linear_extreme(B,x[1],True)>=x[2]:Q.append(x[4])
        return tuple(sorted(A)) # outer set, path inequalities may tighten
    def certified(self,B):
        V=self.possible(B)
        if len(V)!=1:raise Refused('actual confidence code ambiguous; exact observation fallback')
        return V[0]
    def reset(self,P):
        P=prob(P);i=self.identify(P);return P if i is None else self.rep[i]
    def envelope(self,B):
        B=box(B,self.K)
        if not self.tag:return B
        P=tuple(self.rep[i]for i in self.possible(B))
        return tuple((min(p[i]for p in P),max(p[i]for p in P))for i in range(self.K))

@dataclass(frozen=True)
class Interval:
    l:F;h:F;weight:int
    def __post_init__(self):
        a,b=exact(self.l),exact(self.h)
        if not 0<=a<=b<=1 or type(self.weight)is not int or self.weight<0:raise ValueError('actual source confidence interval/use count')
        object.__setattr__(self,'l',a);object.__setattr__(self,'h',b)

def components(rows,W,records):
    R=[]
    for x in rows:
        if len(R)>=records:raise Refused('actual sourced confidence atoms')
        R.append(x)
    W.charge(len(R)*max(1,len(R).bit_length()),len(R),'actual ordered confidence support sort')
    A=[]
    for x in sorted(R,key=lambda x:(x.l,x.h)):
        if not isinstance(x,Interval):raise ValueError('actual confidence atom')
        if A and A[-1].h>=x.l:
            y=A[-1];A[-1]=Interval(y.l,max(y.h,x.h),y.weight+x.weight)
        else:A.append(x)
    return tuple(A) # touching closed boxes cannot be separated safely

def representative_menu(l,h,W):
    """Actual width Pareto for one scalar cell. Longer than the exact
    optimal representative can never improve this dominance guarantee.
    Closest predecessor/successor under each actual ULEB rectangle
    suffice by monotonicity on both sides of unique optimum."""
    U=(1-l,h);P,be=optimal(U);p=P[1];fee=len(rw(p));D={p,F(0),F(1)}
    for i in range(1,fee):
        for j in range(1,fee-i+1):
            A=(1<<(7*i))-1;B=(1<<(7*j))-1
            D.update(x for x in (pred(p,A,B,W),succ(p,A,B,W))if x is not None and 0<=x<=1)
    E={}
    for x in D:
        b=retention(U,(1-x,x));n=len(rw(x))
        if not b:continue
        if n not in E or (b,-x)>(E[n][1],-E[n][0]):E[n]=(x,b)
    P=[];best=F(0)
    for n,(x,b)in sorted(E.items()):
        if b>best:P.append((n,x,b));best=b
    return tuple(P)

def separator(a,b,W):
    """Shortest offered direct rational threshold in (a,b], actual
    width proof: b already feasible, only <= its code length matter."""
    if not 0<=a<b<=1:raise ValueError('actual interval separation')
    c=b;fee=len(rw(b))
    for i in range(1,fee):
        for j in range(1,fee-i+1):
            z=pred(b,(1<<(7*i))-1,(1<<(7*j))-1,W)
            if z is not None and a<z<=b and (len(rw(z)),rw(z))<(len(rw(c)),rw(c)):c=z
    return c


def greedy_frontier(A,W,bits,records,max_payload,max_cells,out):
    """Resource-limited anytime source-cover refinement. Compare
    every actual split of current leaf by its directed dominance
    loss reduction and actual literal tariff. No unvisited partition
    exclusion, no invented precision/bin threshold.
    """
    n=len(A);Z=[0]
    for x in A:Z.append(Z[-1]+x.weight)
    def cell(i,j):
        p,b=optimal((1-A[i].l,A[j-1].h));p=p[1]
        return i,j,p,(Z[j]-Z[i])*ticks(1/b,bits)[1],len(rw(p))
    K=[cell(0,n)]
    while len(K)<max_cells:
        cuts=tuple(A[x[0]].l for x in K[1:]);q=Quantizer.scalar(cuts,tuple(x[2]for x in K))
        L=sum(x[3]for x in K);fee=len(q.wire());best=None
        for i,x in enumerate(K):
            for j in range(x[0]+1,x[1]):
                y=cell(x[0],j);z=cell(j,x[1]);c=A[j].l
                f=fee-x[4]+y[4]+z[4]+len(rw(c))+len(u(len(K)+1))-len(u(len(K)))
                h=L-x[3]+y[3]+z[3]
                W.charge(1,len(K)*6+sum(len(q.cuts)+len(q.rep)+1 for q,l,s in out),'actual confidence split alternatives')
                if h<L and f<=max_payload and (best is None or (h,f)<best[:2]):
                    best=h,f,i,y,z
        if best is None:break
        h,f,i,y,z=best;K[i:i+1]=[y,z]
        q=Quantizer.scalar(tuple(A[x[0]].l for x in K[1:]),tuple(x[2]for x in K))
        if len(q.wire())!=f:raise ArithmeticError('actual confidence split tariff')
        out.append((q,h,f))
        if len(K)*6+sum(len(q.cuts)+len(q.rep)+1 for q,l,s in out)>records:raise Refused('actual anytime confidence frontier records')
    return len(K)

def scalar_frontier(rows,W,bits,records,max_payload,max_state_bits=None,*,exact_prices=True):
    """Ordered source interval partition DP. Pareto complete only for
    the direct scalar codec and directed *dominance cost* (not actual
    NLL or arbitrary non-ordered partitions/code sharing). At cap keep
    verified complete candidates and explicit unresolved. Identity is
    always a separate no-loss existing detached comparator.
    """
    if bits<2 or type(max_payload)is not int or max_payload<0 or max_state_bits is not None and (type(max_state_bits)is not int or max_state_bits<0):raise ValueError('actual confidence resource contract')
    Q=Quantizer(2);out=[(Q,0,0)];reason=None;completed=0
    try:
        A=components(rows,W,records);n=len(A)
        if n==0:return out,dict(complete=True,components=0,max_completed=0)
        m=n if max_state_bits is None or max_state_bits>=n.bit_length()else min(n,1<<max_state_bits)
        if max_payload<4:return out,dict(complete=True,components=n,max_completed=0,scope='no finite direct scalar row fits')
        # First complete compressed witness BEFORE all-pairs DP.
        p,b=optimal((1-A[0].l,A[-1].h));q=Quantizer.scalar((),(p[1],))
        Z=[0]
        for a in A:Z.append(Z[-1]+a.weight)
        if len(q.wire())<=max_payload:out.append((q,Z[-1]*ticks(1/b,bits)[1],len(q.wire())))
        else:
            for z,p,b in representative_menu(A[0].l,A[-1].h,W):
                q=Quantizer.scalar((),(p,))
                if len(q.wire())<=max_payload:out.append((q,Z[-1]*ticks(1/b,bits)[1],len(q.wire())))
        # Actual named upper forecast of finite DP labels/edge offers.
        # This is resource priority, not a score exclusion. Wall and
        # exact arithmetic limbs remain independently authoritative.
        w=max(len(rw(x.l))+len(rw(x.h))for x in A)+2
        forecast=m*n*(n+1)*(max_payload+1)*max(1,w*w if exact_prices else 1)
        if forecast>max(0,W.cap-W.n)or 2*(n+1)*(max_payload+1)*(2*m+1)>records:
            completed=greedy_frontier(A,W,bits,records,max_payload,m,out)
            raise Refused('actual full confidence DP forecast; anytime partition offers retained')
        cut=[]
        for i in range(n-1):
            cut.append(separator(A[i].h,A[i+1].l,W)if exact_prices else A[i+1].l)
        # Compute full final endpoint first at each cell count, then
        # other prefixes for subsequent cardinalities. Reuse only
        # actual complete preceding DP, no partially computed label.
        if 2*(n+1)>records:raise Refused('actual scalar DP prefix records')
        D=[{}for _ in range(n+1)];D[0][0]=(0,(),())
        live=1
        from itertools import chain
        for k in range(1,m+1):
            E=[{}for _ in range(n+1)];newlive=0
            for j in chain((n,),range(k,n)):
                H={}
                for i in range(k-1,j):
                    if not D[i]:continue
                    p,b=optimal((1-A[i].l,A[j-1].h))
                    M=representative_menu(A[i].l,A[j-1].h,W)if exact_prices else ((len(rw(p[1])),p[1],b),)
                    c=None if not i else cut[i-1];a=0 if c is None else len(rw(c))
                    for z,p,b in M:
                        v=(Z[j]-Z[i])*ticks(1/b,bits)[1]
                        for fee,(l,C,P)in D[i].items():
                            f=fee+a+z
                            if 1+len(u(k))+f>max_payload:continue
                            y=l+v
                            if f not in H or y<H[f][0]:
                                H[f]=(y,C+(()if c is None else(c,)),P+(p,))
                            W.charge(1,live+newlive+(len(H)+1)*(2*k+1),'actual scalar confidence partition labels')
                # Pareto for same prefix,count,inline field tariff.
                best=None
                for f,(l,C,P)in sorted(H.items()):
                    if best is None or l<best:
                        E[j][f]=(l,C,P);best=l
                newlive+=len(E[j])*(2*k+1)
                if live+newlive>records:raise Refused('actual confidence partition record cap')
                if j==n:
                    for f,(l,C,P)in E[j].items():
                        q=Quantizer.scalar(C,P);size=len(q.wire())
                        if size>max_payload:raise ArithmeticError('actual direct scalar tariff')
                        out.append((q,l,size))
                        if sum(len(q.cuts)+len(q.rep)+1 for q,l,s in out)>records:raise Refused('actual complete confidence frontier candidates')
                    completed=k
            D=E;live=newlive
            if not live:break
        complete=True
    except (Refused,MemoryError,RecursionError)as e:
        complete=False;reason=type(e).__name__+': '+str(e);n=locals().get('n',None)
    # Actual physical quantizer payload, persistent per-handle logical
    # bits, certified loss; retain Pareto, without scalarizing runtime.
    B={}
    for q,l,s in out:
        w=q.wire();p=B.get(w)
        if p is None or l<p[1]:B[w]=(q,l,s)
    A=list(B.values());F0=[]
    for q,l,s in A:
        if q.tag and any(Q.tag and u0<=l and v<=s and Q.state_bits<=q.state_bits and(u0<l or v<s or Q.state_bits<q.state_bits)for Q,u0,v in A):continue
        F0.append((q,l,s))
    return tuple(F0),dict(complete=complete,reason=reason,components=n,max_completed=completed,
        scope='direct scalar ordered source intervals, robust loss bound; other partitions/codecs unresolved',
        exact_price_menu=exact_prices)

class ScalarClassifier:
    """Public feature only; exact same scalar cell labels, no unused
    representative probabilities charged to a deterministic odds head.
    Adjacent cells can have different code meaning even if their fitted
    rows happen equal. Actual readout codec can merge if semantics prove.
    """
    K=2
    tag=1
    def __init__(self,cuts):
        C=tuple(map(exact,cuts))
        if tuple(sorted(set(C)))!=C or any(not 0<c<=1 for c in C):raise ValueError('actual scalar classifier cut')
        self.cuts=C;self.cells=len(C)+1
    @property
    def state_bits(self):return (self.cells-1).bit_length()
    def wire(self):return b'QCL1'+u(self.cells)+b''.join(map(rw,self.cuts))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'QCL1':raise ValueError('actual public confidence classifier')
        n=R.uint()
        if n<1:raise ValueError('actual nonempty scalar cells')
        Q=cls(tuple(rr(R)for _ in range(n-1)));finish(R,Q.wire());return Q
    def possible(self,B):
        B=box(B,2);l=max(B[1][0],1-B[0][1]);h=min(B[1][1],1-B[0][0])
        return tuple(range(bisect_right(self.cuts,l),bisect_right(self.cuts,h)+1))
    def certified(self,B):
        A=self.possible(B)
        if len(A)!=1:raise Refused('actual public confidence class unresolved')
        return A[0]

