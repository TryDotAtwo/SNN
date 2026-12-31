"""Exact finite-alphabet hierarchical conjugate head; raw prefix labels
can be endogenous. Parent posterior root-offset multisets, persistent
univariate convolution, local count/descriptor replacement, retirement.
Only constructed controls; no corpus.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import Counter
from itertools import product
from math import prod

ONE=(F(1),)
def rising(a,n):
    z=F(1)
    for i in range(n):z*=a+i
    return z
def mul(a,b):
    if a==ONE:return b
    if b==ONE:return a
    z=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b):
                if y:z[i+j]+=x*y
    return tuple(z)
def linear(p,a):
    z=[F(0)]*(len(p)+1)
    for i,x in enumerate(p):z[i]+=a*x;z[i+1]+=x
    return tuple(z)
def divide(p,a):
    assert len(p)>=2
    q=[F(0)]*(len(p)-1);q[-1]=p[-1]
    for i in range(len(q)-1,0,-1):q[i-1]=p[i]-a*q[i]
    assert p[0]==a*q[0] and all(v>=0 for v in q)
    return tuple(q)
def moments_axis(p,alpha):
    z=[];v=F(1)
    for i,x in enumerate(p):z.append(x*v);v*=alpha+i
    return tuple(z)
def integrate(p,a,shift=0):
    v=rising(a,shift);s=F(0)
    for i,x in enumerate(p):s+=x/v;v*=a+i+shift
    return s
def transposed(w,p,n):
    assert len(w)==n+len(p)-1
    return tuple(sum((w[i+j]*v for j,v in enumerate(p)if v),F(0))for i in range(n))

@dataclass(frozen=True)
class Node:
    lo:int;hi:int;p:tuple;left:object=None;right:object=None
def build(P,lo=0,hi=None):
    if hi is None:hi=len(P)
    if hi-lo==1:return Node(lo,hi,P[lo])
    m=(lo+hi)//2;a=build(P,lo,m);b=build(P,m,hi);return Node(lo,hi,mul(a.p,b.p),a,b)
def update(node,P):
    if not P:return node
    if node.hi-node.lo==1:return Node(node.lo,node.hi,P[node.lo])
    a=update(node.left,{i:p for i,p in P.items()if i<node.left.hi})
    b=update(node.right,{i:p for i,p in P.items()if i>=node.left.hi})
    if a is node.left and b is node.right:return node
    return Node(node.lo,node.hi,mul(a.p,b.p),a,b)

def rebuild(R):
    p=ONE
    for a,m in sorted(R.items()):
        for _ in range(m):p=linear(p,a)
    return p

def edit_axis(R,p,delta):
    """Choose exact linear update or rebuild by actual degree-operation
    upper proxy, not by target outcome. No claimed wall optimum."""
    d={F(a):int(m)for a,m in delta.items()if m};assert all(a>=0 for a in d) and all(m==delta[a]for a,m in d.items())
    H=Counter(R)
    for a,m in d.items():
        H[a]+=m
        assert H[a]>=0
        if H[a]==0:del H[a]
    neg=sum(-m for m in d.values()if m<0);pos=sum(m for m in d.values()if m>0)
    n=len(p)-1;N=n-neg+pos
    # Count coefficient touches; remove first then add, so smallest degree.
    cost_edit=neg*n-neg*(neg-1)//2 + pos*(n-neg+1)+pos*(pos-1)//2
    cost_rebuild=N*(N+1)//2
    if cost_rebuild<cost_edit:return H,rebuild(H),'rebuild',cost_rebuild
    r=p
    for a,m in sorted(d.items()):
        for _ in range(max(0,-m)):r=divide(r,a)
    for a,m in sorted(d.items()):
        for _ in range(max(0,m)):r=linear(r,a)
    return H,r,'edit',cost_edit

class Parent:
    """Dirichlet with exact immutable monic root-offset posterior.
    Factor independent row scale is outside parent, because it cancels.
    Only requested offsets are edited. Product tree shares unchanged nodes.
    """
    def __init__(self,alpha,roots=None,polys=None,tree=None):
        self.alpha=tuple(map(F,alpha));self.A=len(self.alpha);self.a0=sum(self.alpha,F(0))
        assert self.A>=2 and all(a>0 for a in self.alpha)
        self.roots=tuple(Counter()for _ in self.alpha)if roots is None else roots
        self.polys=tuple(ONE for _ in self.alpha)if polys is None else polys
        self.tree=build([moments_axis(p,a)for p,a in zip(self.polys,self.alpha)])if tree is None else tree
        self.z=integrate(self.tree.p,self.a0)
        assert self.z>0
    def edit(self,delta):
        R=list(self.roots);P=list(self.polys);Q={};stat=Counter()
        for y,D in delta.items():
            assert 0<=y<self.A
            if not any(D.values()):continue
            R[y],P[y],mode,c=edit_axis(R[y],P[y],D);Q[y]=moments_axis(P[y],self.alpha[y]);stat[mode]+=1;stat['coefficient_touches']+=c
        if not Q:return self,stat
        root=update(self.tree,Q);return Parent(self.alpha,tuple(R),tuple(P),root),stat
    def signature(self):
        return tuple(tuple(sorted(H.items()))for H in self.roots)
    def moment(self,m):
        """Arbitrary nonnegative integer multi-index."""
        assert len(m)==self.A and all(isinstance(x,int)and x>=0 for x in m)
        U={}
        for y,d in enumerate(m):
            if d:U[y]=moments_axis((F(0),)*d+self.polys[y],self.alpha[y])
        return integrate(update(self.tree,U).p,self.a0)/self.z
    def mean(self,y):
        # Derivative-like shifted functional avoids constructing degree+1
        # partial tree. Other identical axes unchanged.
        p=moments_axis(self.polys[y],self.alpha[y])
        p=tuple((self.alpha[y]+i)*x for i,x in enumerate(p))
        return integrate(update(self.tree,{y:p}).p,self.a0,1)/self.z
    def means(self):
        # One transposed product tree for all output probabilities.
        w=[];z=self.a0
        for k in range(len(self.tree.p)):w.append(1/z);z*=self.a0+k+1
        out=[F(0)]*self.A
        def walk(node,w):
            if node.hi-node.lo==1:
                y=node.lo;out[y]=sum((v*x*(self.alpha[y]+i)for i,(v,x)in enumerate(zip(w,node.p))),F(0))/self.z
            else:
                a,b=node.left,node.right;walk(a,transposed(w,b.p,len(a.p)));walk(b,transposed(w,a.p,len(b.p)))
        walk(self.tree,w);assert sum(out,F(0))==1 and all(x>0 for x in out)
        return tuple(out)
    def storage(self):
        # Payload estimates for exact rational representation, not object RSS.
        def qb(x):return x.numerator.bit_length()+x.denominator.bit_length()+1
        def pb(p):return sum(map(qb,p))
        def tb(n):return pb(n.p)+(tb(n.left)+tb(n.right)if n.left else 0)
        return dict(degree=sum(len(p)-1 for p in self.polys),distinct_offsets=sum(map(len,self.roots)),
                    root_count_payload_bits=sum(qb(a)+n.bit_length()for R in self.roots for a,n in R.items()),
                    axis_polynomial_payload_bits=sum(map(pb,self.polys)),tree_payload_bits=tb(self.tree))
    def brute(self,m=None):
        """Independent full Cartesian monomial sum, exact fallback."""
        if m is None:m=(0,)*self.A
        if len(m)!=self.A:raise ValueError('bad moment')
        z=F(0);terms=0;axes=[[(i,x)for i,x in enumerate(p)if x]for p in self.polys]
        for term in product(*axes):
            d=tuple(i+j for (i,x),j in zip(term,m));s=prod(x*rising(a,i)for (j,x),a,i in zip(term,self.alpha,d))
            z+=s/rising(self.a0,sum(d));terms+=1
        return z,terms

@dataclass(frozen=True)
class Row:
    beta:tuple;share:F;group:object=None
    def __post_init__(self):
        object.__setattr__(self,'beta',tuple(map(F,self.beta)));object.__setattr__(self,'share',F(self.share))
        assert self.share>=0 and all(x>=0 for x in self.beta) and self.kappa>0
        assert self.share>0 or all(x>0 for x in self.beta)
    @property
    def kappa(self):return self.share+sum(self.beta,F(0))

class Model:
    """Active address map and parent quotient, explicit lifetime boundary.
    At close old q is no longer an addressable row. Reopen creates fresh
    lifetime; no unseen old-row count or cross-candidate archive for free.
    """
    def __init__(self,parents,alphabet,track_evidence=True):
        self.A=alphabet;self.parents={g:Parent(a)for g,a in parents.items()}
        assert self.A>=2 and all(p.A==self.A for p in self.parents.values())
        self.rows={};self.scale=F(1)if track_evidence else None;self.stats=Counter()
    def clone(self):
        d=object.__new__(Model);d.A=self.A;d.parents=dict(self.parents);d.rows=dict(self.rows);d.scale=self.scale;d.stats=Counter(self.stats);return d
    def valid(self,row,n):
        assert len(row.beta)==len(n)==self.A and all(isinstance(x,int)and x>=0 for x in n)
        if row.share:assert row.group in self.parents
    def add_contrib(self,row,n,sign,changes):
        # Full candidate replacement, only actual affected row contributions.
        # Monic factors separate from scalar; no hidden local count reallocation.
        self.valid(row,n);z=1/rising(row.kappa,sum(n))if self.scale is not None else None
        for y,m in enumerate(n):
            if row.share:
                if z is not None:z*=row.share**m
                for i in range(m):changes.setdefault(row.group,{}).setdefault(y,Counter())[(row.beta[y]+i)/row.share]+=sign
            elif z is not None:z*=rising(row.beta[y],m)
        if z is not None:self.scale*=z if sign>0 else 1/z
    def apply(self,changes):
        for g,D in changes.items():
            self.parents[g],s=self.parents[g].edit(D);self.stats.update(s)
    def open(self,q,row):
        assert q not in self.rows;self.valid(row,(0,)*self.A);self.rows[q]=(row,(0,)*self.A)
    def close(self,q):
        # No effect on root posterior or past sequence evidence.
        if q not in self.rows:raise KeyError(q)
        del self.rows[q]
    def replace(self,q,row,n):
        # Retained active row only, counterfactual entire observation counts.
        # Group/prior/address reassignment of closed rows requires retained
        # decomposition/replay; not reconstructible from root quotient.
        n=tuple(n);self.valid(row,n);D={}
        if q in self.rows:
            a,m=self.rows[q]
            if a==row:
                delta=[b-c for b,c in zip(n,m)]
                # Exact sparse actual incremental factors; denominator
                # ratio depends only sum difference.
                def rr(a,i,j):
                    z=rising(a+min(i,j),abs(j-i));return z if j>=i else 1/z
                if self.scale is not None:self.scale/=rr(row.kappa,sum(m),sum(n))
                for y,(i,j,d) in enumerate(zip(m,n,delta)):
                    if not d:continue
                    if row.share:
                        if self.scale is not None:self.scale*=row.share**d
                        for k in range(min(i,j),max(i,j)):D.setdefault(row.group,{}).setdefault(y,Counter())[(row.beta[y]+k)/row.share]+=1 if d>0 else -1
                    elif self.scale is not None:self.scale*=rr(row.beta[y],i,j)
            else:
                self.add_contrib(a,m,-1,D);self.add_contrib(row,n,1,D)
        else:self.add_contrib(row,n,1,D)
        self.apply(D);self.rows[q]=(row,n)
    def observe(self,q,y):
        a,n=self.rows[q];m=list(n);m[y]+=1;self.replace(q,a,m)
    def evidence(self):
        if self.scale is None:raise ValueError('past evidence not tracked')
        return self.scale*prod(p.z for p in self.parents.values())
    def law(self,q,y=None):
        row,n=self.rows[q];K=row.kappa+sum(n)
        if y is not None:
            z=self.parents[row.group].mean(y)if row.share else F(0)
            return (row.beta[y]+n[y]+row.share*z)/K
        z=self.parents[row.group].means()if row.share else (F(0),)*self.A
        return tuple((a+b+row.share*c)/K for a,b,c in zip(row.beta,n,z))
    def signature(self):
        return {g:p.signature()for g,p in self.parents.items()}

def arbitrary_moment(polys,mu):
    """Exact generic product moment sum with user-supplied moment oracle.
    Does not assume parent Dirichlet or separability. Costs actual Cartesian
    support. No unavailable hidden evaluation encoded as zero."""
    z=F(0)
    for term in product(*[[(i,x)for i,x in enumerate(p)if x]for p in polys]):
        z+=prod(x for _,x in term)*mu(tuple(i for i,_ in term))
    return z

class AtomicParent:
    """Alternative *declared* finite parent measure, not approximation of
    Dirichlet. Exact posterior via factor products and zero multiplicities.
    Supports removal even when some atoms have zero likelihood."""
    def __init__(self,atoms,weights,roots=None,products=None,zeros=None):
        self.atoms=tuple(tuple(map(F,a))for a in atoms);self.weights=tuple(map(F,weights))
        assert self.atoms and len(self.atoms)==len(self.weights) and all(w>=0 for w in self.weights) and sum(self.weights,F(0))==1
        self.A=len(self.atoms[0]);assert all(len(a)==self.A and all(x>=0 for x in a) and sum(a,F(0))==1 for a in self.atoms)
        self.roots=tuple(Counter()for _ in range(self.A))if roots is None else roots
        self.products=(F(1),)*len(self.atoms)if products is None else products
        self.zeros=(0,)*len(self.atoms)if zeros is None else zeros
        self.z=sum((w*p for w,p,z in zip(self.weights,self.products,self.zeros)if not z),F(0))
        # Zero evidence is an explicit impossible prefix, not normalized.
    def edit(self,delta):
        R=list(self.roots);P=list(self.products);Z=list(self.zeros)
        for y,D in delta.items():
            R[y]=Counter(R[y])
            for a,m in D.items():
                a=F(a);assert a>=0 and isinstance(m,int);R[y][a]+=m;assert R[y][a]>=0
                if R[y][a]==0:del R[y][a]
                for j,v in enumerate(self.atoms):
                    x=v[y]+a
                    if x:P[j]*=x**m
                    else:Z[j]+=m;assert Z[j]>=0
        return AtomicParent(self.atoms,self.weights,tuple(R),tuple(P),tuple(Z))
    def moment(self,m):
        if self.z==0:raise ValueError('impossible prefix')
        assert len(m)==self.A and all(isinstance(i,int)and i>=0 for i in m)
        return sum((w*p*prod(x**i for x,i in zip(a,m))for a,w,p,z in zip(self.atoms,self.weights,self.products,self.zeros)if not z),F(0))/self.z

def uvar(n):
    assert isinstance(n,int)and n>=0
    z=bytearray()
    while n>=128:z.append((n&127)|128);n>>=7
    z.append(n);return bytes(z)
def readvar(b,i):
    n=0;s=0
    while i<len(b):
        x=b[i];i+=1;n|=(x&127)<<s
        if x<128:return n,i
        s+=7
    raise ValueError('truncated')
def axis_wire(R,beta=None,share=None):
    items=sorted(R.items());out=b'\x00'+uvar(len(items))+b''.join(uvar(a.numerator)+uvar(a.denominator)+uvar(m)for a,m in items)
    if beta is None or not share:return out
    h={}
    for a,m in items:
        i=share*a-beta
        if i<0 or i.denominator!=1:return out
        h[int(i)]=m
    if h and (min(h)!=0 or len(h)!=max(h)+1):return out
    P=[]
    for i,n in sorted(h.items()):
        d=n-h.get(i+1,0)
        if d<0:return out
        if d:P.append((i+1,d))
    b=b'\x01'+uvar(len(P))+b''.join(uvar(i)+uvar(n)for i,n in P)
    return min(out,b,key=lambda b:(len(b),b))
def pack_root(P,template=None):
    """Physical byte code of closed-only posterior root factors. Parent
    alpha and optional shared beta/share declared in frozen model."""
    if template is not None:assert template.share>0 and len(template.beta)==P.A
    return b'HP1'+uvar(P.A)+b''.join(axis_wire(R,None if template is None else template.beta[y],None if template is None else template.share)for y,R in enumerate(P.roots))
def unpack_root(alpha,b,template=None,compile=True):
    if not b.startswith(b'HP1'):raise ValueError('magic')
    A,i=readvar(b,3)
    if A!=len(alpha)or A<2:raise ValueError('alphabet')
    if template is not None:assert template.share>0 and len(template.beta)==A
    R=[]
    for y in range(A):
        mode=b[i];i+=1;n,i=readvar(b,i);r=Counter()
        if mode==0:
            for _ in range(n):
                x,i=readvar(b,i);d,i=readvar(b,i);m,i=readvar(b,i)
                if not d or not m:raise ValueError('bad root')
                a=F(x,d)
                if a in r:raise ValueError('duplicate root')
                r[a]=m
        elif mode==1 and template is not None:
            P={}
            for _ in range(n):
                j,i=readvar(b,i);m,i=readvar(b,i)
                if not j or not m or j in P:raise ValueError('bad partition')
                P[j]=m
            h=0
            for k in range(max(P,default=0),0,-1):
                h+=P.get(k,0)
                a=(template.beta[y]+k-1)/template.share;r[a]=h
        else:raise ValueError('unknown root mode')
        R.append(r)
    if i!=len(b):raise ValueError('trailing bytes')
    if not compile:return tuple(R)
    return Parent(alpha,tuple(R),tuple(rebuild(r)for r in R))
