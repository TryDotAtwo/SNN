"""Exact affine Fourier support of learned finite conditional functions.

Numeric or affine-family vector-valued reduced ordered ADDs.
Recover minimal affine support using symbolic sign-translation
invariance and one Fourier witness per strict rank growth. No full
Walsh expansion mandated. Exact general fallback/full structural span
on resource refusal, never false query omission. No data/run.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from predictive_state_operations import Refused

def exact(x):
    if isinstance(x,bool)or not isinstance(x,(int,F)):raise ValueError("actual rational terminal")
    return F(x)
def vec(x):
    if isinstance(x,(int,F))and not isinstance(x,bool):return ()if not x else ((0,exact(x)),)
    D=defaultdict(F)
    for i,v in x:
        if type(i)is not int or i<0:raise ValueError("actual affine parameter coordinate")
        D[i]+=exact(v)
    return tuple((i,v)for i,v in sorted(D.items())if v)
def bits(x):
    while x:
        a=x&-x;yield a.bit_length()-1;x^=a
def sign(x):return -1 if x.bit_count()&1 else 1

class Arena:
    """Canonical vector terminals, ordered reduced ADD nodes.
    Node/work/limb proxies are explicit, no total host RSS claim."""
    def __init__(self,node_cap,limb_bits,W=None):
        if any(type(x)is not int or x<1 for x in(node_cap,limb_bits)):raise ValueError("actual symbolic ADD resources")
        self.cap=node_cap;self.limbs=limb_bits;self.W=W;self.N=[];self.H={}
        self.zero=self.leaf(0)
    def work(self,n=1,extra=0,k="actual conditional diagram"):
        if self.W is not None:self.W.charge(n,len(self.N)+extra,kind=k)
    def put(self,A):
        z=self.H.get(A)
        if z is not None:return z
        if len(self.N)>=self.cap:raise Refused("actual conditional diagram node cap")
        self.work(1,1,"actual interned conditional node")
        i=len(self.N);self.N.append(A);self.H[A]=i;return i
    def check(self,v):
        v=exact(v)
        if max(abs(v.numerator).bit_length(),v.denominator.bit_length())>self.limbs:raise Refused("actual conditional rational limb cap")
        return v
    def leaf(self,V):
        A=vec(V)
        for i,v in A:self.check(v)
        self.work(len(A),len(A),"actual affine terminal")
        return self.put((0,A))
    def top(self,i):
        A=self.N[i];return None if A[0]==0 else A[1]
    def node(self,var,lo,hi):
        if type(var)is not int or var<0 or any(type(i)is not int or not 0<=i<len(self.N)for i in(lo,hi)):
            raise ValueError("actual ordered conditional node")
        if lo==hi:return lo
        if any(self.top(i)is not None and self.top(i)<=var for i in(lo,hi)):raise ValueError("actual ordered conditional child")
        return self.put((1,var,lo,hi))
    def branch(self,r,var):
        A=self.N[r]
        if A[0]and A[1]==var:return A[2],A[3]
        return r,r
    def plus(self,a,b,minus=False):
        D={}
        def go(a,b):
            if b==self.zero:return a
            if minus and a==b:return self.zero
            if not minus and a==self.zero:return b
            k=(a,b);r=D.get(k)
            if r is not None:return r
            A,B=self.N[a],self.N[b];self.work(1,len(D),"actual symbolic ADD linear apply")
            if A[0]==B[0]==0:
                V=defaultdict(F,A[1])
                for j,v in B[1]:V[j]=self.check(V[j]+(-v if minus else v))
                r=self.leaf(V.items())
            else:
                v=min(x for x in(self.top(a),self.top(b))if x is not None)
                l,h=self.branch(a,v);p,q=self.branch(b,v);r=self.node(v,go(l,p),go(h,q))
            D[k]=r;return r
        return go(a,b)
    def scale(self,r,c):
        c=self.check(c)
        if not c:return self.zero
        if c==1:return r
        D={}
        def go(x):
            if x in D:return D[x]
            A=self.N[x];self.work(1,len(D),"actual symbolic terminal scaling")
            y=self.leaf((i,self.check(v*c))for i,v in A[1])if A[0]==0 else self.node(A[1],go(A[2]),go(A[3]))
            D[x]=y;return y
        return go(r)
    def shift(self,r,mask):
        if type(mask)is not int or mask<0:raise ValueError("actual binary shift mask")
        D={}
        def go(x):
            if x in D:return D[x]
            A=self.N[x]
            if not A[0]:return x
            self.work(1,len(D),"actual ADD input translation")
            _,v,l,h=A
            if mask>>v&1:l,h=h,l
            y=self.node(v,go(l),go(h));D[x]=y;return y
        return go(r)
    def restrict(self,r,var,b):
        D={}
        def go(x):
            if x in D:return D[x]
            A=self.N[x]
            if not A[0]or A[1]>var:return x
            if A[1]==var:return A[3 if b else 2]
            self.work(1,len(D),"actual ADD cofactor")
            y=self.node(A[1],go(A[2]),go(A[3]));D[x]=y;return y
        return go(r)
    def evaluate(self,r,x):
        while self.N[r][0]:
            _,v,l,h=self.N[r];r=h if x>>v&1 else l
        return self.N[r][1]
    def parity_mux(self,mask,lo,hi):
        """Exact ITE of parity(mask), ordinary ordered ADD children.
        Works when children contain same/earlier variables; no invalid
        naive node construction."""
        D={}
        def go(m,l,h):
            if not m or l==h:return l
            k=(m,l,h)
            if k in D:return D[k]
            p=(m&-m).bit_length()-1
            v=min(x for x in(p,self.top(l),self.top(h))if x is not None)
            a,b=self.branch(l,v);c,d=self.branch(h,v)
            flip=bool(m>>v&1);q=m^(1<<v)if flip else m
            L=go(q,a,c);H=go(q,d,b)if flip else go(q,b,d)
            self.work(1,len(D),"actual linear parity substitution")
            r=self.node(v,L,H);D[k]=r;return r
        return go(mask,lo,hi)
    def substitute(self,r,mapping):
        M=tuple(mapping);D={}
        def go(x):
            if x in D:return D[x]
            A=self.N[x]
            if not A[0]:return x
            _,v,l,h=A
            if not 0<=v<len(M):raise ValueError("actual substitution arity")
            y=self.parity_mux(M[v],go(l),go(h));D[x]=y;return y
        return go(r)
    def validate_scope(self,r,n):
        seen=set();A=[r]
        while A:
            i=A.pop()
            if i in seen:continue
            seen.add(i);v=self.N[i]
            if v[0]:
                if not 0<=v[1]<n:raise ValueError("actual function input scope")
                A.extend(v[2:])
        return seen
    def numeric(self,r,parameters):
        """Actual affine family completion, exact numeric diagram."""
        P=tuple(map(exact,parameters));D={}
        def go(x):
            if x in D:return D[x]
            A=self.N[x]
            if not A[0]:y=self.leaf(sum((v*P[i]for i,v in A[1]),F(0)))
            else:y=self.node(A[1],go(A[2]),go(A[3]))
            self.work(1,len(D),"actual affine family specialization");D[x]=y;return y
        return go(r)

class Basis:
    def __init__(self,rows=()):
        self.D={}
        for x in rows:self.add(x)
    def reduce(self,x):
        while x:
            p=x.bit_length()-1
            if p not in self.D:break
            x^=self.D[p]
        return x
    def add(self,x):
        if type(x)is not int or x<0:raise ValueError("actual GF2 vector")
        x=self.reduce(x)
        if not x:return False
        self.D[x.bit_length()-1]=x;return True
    def rows(self):return tuple(self.D[p]for p in sorted(self.D))
    def annihilator(self,n):
        P=tuple(sorted(self.D))
        for j in range(n):
            if j in self.D:continue
            x=1<<j
            for p in P:
                if (self.D[p]&x).bit_count()&1:x^=1<<p
            yield x
    def section(self,n):
        """Linear map z -> x with Lx=z, free x coords zero."""
        M=[0]*n
        for j,p in enumerate(sorted(self.D)):
            z=1<<j
            for k in bits(self.D[p]^(1<<p)):z^=M[k]
            M[p]=z
        return tuple(M)

@dataclass(frozen=True)
class Hull:
    n:int
    anchor:object # None exactly zero
    directions:tuple
    witnesses:tuple=()
    exact:bool=True
    @property
    def rank(self):return len(self.directions)

def witness(A,r,n):
    """One actual NONZERO vector Fourier coefficient, not just
    support union. Sequential partial transform never branches to
    zero residual. Normalized factors avoid gratuitous growth."""
    if r==A.zero:return None
    a=0
    for v in range(n):
        L,H=A.restrict(r,v,0),A.restrict(r,v,1)
        z=A.plus(L,H)
        if z==A.zero:
            z=A.plus(L,H,True);a|=1<<v
        if z==A.zero:raise AssertionError("actual nonzero Fourier residual")
        r=A.scale(z,F(1,2))
    if A.N[r][0]or r==A.zero:raise AssertionError("actual complete Fourier coefficient")
    return a,A.N[r][1]
def hull(A,r,n):
    """Exact affine hull of nonzero vector coefficient support.
    Numeric: exact function. Affine parameter vector: union of
    possible supports under relative-interior full coordinate
    domain; otherwise safe family superset."""
    A.validate_scope(r,n);x=witness(A,r,n)
    if x is None:return Hull(n,None,(),())
    a,V=x;B=Basis();W=[x]
    while True:
        found=None
        for v in B.annihilator(n):
            A.work(n+len(B.D),0,"actual affine support annihilator test");c=sign(a&v);q=A.scale(A.shift(r,v),c)
            if q!=r:
                g=A.plus(r,q,True);y=witness(A,g,n)
                if y is None or sign(y[0]&v)==c or not B.add(y[0]^a):raise AssertionError("actual affine rank witness growth")
                W.append((y[0],tuple((i,z/2)for i,z in y[1])));found=y;break
        if found is None:return Hull(n,a,B.rows(),tuple(W))
def full_hull(n):return Hull(n,0,tuple(1<<i for i in range(n)),(),False)
def safe_hull(A,r,n):
    try:return hull(A,r,n)
    except (Refused,MemoryError,RecursionError):
        return full_hull(n)
def direct_support(Op):
    if Op.tag!=0:return None
    S=tuple(sum(1<<i for i in I)for I,c in Op.data)
    if not S:return Hull(Op.n,None,(),())
    a=S[0];B=Basis(x^a for x in S[1:])
    return Hull(Op.n,a,B.rows(),tuple((x,None)for x in S))
def from_op(A,Op):
    if Op.tag==0:
        r=A.zero
        for I,c in Op.data:
            p=A.leaf(F(c,Op.den));q=A.scale(p,-1)
            r=A.plus(r,A.parity_mux(sum(1<<i for i in I),p,q))
        return r
    def go(v,z):
        if v==Op.n:return A.leaf(F(Op.data[z],Op.den))
        return A.node(v,go(v+1,z),go(v+1,z+(1<<v)))
    return go(0,0)
def compress(A,r,H):
    """Exact shared parity coordinate reduction, numeric or affine
    family. Verify composed original diagram, not just sampled
    values. Refusal leaves original representation untouched."""
    if not H.exact:raise Refused("actual exact affine hull required")
    if H.anchor is None:return A.zero
    B=Basis(H.directions);M=B.section(H.n)
    z=A.substitute(r,M);a=0
    for i in bits(H.anchor):a^=M[i]
    z=A.parity_mux(a,z,A.scale(z,-1))
    q=A.substitute(z,B.rows());q=A.parity_mux(H.anchor,q,A.scale(q,-1))
    if q!=r:raise AssertionError("actual parity coordinate reconstruction")
    return z

def support_rows(H,target,bundles):
    """Actual linear parity argument binding. Image of affine
    factor support span; aliases cancelled by XOR, coefficient
    cancellations may shrink true instantiated support. Always
    safe source family span, exact if no relevant alias collision."""
    if len(bundles)!=H.n:raise ValueError("actual role argument arity")
    if H.anchor is None:return ()
    def bind(a):
        S=set()
        for i in bits(a):
            for v in bundles[i]:
                if type(v)is not int or not 0<=v<target:raise ValueError("actual earlier role argument")
                if v in S:S.remove(v)
                else:S.add(v)
        return S
    a=bind(H.anchor);a.add(target);R=[tuple(sorted(a))]
    for v in H.directions:
        p=bind(v)
        if p:R.append(tuple(sorted(p)))
    return tuple(R)

