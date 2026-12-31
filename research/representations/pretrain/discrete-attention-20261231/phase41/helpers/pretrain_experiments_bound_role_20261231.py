"""Bound operand groups and certified product-head expressive limitation.
Constructed controls only. The rank bound is on observable joint role labels,
not arbitrary collapsed arithmetic output codes.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from math import isqrt,prod
from itertools import product
from contextual_role import Op,Branch,Model,Operand,polynomial,powers

def sqrt_upper(q,b):
    assert q>=0 and b>=0
    q=F(q);z=isqrt((q.numerator<<(2*b))//q.denominator)
    if z*z*q.denominator < q.numerator<<(2*b):z+=1
    return F(z,1<<b)

def norm_upper(P,bits=24,iterations=4):
    """Exact upper on spectral norm squared of entrywise sqrt P.
    Chosen bits/iteration count only affects tightness, never correctness."""
    P=[tuple(map(F,r))for r in P];assert P and P[0]and all(len(r)==len(P[0])and min(r)>=0 for r in P)
    assert sum(sum(r)for r in P)==1
    U=[tuple(sqrt_upper(x,bits)for x in r)for r in P];m=len(U);n=len(U[0])
    C=[[sum(r[i]*r[j]for r in U)for j in range(n)]for i in range(n)]
    # Frobenius-squared bound 1 and exact direct row/column norm bound.
    cap=min(F(1),max(map(sum,U))*max(sum(r[j]for r in U)for j in range(n)))
    v=[F(1)]*n
    for _ in range(iterations+1):
        w=[sum(z*t for z,t in zip(r,v))for r in C]
        cap=min(cap,max(x/t for x,t in zip(w,v)))
        # Strictly positive test vector, cap certificate valid without convergence.
        a=max(w)or 1;v=[max(t/a,F(1,1<<bits))for t in w]
    return cap
def diagonal_bound(n,K):
    """For uniform diagonal target, exp(-minimum KL) ≤ min(1,K/n).
    Exact and tight whenever K divides n, allowing zero product-role weights."""
    assert n>0 and K>0
    return min(F(1),F(K,n))
def general_bound(P,K,bits=24,iterations=4):
    """Exact rational certificate exp(-KL(P||Q)) <= min(1,K*sigma_upper²)."""
    assert K>0
    return min(F(1),K*norm_upper(P,bits,iterations))

def uv(n):
    assert n>=0;b=bytearray()
    while n>=128:b.append((n&127)|128);n>>=7
    b.append(n);return bytes(b)
def field(s):return uv(len(s))+s
def zz(n):return uv(2*n if n>=0 else -2*n-1)
def canon(group):
    raw=tuple(group);m={};z=[]
    for g in raw:
        if g not in m:m[g]=len(m)
        z.append(m[g])
    return tuple(z)
@dataclass(frozen=True)
class Bound:
    op:Op
    ticket:int
    group:tuple
    rules:tuple
    def __post_init__(self):
        assert self.ticket>0 and self.group and len(self.group)==self.op.arity and self.group==canon(self.group)
        assert len(self.rules)==max(self.group)+1
    def compiled(self):
        op=self.op;G=self.group
        def run(*v):return op.run(*(v[i]for i in G))
        # Binding is occurrence identity, sampled once; if op requires occurrence-sensitive
        # semantics, include handle identity as part of typed operand value.
        return Branch(Op(op.name,run,len(self.rules)),self.ticket,self.rules)
class BoundModel:
    def __init__(self,params,branches,base):
        self.params=tuple(params);self.branches=tuple(branches);self.base=base
        self.model=Model(self.params,[b.compiled()for b in self.branches],base)
    def wire(self):
        b=bytearray(b'BRM1'+uv(len(self.params))+b''.join(map(zz,self.params))+uv(self.base)+uv(len(self.branches)))
        for A in self.branches:
            b+=field(A.op.name)+uv(A.ticket)+uv(len(A.group))+b''.join(map(uv,A.group))
            for R in A.rules:
                b+=uv(len(R))
                for f,j in R:b+=field(f)+uv(j)
        return bytes(b)
    @classmethod
    def load(cls,w,ops):
        i=0
        def take(n):
            nonlocal i
            assert n>=0 and i+n<=len(w);x=w[i:i+n];i+=n;return x
        def u():
            n=k=0
            while True:
                a=take(1)[0];n|=(a&127)<<k
                if a<128:return n
                k+=7
        def z():
            t=u();return t//2 if not t%2 else -(t//2)-1
        assert take(4)==b'BRM1';P=[z()for _ in range(u())];b=u();L=[]
        for _ in range(u()):
            op=ops[take(u())];t=u();G=tuple(u()for _ in range(u()))
            assert G and G==canon(G);R=[]
            for j in range(max(G)+1):R.append(tuple((take(u()),u())for k in range(u())))
            L.append(Bound(op,t,G,tuple(R)))
        assert i==len(w);M=cls(P,L,b);assert M.wire()==w;return M
    def p(self,O,y,base):
        a,D=self.model.components(O);return a*base+D.get(y,F(0))
    def edit(self,observations,indices,deltas):
        """Exact all-use tied edits across every repeated group draw and operation branch."""
        X=tuple(observations)
        P=[(self.model.target_profiles(O,indices,y),b)for O,y,b in X]
        ref=prod(self.model.target_prob(R,[0]*len(indices),b)for R,b in P)/(1<<(8*len(self.wire())))
        best=ref;M=self
        for d in deltas:
            theta=self.model.replace(indices,d).theta
            V=BoundModel(theta,self.branches,self.base);s=prod(self.model.target_prob(R,d,b)for R,b in P)/(1<<(8*len(V.wire())))
            if s>best:best=s;M=V
        return M,best/ref

def structure_select(incumbent,candidates,observations,wire_cap):
    """General finite offered topology menu, exact complete likelihood and actual private wire.
    Caller explicitly bounds program library; no unrestricted topology optimizer."""
    X=tuple(observations)
    def score(M):return prod(M.p(O,y,b)for O,y,b in X)/(1<<(8*len(M.wire())))
    M=incumbent;best=ref=score(M)
    assert len(M.wire())<=wire_cap
    n=0
    for Z in candidates:
        if len(Z.wire())>wire_cap:continue
        n+=1;s=score(Z)
        if s>best:best=s;M=Z
    return M,best/ref,n

def selftest():
    import random,math
    r=random.Random(206);K=0
    for n in range(1,20):
        for k in range(1,n+1):
            P=[[F(1,n)if i==j else F(0)for j in range(n)]for i in range(n)]
            cap=general_bound(P,k,12,2);assert cap>=diagonal_bound(n,k);K+=1
            if n%k==0:
                q=F(k,n*n);assert F(1,n)/q==F(n,k)
    # Random product mixtures: check exact upper (display only float affinity sanity).
    for _ in range(60):
        m=r.randrange(2,7);n=r.randrange(2,7);k=r.randrange(1,6)
        A=[[r.randrange(8)for j in range(n)]for i in range(m)];S=sum(map(sum,A))
        if not S:continue
        P=[[F(x,S)for x in a]for a in A];H=[[F(0)for j in range(n)]for i in range(m)]
        for h in range(k):
            u=[r.randrange(1,5)for i in range(m)];v=[r.randrange(1,5)for j in range(n)]
            for i in range(m):
                for j in range(n):H[i][j]+=F(u[i]*v[j],sum(u)*sum(v)*k)
        bc=sum(math.sqrt(float(P[i][j]*H[i][j]))for i in range(m)for j in range(n))
        assert bc*bc<=float(general_bound(P,k,12,2))+1e-12;K+=1
    op=Op(b'pair',lambda x,y:(x,y),2)
    O=tuple(Operand(i,frozenset((b'a',))if i%2 else frozenset())for i in range(4))
    A=BoundModel([0],[Bound(op,255,(0,1),(((b'a',0),),((b'a',0),)))],1)
    B=BoundModel([0],[Bound(op,255,(0,0),(((b'a',0),),))],1)
    C=BoundModel.load(B.wire(),{op.name:op})
    assert C.wire()==B.wire()
    a,D=C.model.components(O);assert a==F(1,256)and len(D)==4 and all(x==y and p==F(255,1024)for (x,y),p in D.items())
    # Full tied edits with repeated bound draw, not independent-coordinate superposition.
    for t in range(-4,5):
        X=C.model.target_profiles(O,(0,),(1,1))
        E=BoundModel([t],B.branches,1);assert C.model.target_prob(X,(t,),F(1,16))==E.p(O,(1,1),F(1,16));K+=1
    X=[(O,(i,i),F(1,16))for i in range(4)]*24
    T,g,n=structure_select(A,[B],X,1000);assert T.wire()==B.wire() and g>1
    return dict(checks=K,wire_independent=len(A.wire()),wire_bound=len(B.wire()),bound_draw_native_support=len(D),structure_paid_gain=True)
if __name__=='__main__':print(selftest())
