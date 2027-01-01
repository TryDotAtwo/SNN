"""Exact positive interval endpoint weights over actual prior raw fields.

Boundary i=0..len(raw), start/end allowed by actual positive vectors.
Transfer grammar W(s,e)=a_s M_s ... M_{e-1} b_e for s<=e, identity
when s=e. Rectangular typed dimensions per boundary, sparse positive
matrices. Empty paths are admitted only by actual weights; nonempty
law can use a distinct fresh state with zero terminal weight.

Backward T_i=b_i+M_iT_{i+1}; common denominator sum a_i·T_i,
never enumerate all endpoint pairs. Independent explicit arbitrary
sparse endpoint rows are the general finite same-renderer fallback.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bisect import bisect_left
from raw_substring_donor import Exact,Arena,Refused,STOP,nat,cells

def rational(x):
    if type(x)not in(int,F):raise ValueError("actual exact positive weight")
    q=F(x)
    if q<0:raise ValueError("actual nonnegative weight")
    return q

def vector(A,V,n):
    if type(V)is not tuple or len(V)!=n:raise ValueError("actual typed vector extent")
    return tuple(A.f(rational(v))for v in V)

def dot(A,x,y):
    if len(x)!=len(y):raise ValueError("actual typed inner product")
    z=F(0)
    for a,b in zip(x,y):
        A.L.charge()
        if a and b:z=A.add(z,A.mul(a,b))
    return z

def vc(V):return 1+len(V)+sum(cells(v)for v in V)

@dataclass(frozen=True)
class Matrix:
    ins:int
    outs:int
    rows:tuple # each actual sorted distinct (destination, positive weight)
    def __post_init__(self):
        if not nat(self.ins)or not self.ins or not nat(self.outs)or not self.outs or type(self.rows)is not tuple or len(self.rows)!=self.ins:
            raise ValueError("actual typed positive transfer matrix")
        for R in self.rows:
            if type(R)is not tuple:raise ValueError("actual immutable sparse matrix row")
            p=-1
            for q in R:
                if type(q)is not tuple or len(q)!=2:raise ValueError("actual sparse transfer entry")
                j,w=q
                if not nat(j)or not p<j<self.outs or not rational(w)>0:raise ValueError("actual positive sorted sparse transfer entry")
                p=j
    @classmethod
    def dense(cls,V):
        if type(V)is not tuple or not V or any(type(R)is not tuple or len(R)!=len(V[0])for R in V)or not V[0]:
            raise ValueError("actual complete dense matrix")
        return cls(len(V),len(V[0]),tuple(tuple((j,rational(w))for j,w in enumerate(R)if rational(w))for R in V))
    @property
    def nnz(self):return sum(map(len,self.rows))
    def row(self,A,x):
        if len(x)!=self.ins:raise ValueError("actual left typed transfer")
        Y=[F(0)]*self.outs
        for i,v in enumerate(x):
            A.L.charge()
            if not v:continue
            for j,w in self.rows[i]:Y[j]=A.add(Y[j],A.mul(v,w))
        return tuple(Y)
    def col(self,A,y):
        if len(y)!=self.outs:raise ValueError("actual right typed transfer")
        X=[]
        for R in self.rows:
            A.L.charge();v=F(0)
            for j,w in R:
                A.L.charge()
                if y[j]:v=A.add(v,A.mul(w,y[j]))
            X.append(v)
        return tuple(X)

@dataclass(frozen=True)
class Path:
    start:int
    pos:int
    state:object # exact row vector or explicit row index
    mass:F       # unnormalized all remaining physical endpoint paths

class Transfer:
    """One actual raw field and positive typed transfer grammar.
    Input matrix payload borrowed immutable (caller priced); exact
    vectors and suffix work/state charged. No target acquisition.
    """
    def __init__(self,L,raw,a,b,M,*,owner_certified=False):
        if owner_certified is not True or type(raw)is not bytes or type(a)is not tuple or type(b)is not tuple or type(M)is not tuple:
            raise ValueError("actual completed prior raw field/operators")
        self.L=L;self.A=A=Exact(L);self.raw=raw;self.n=len(raw);self.H=Arena(L);self.live=False;self.a=self.b=self.M=self.T=self.C=self.S=self.active=();self.Z=F(0)
        if len(a)!=self.n+1 or len(b)!=self.n+1 or len(M)!=self.n or any(type(x)is not Matrix for x in M):
            raise ValueError("actual raw boundary transfer extent")
        try:
            D=[]
            for i in range(self.n+1):
                if type(a[i])is not tuple or not a[i]or type(b[i])is not tuple or len(a[i])!=len(b[i]):raise ValueError("actual boundary state space")
                D.append(len(a[i]))
            if any(x.ins!=D[i]or x.outs!=D[i+1]for i,x in enumerate(M)):raise ValueError("actual rectangular chain dimensions")
            self.H.add(5+len(M)+3*(self.n+1));self.M=M
            U=[];V=[]
            for i in range(self.n+1):
                x=vector(A,a[i],D[i]);y=vector(A,b[i],D[i]);self.H.add(vc(x)+vc(y));U.append(x);V.append(y)
            self.a=tuple(U);self.b=tuple(V)
            T=[None]*(self.n+1);C=[None]*(self.n+1)
            T[-1]=self.b[-1];C[-1]=(F(0),)*D[-1];self.H.add(vc(C[-1]))
            for i in range(self.n-1,-1,-1):
                c=M[i].col(A,T[i+1]);t=tuple(A.add(x,y)for x,y in zip(self.b[i],c))
                self.H.add(vc(c)+vc(t));C[i]=c;T[i]=t
            S=[];K=[];Z=F(0)
            for i in range(self.n+1):
                q=dot(A,self.a[i],T[i]);self.H.add(1+cells(q));S.append(q);Z=A.add(Z,q)
                if q:self.H.add(1);K.append(i)
            self.H.add(cells(Z));self.Z=Z;self.S=tuple(S);self.active=tuple(K);self.T=tuple(T);self.C=tuple(C);self.live=True
        except BaseException:self.close();raise
    def check(self):
        if not self.live:raise ValueError("actual live transfer provider")
    def close(self):self.live=False;self.a=self.b=self.M=self.T=self.C=self.S=self.active=();self.raw=b"";self.H.close()
    def root(self,s):
        self.check()
        if not nat(s)or s>self.n:raise ValueError("actual raw start boundary")
        return Path(s,s,self.a[s],self.S[s])if self.S[s]else None
    def at(self,s,pos):
        self.check()
        if not nat(s)or not nat(pos)or not s<=pos<=self.n:raise ValueError("actual raw interval prefix")
        if not self.S[s]:return None
        v=self.a[s]
        for k in range(s,pos):
            v=self.M[k].row(self.A,v)
            if not any(v):return None
        z=dot(self.A,v,self.T[pos])
        return Path(s,pos,v,z)if z else None
    def branch(self,P):
        self.check();A=self.A;i=P.pos
        t=dot(A,P.state,self.b[i]);c=dot(A,P.state,self.C[i])
        if A.add(t,c)!=P.mass or i==self.n and c:raise AssertionError("actual positive transfer prefix partition")
        return t,(self.raw[i]if c else None),c
    def advance(self,P,c):
        self.check()
        if not c or P.pos>=self.n:raise ValueError("actual positive continuing path")
        v=self.M[P.pos].row(self.A,P.state);z=dot(self.A,v,self.T[P.pos+1])
        if z!=c:raise AssertionError("actual transfer continuation parity")
        return Path(P.start,P.pos+1,v,z)
    def terminal(self,P):
        self.check();return dot(self.A,P.state,self.b[P.pos])
    def terminal_lanes(self,P):
        """Actual final typed lane masses (internal path histories
        marginalized). If downstream needs every internal latent
        path identity, use separate complete owner witness law."""
        self.check()
        for i,(x,y)in enumerate(zip(P.state,self.b[P.pos])):
            self.L.charge()
            if x and y:yield i,self.A.mul(x,y)
    def path_cells(self,P):return 5+cells(P.mass)+vc(P.state)
    def receipt(self):
        self.check();return dict(kind="transfer",raw_bytes=self.n,active_starts=len(self.active),
            boundary_lanes=sum(map(len,self.a)),matrix_nonzeros=sum(x.nnz for x in self.M),named_cells=self.H.n)

class Sparse:
    """General arbitrary positive finite endpoint law in actual sparse
    per-start rows. Supports empty intervals when their weights exist.
    Input extent is physical rows, not a claim arbitrary dense law
    can be stored subquadratically.
    """
    def __init__(self,L,raw,rows,*,owner_certified=False):
        if owner_certified is not True or type(raw)is not bytes or type(rows)is not tuple or len(rows)!=len(raw)+1:
            raise ValueError("actual complete prior raw endpoint rows")
        self.L=L;self.A=A=Exact(L);self.raw=raw;self.n=len(raw);self.H=Arena(L);self.live=False
        self.E=self.W=self.S=self.active=();self.Z=F(0)
        try:
            E=[];W=[];S=[];K=[];z=F(0);self.H.add(4+3*len(rows))
            for s,R in enumerate(rows):
                if type(R)is not tuple:raise ValueError("actual immutable endpoint row")
                a=[];b=[];prev=s-1
                for q in R:
                    if type(q)is not tuple or len(q)!=2:raise ValueError("actual endpoint/weight")
                    e,w=q;w=A.f(rational(w));L.charge()
                    if not nat(e)or not prev<e<=self.n or not w:raise ValueError("actual valid positive sorted endpoint")
                    self.H.add(2+cells(w));a.append(e);b.append(w);prev=e
                c=[F(0)]*(len(b)+1);self.H.add(1+cells(c[-1]))
                for k in range(len(b)-1,-1,-1):
                    c[k]=A.add(b[k],c[k+1]);self.H.add(1+cells(c[k]))
                if c[0]:self.H.add(1);K.append(s)
                z=A.add(z,c[0]);E.append(tuple(a));W.append(tuple(b));S.append(tuple(c))
            self.H.add(cells(z));self.Z=z;self.E=tuple(E);self.W=tuple(W);self.S=tuple(S);self.active=tuple(K);self.live=True
        except BaseException:self.close();raise
    def check(self):
        if not self.live:raise ValueError("actual live sparse endpoint provider")
    def close(self):self.live=False;self.E=self.W=self.S=self.active=();self.raw=b"";self.H.close()
    def root(self,s):
        self.check()
        if not nat(s)or s>self.n:raise ValueError("actual raw start boundary")
        q=self.S[s][0];return Path(s,s,0,q)if q else None
    def at(self,s,pos):
        self.check()
        if not nat(s)or not nat(pos)or not s<=pos<=self.n:raise ValueError("actual raw interval prefix")
        self.L.charge(1+len(self.E[s]).bit_length());k=bisect_left(self.E[s],pos);q=self.S[s][k]
        return Path(s,pos,k,q)if q else None
    def branch(self,P):
        self.check();s,i,k=P.start,P.pos,P.state;E=self.E[s]
        if k>=len(E)or E[k]<i:raise AssertionError("actual sparse endpoint cursor")
        t=self.W[s][k]if E[k]==i else F(0);c=self.S[s][k+int(E[k]==i)]
        if self.A.add(t,c)!=P.mass or i==self.n and c:raise AssertionError("actual sparse endpoint prefix partition")
        return t,(self.raw[i]if c else None),c
    def advance(self,P,c):
        self.check()
        if not c or P.pos>=self.n:raise ValueError("actual positive continuing path")
        s,i,k=P.start,P.pos,P.state;k+=int(self.E[s][k]==i);q=self.S[s][k]
        if q!=c:raise AssertionError("actual sparse continuation parity")
        return Path(s,i+1,k,q)
    def terminal(self,P):
        self.check();return self.W[P.start][P.state]if self.E[P.start][P.state]==P.pos else F(0)
    def terminal_lanes(self,P):
        t=self.terminal(P)
        if t:yield None,t
    def path_cells(self,P):return 5+cells(P.mass)
    def receipt(self):
        self.check();return dict(kind="sparse",raw_bytes=self.n,active_starts=len(self.active),
            physical_endpoints=sum(map(len,self.E)),named_cells=self.H.n)

