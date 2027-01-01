"""Sparse exact polynomial pullback compiler for typed latent graph blocks.

Actual proper positive instrument cases supplied by verified owner:
joint observed-symbol/branch mass polynomial w(x) and successor
feature polynomial vector F(x), in DISTINCT consumed input blocks.
Signed polynomial coefficients allowed; underlying state law proper.
Compute only demanded monomial expectations, exact coefficient
cancellation first, no finite graph-world enumeration. If closure
resource refuses, direct actual graph/finite-block route remains
semantic fallback; no assumed finite degree. No raw IO or run.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import deque,defaultdict
from hashlib import sha256
from bayesian_marked_forest import Refused,guard,pbytes,rpow,u,Read
from latent_rule_provenance import Arena
from typed_moment_credits import Edge,solve as credits,dense_cells

def _f(x):
    if type(x)is int or isinstance(x,F):return F(x)
    raise ValueError("actual exact rational polynomial")
def _n(e):return 3+sum(1+(x.bit_length()+7)//8 for x in e)
def _cost(e,v):return _n(e)+pbytes((abs(v),abs(v)))
def _sr(x):return u(2*x.numerator if x>=0 else -2*x.numerator-1)+u(x.denominator)
def _ex(e):return u(len(e))+b"".join(map(u,e))
def _sum(v,L):
    a=F(0)
    for x in v:L.charge();a+=x;guard(L,a)
    return a

@dataclass(frozen=True)
class Poly:
    width:int
    terms:tuple # ((actual exponent vector), exact signed coefficient)
    def __post_init__(self):
        if type(self.width)is not int or self.width<0:raise ValueError("actual polynomial width")
        T=tuple((tuple(e),_f(v))for e,v in self.terms)
        if T!=tuple(sorted(T))or len({e for e,v in T})!=len(T)or any(len(e)!=self.width or any(type(n)is not int or n<0 for n in e)or not v for e,v in T):raise ValueError("canonical sparse actual polynomial")
        object.__setattr__(self,"terms",T)
    @classmethod
    def const(cls,n,v):
        v=_f(v);return cls(n,(((0,)*n,v),)if v else())
    @classmethod
    def var(cls,n,j):
        if type(j)is not int or not 0<=j<n:raise ValueError("actual feature coordinate")
        return cls(n,((tuple(int(i==j)for i in range(n)),F(1)),))
    def cost(self):return 3+sum(_cost(e,v)for e,v in self.terms)
    def evaluate(self,x,L):
        if len(x)!=self.width:raise ValueError("actual polynomial point")
        z=F(0)
        for e,v in self.terms:
            a=v
            for n,b in zip(e,x):
                if n:a*=rpow(_f(b),n,L);guard(L,a)
            z+=a;guard(L,z);L.charge()
        return z
def _put(D,e,v,L):
    if not v:return 0
    a=D.get(e,F(0));z=a+v;guard(L,z);old=_cost(e,a)if a else 0;new=_cost(e,z)if z else 0;n=new-old
    if n>0:L.take(n)
    try:
        if z:D[e]=z
        else:D.pop(e,None)
    except BaseException:
        if n>0:L.release(n)
        raise
    if n<0:L.release(-n)
    return n
def add(A,B,L):
    if A.width!=B.width:raise ValueError("actual polynomial common carrier")
    D={};h=0
    try:
        for T in (A.terms,B.terms):
            for e,v in T:L.charge();h+=_put(D,e,v,L)
        return Poly(A.width,tuple(sorted(D.items())))
    finally:L.release(h)
def mul(A,B,L):
    if A.width!=B.width:raise ValueError("actual polynomial common carrier")
    D={};h=0
    try:
        for e,u0 in A.terms:
            for f,v in B.terms:
                L.charge(1+A.width);x=tuple(a+b for a,b in zip(e,f));z=u0*v;guard(L,z);h+=_put(D,x,z,L)
        return Poly(A.width,tuple(sorted(D.items())))
    finally:L.release(h)
def power(A,n,L):
    if type(n)is not int or n<0:raise ValueError("actual polynomial exponent")
    Q=Poly.const(A.width,1);h=0;aq=Q.cost();L.take(aq);h+=aq;aa=0
    try:
        while n:
            L.charge()
            if n&1:
                Z=mul(Q,A,L);z=Z.cost();L.take(z);h+=z;L.release(aq);h-=aq;aq=z;Q=Z
            n>>=1
            if n:
                Z=mul(A,A,L);z=Z.cost();L.take(z);h+=z
                if aa:L.release(aa);h-=aa
                aa=z;A=Z
        return Q
    finally:L.release(h)

@dataclass(frozen=True)
class Type:
    key:bytes
    dim:int # actual graph feature coordinates (constant1 implicit)
    seeds:tuple
    def __post_init__(self):
        if type(self.key)is not bytes or not self.key or type(self.dim)is not int or self.dim<0 or type(self.seeds)is not tuple or any(type(e)is not tuple or len(e)!=self.dim or any(type(n)is not int or n<0 for n in e)for e in self.seeds):raise ValueError("actual typed graph feature/demand")
@dataclass(frozen=True)
class Case:
    symbol:int
    weight:Poly # actual joint symbol/branch mass, proper on reachable state
    output:tuple # actual successor graph features, polynomial
    def __post_init__(self):
        if type(self.symbol)is not int or self.symbol<0 or not isinstance(self.weight,Poly)or type(self.output)is not tuple or any(not isinstance(f,Poly)or f.width!=self.weight.width for f in self.output):raise ValueError("actual proper polynomial case")
@dataclass(frozen=True)
class Op:
    key:bytes
    ports:tuple
    alias:tuple # actual physical block alias, canonical restricted growth
    output:int
    symbols:tuple
    cases:tuple
    public_dim:int=0 # actual causal scalar provider slots, NOT latent state
    def __post_init__(self):
        if type(self.key)is not bytes or not self.key or len(self.ports)!=len(self.alias)or type(self.output)is not int or self.output<0 or type(self.public_dim)is not int or self.public_dim<0 or not self.symbols or tuple(sorted(set(self.symbols)))!=self.symbols or any(type(y)is not int or y<0 for y in self.symbols)or type(self.cases)is not tuple or not self.cases or any(not isinstance(a,Case)or a.symbol not in self.symbols for a in self.cases):raise ValueError("actual typed polynomial instrument")
        U=[]
        for t,j in zip(self.ports,self.alias):
            if type(t)is not int or t<0 or type(j)is not int or not 0<=j<=len(U):raise ValueError("actual physical alias")
            if j==len(U):U.append(t)
            elif U[j]!=t:raise ValueError("same actual graph block type")
    @property
    def inputs(self):
        U=[]
        for t,j in zip(self.ports,self.alias):
            if j==len(U):U.append(t)
        return tuple(U)
def _bounds(A,dims):
    V=[];i=0
    for d in dims:
        V.append(max((sum(e[i:i+d])for e,v in A.terms),default=0));i+=d
    return tuple(V)

def degree_receipt(types,ops,L):
    E=[];seed=tuple(max((sum(e)for e in t.seeds),default=0)for t in types)
    for a in ops:
        dims=tuple(types[t].dim for t in a.inputs)
        for b in a.cases:
            e=_bounds(b.weight,dims);V=tuple(_bounds(f,dims)for f in b.output)
            for j,t in enumerate(a.inputs):
                E.append(Edge(a.output,t,max((v[j]for v in V),default=0),e[j]))
    return credits(seed,E,L)

def _pull(a,y,e,width,L):
    R=Poly.const(width,0);h=R.cost();L.take(h);qr=h
    try:
        for b in a.cases:
            if b.symbol!=y:continue
            q=b.weight;qh=0
            try:
                for n,f in zip(e,b.output):
                    if not n:continue
                    Z=power(f,n,L);z=Z.cost();L.take(z)
                    try:P=mul(q,Z,L);p=P.cost();L.take(p)
                    finally:L.release(z)
                    if qh:L.release(qh)
                    q=P;qh=p
                W=add(R,q,L);w=W.cost();L.take(w);L.release(qr);qr=w;R=W
            finally:
                if qh:L.release(qh)
        return R
    finally:L.release(qr)

class Plan:
    """Least demanded latent monomial support for actual symbolic
    polynomials including declared PUBLIC scalar coefficient slots.
    Public exponents are evaluated from causal provider at runtime,
    never stored as posterior moments. Conservative for actual public
    parameter relations not symbolically eliminated. Order/type
    exponents derive from actual future operations, not fixed menu.
    """
    def __init__(self,types,ops,L,bank_token,*,owner_certified=False,domain_normalization_certified=False,try_unbounded=False):
        if not owner_certified or type(bank_token)is not bytes or len(bank_token)!=32:raise ValueError("actual graph features/proper instrument polynomial identity")
        self.types=tuple(types);self.ops=tuple(ops);self.L=L;self.token=bank_token;self.held=0;self.closed=False
        if not self.types or len({t.key for t in self.types})!=len(self.types)or len({a.key for a in self.ops})!=len(self.ops):raise ValueError("actual distinct type and operator bank")
        D=[[]for _ in self.types];I=[{}for _ in self.types];Q=deque();out=defaultdict(list);A={}
        def demand(t,e):
            if e not in I[t]:
                n=_n(e)+4;L.take(n);self.held+=n;j=len(D[t]);I[t][e]=j;D[t].append(e);Q.append((t,j))
        try:
            for t,S in enumerate(self.types):
                demand(t,(0,)*S.dim)
                for e in S.seeds:demand(t,e)
            for i,a in enumerate(self.ops):
                if a.output>=len(D)or any(t>=len(D)for t in a.inputs):raise ValueError("actual typed polynomial operation")
                dims=tuple(self.types[t].dim for t in a.inputs);width=sum(dims)+a.public_dim
                z=Poly.const(width,0)
                for b in a.cases:
                    if b.weight.width!=width or len(b.output)!=self.types[a.output].dim:raise ValueError("actual distinct input/output coordinate widths")
                    z=add(z,b.weight,L)
                if z!=Poly.const(width,1)and not domain_normalization_certified:raise ValueError("symbolic whole-row normalization missing; explicit domain-specific proof required")
                out[a.output].append(i)
            self.credit=degree_receipt(self.types,self.ops,L)
            if any(r is None for r in self.credit.ranks)and not try_unbounded:
                raise Refused("degree-credit method unbounded; actual sparse closure requires explicit admitted attempt or direct fallback")
            while Q:
                t,j=Q.popleft();e=D[t][j]
                for i in out[t]:
                    a=self.ops[i];dims=tuple(self.types[t].dim for t in a.inputs);width=sum(dims)+a.public_dim
                    for y in a.symbols:
                        p=_pull(a,y,e,width,L);n=p.cost();L.take(n);self.held+=n;A[i,y,j]=p
                        for v,c in p.terms:
                            at=0
                            for t,d in zip(a.inputs,dims):demand(t,v[at:at+d]);at+=d
            self.D=tuple(tuple(v)for v in D);self.I=tuple(I);C=[]
            for i,a in enumerate(self.ops):
                dims=tuple(self.types[t].dim for t in a.inputs);T=[]
                for y in a.symbols:
                    R=[]
                    for j,e in enumerate(D[a.output]):
                        p=A[i,y,j];V=[]
                        for v,c in p.terms:
                            k=0;q=[]
                            for t,d in zip(a.inputs,dims):q.append(I[t][v[k:k+d]]);k+=d
                            x=(tuple(q),v[k:],c);n=3+len(q)+_n(v[k:])+pbytes((abs(c),abs(c)));L.take(n);self.held+=n;V.append(x)
                        R.append(tuple(V));L.release(p.cost());self.held-=p.cost();del A[i,y,j]
                    T.append((y,tuple(R)))
                C.append(tuple(T))
            self.C=tuple(C)
        except BaseException:self.close();raise
    def close(self):
        if not self.closed:
            self.L.release(self.held);self.held=0;self.closed=True;self.D=();self.I=();self.C=()
    def _op(self,i):
        if self.closed or type(i)is not int or not 0<=i<len(self.ops):raise ValueError("actual operator ID")
        return self.ops[i]
    def point(self,t,x):
        if self.closed or type(t)is not int or not 0<=t<len(self.types)or len(x)!=self.types[t].dim:raise ValueError("actual typed point feature")
        L=self.L;V=[]
        for e in self.D[t]:
            a=F(1)
            for n,v in zip(e,x):
                if n:a*=rpow(_f(v),n,L);guard(L,a)
            V.append(a)
        return Block(t,tuple(V))
    def mixture(self,t,values,*,owner_certified=False):
        """Actual positive mixture of valid hidden graph features."""
        if not owner_certified:raise ValueError("actual feature realization certificate")
        L=self.L;R=tuple((self.point(t,x),_f(p))for x,p in values)
        if not R or any(p<=0 for b,p in R)or sum(p for b,p in R)!=1:raise ValueError("actual proper initial mixture")
        return Block(t,tuple(_sum((p*b.values[j]for b,p in R),L)for j in range(len(self.D[t]))))
    def predict(self,i,y,blocks,public=(),*,public_certified=False):
        a=self._op(i);R=tuple(blocks);L=self.L;P=tuple(public)
        if len(P)!=a.public_dim or a.public_dim and not public_certified:raise ValueError("actual causal public coefficient slot values and proper domain")
        P=tuple(None if x is None else _f(x)for x in P)
        if tuple(b.type for b in R)!=a.inputs or any(len(b.values)!=len(self.D[t])for b,t in zip(R,a.inputs)):raise ValueError("actual distinct independent consumed type moments")
        V=next((v for z,v in self.C[i]if z==y),None)
        if V is None:return F(0),None
        Z=[]
        for f in V:
            p=F(0)
            for k,e,c in f:
                z=c
                for j,n in enumerate(k):z*=R[j].values[n];guard(L,z)
                for j,n in enumerate(e):
                    if n:
                        if P[j] is None:raise Refused("actual required public coefficient not available")
                        z*=rpow(P[j],n,L);guard(L,z)
                p+=z;guard(L,p);L.charge()
            Z.append(p)
        m=Z[0]
        if not 0<=m<=1:raise ArithmeticError("actual proper observed mass")
        if not m:
            if any(Z):raise ArithmeticError("actual zero mass successor moments")
            return F(0),None
        V=tuple(x/m for x in Z);guard(L,*V);return m,Block(a.output,V)
    def binding(self):
        if self.closed:raise ValueError("actual live polynomial closure")
        h=sha256(b"PMC2"+self.token+u(len(self.D)))
        for S in self.D:
            h.update(u(len(S)))
            for e in S:w=_ex(e);self.L.charge(len(w));h.update(w)
        return h.digest()
    def cache_wire(self):
        """Physical derived transfer cache; actual source polynomial
        instrument bank and proper provider separately required."""
        L=self.L;A=Arena(L);P=[]
        def put(w):L.charge(len(w));A.add(len(w));P.append(w)
        try:
            put(b"PMT2"+self.binding()+u(len(self.D)))
            for V in self.D:
                put(u(len(V)))
                for e in V:put(_ex(e))
            put(u(len(self.C)))
            for op,a in zip(self.ops,self.C):
                put(u(op.public_dim)+u(len(a)))
                for y,R in a:
                    put(u(y)+u(len(R)))
                    for f in R:
                        put(u(len(f)))
                        for k,e,c in f:put(_ex(k)+_ex(e)+_sr(c))
            A.add(A.n);return b"".join(P)
        finally:A.close()

@dataclass(frozen=True)
class Block:
    type:int
    values:tuple
    def __post_init__(self):
        v=tuple(map(_f,self.values))
        if type(self.type)is not int or self.type<0 or not v or v[0]!=1:raise ValueError("actual reachable normalized moment block")
        object.__setattr__(self,"values",v)

def _bc(b):return 4+sum(pbytes((abs(x),abs(x)))for x in b.values)
def _read_sr(R):
    i=R.uint();n=i//2 if i%2==0 else -(i//2)-1;d=R.uint()
    if not d:raise ValueError("actual positive denominator")
    x=F(n,d)
    if x.numerator!=n or x.denominator!=d:raise ValueError("actual primitive rational")
    guard(R.L,x);return x
@dataclass(frozen=True)
class Pending:
    owner:object;epoch:int;old:tuple;new:int;mass:F;block:object;held:int;closed:bool=False
    def close(self):
        if not self.closed:self.owner.P.L.release(self.held);object.__setattr__(self,"closed",True)
class Memory:
    """Source owner supplies independent initial/committed blocks;
    actual graph aliases reference same physical block ID. No hidden
    graph state duplication. Direct fallback only if actual compatible
    original graph/positive representative retained by owner.
    """
    def __init__(self,P,blocks=(),*,owner_certified=False):
        if not owner_certified:raise ValueError("actual independent reachable block initialization")
        self.P=P;R=tuple(blocks);self.B=dict(R);self.epoch=0;self.held=0;self.closed=False
        if len(R)!=len(self.B)or any(type(i)is not int or i<0 or not 0<=b.type<len(P.D)or len(b.values)!=len(P.D[b.type])for i,b in R):raise ValueError("actual distinct physical graph blocks")
        n=sum(_bc(b)for b in self.B.values());P.L.take(n);self.held=n
    def close(self):
        if not self.closed:self.P.L.release(self.held);self.held=0;self.B.clear();self.closed=True
    def stage(self,i,y,ports,new,public=(),*,public_certified=False):
        if self.closed:raise ValueError("actual live typed moment state")
        a=self.P._op(i);R=tuple(ports);U=[]
        if len(R)!=len(a.ports)or type(new)is not int or new<0 or new in self.B:raise ValueError("actual fresh result and alias ports")
        for j,t,p in zip(a.alias,a.ports,R):
            if type(p)is not int or p not in self.B or self.B[p].type!=t:raise ValueError("actual live typed block address")
            if j==len(U):
                if p in U:raise ValueError("undeclared physical alias")
                U.append(p)
            elif U[j]!=p:raise ValueError("actual same block alias")
        m,b=self.P.predict(i,y,tuple(self.B[p]for p in U),public,public_certified=public_certified);n=0 if b is None else _bc(b);self.P.L.take(n)
        try:return Pending(self,self.epoch,tuple(U),new,m,b,n)
        except BaseException:self.P.L.release(n);raise
    def commit(self,T):
        if self.closed or T.closed or T.owner is not self or T.epoch!=self.epoch or T.mass<=0 or T.block is None:raise ValueError("stale/zero actual observed branch")
        L=self.P.L;n=2*(len(self.B)+1);L.take(n)
        try:
            B={i:b for i,b in self.B.items()if i not in T.old};B[T.new]=T.block;gone=sum(_bc(self.B[i])for i in T.old)
            self.B=B;self.epoch+=1;self.held+=T.held-gone;object.__setattr__(T,"closed",True);L.release(gone)
        finally:L.release(n)
    def wire(self):
        """Exact committed moment state, bound to actual same program
        and monomial-coordinate identity. External public provider
        state is separately part of owner CP."""
        if self.closed:raise ValueError("actual committed moment state")
        L=self.P.L;A=Arena(L);P=[]
        def put(w):L.charge(len(w));A.add(len(w));P.append(w)
        try:
            put(b"PMS1"+self.P.binding()+u(len(self.B)))
            for i,b in sorted(self.B.items()):
                put(u(i)+u(b.type)+u(len(b.values)))
                for v in b.values:put(_sr(v))
            A.add(A.n);return b"".join(P)
        finally:A.close()
    @classmethod
    def restore(cls,P,w,*,owner_certified=False):
        if not owner_certified:raise ValueError("actual committed independent state provenance and same future program")
        R=Read(w,P.L)
        if R.get(4)!=b"PMS1"or R.get(32)!=P.binding():raise ValueError("actual polynomial moment state binding")
        A=[]
        for _ in range(R.uint()):
            i,t=R.uint(),R.uint();b=Block(t,tuple(_read_sr(R)for _ in range(R.uint())));A.append((i,b))
        if R.i!=len(w):raise ValueError("actual complete committed state")
        S=cls(P,A,owner_certified=True)
        try:
            if S.wire()!=w:raise ValueError("actual canonical moment state")
            return S
        except BaseException:S.close();raise
