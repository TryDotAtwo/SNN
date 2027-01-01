"""Exact positive parameter posterior on the actual marked fact forest.

A fixed symbolic causal program draws categorical outcomes from explicitly
declared Dirichlet rows. The same parameter is used across fresh draws;
the owner marks each physical draw ONCE, not each alias. Per-frame semantic
state resets; causal public input law/normalizer is independent of these
parameters. No raw/source loader or fixture. All arithmetic exact rational
on directed input endpoints. An enclosure is not an exact posterior.

Projection integrates private parameter rows at actual product separators.
A retained circuit is a factorized posterior, not independent marginals.
An optional envelope replacement is a DIFFERENT proper continuation law,
with a one-cut all-future dominance certificate. Resource refusal is not
evidence against the Bayesian hypothesis.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from decimal import Decimal
from hashlib import sha256
from joint_latent_parse import Refused

C,V,A,M=range(4)
ZERO=(F(0),F(0));ONE=(F(1),F(1))
def q(x,L=None):
    if isinstance(x,Decimal) and x.is_finite():
        if L is not None:
            d=x.as_tuple();L.charge(len(d.digits))
            # Conservative bound BEFORE forming a potentially enormous
            # decimal integer or power-of-ten denominator.
            if L.bits is not None and x and 4*max(len(d.digits)+max(d.exponent,0),max(-d.exponent,0))>L.bits:raise Refused("Bayesian decimal coefficient conversion width")
        return F(x)
    if type(x)is int or isinstance(x,F):return F(x)
    raise ValueError("exact finite parameter scalar")
def pair(p,L=None):
    a,b=(q(x,L)for x in p)
    if not 0<=a<=b:raise ValueError("nonnegative directed scalar")
    return a,b
def guard(L,*v):
    if L.bits is not None and any(max(x.numerator.bit_length(),x.denominator.bit_length())>L.bits for x in v):raise Refused("Bayesian exact rational limbs")
def add(x,y,L):
    z=x[0]+y[0],x[1]+y[1];guard(L,*z);return z
def mul(x,y,L):
    z=x[0]*y[0],x[1]*y[1];guard(L,*z);return z
def div(x,y,L):
    if y[0]<=0:raise Refused("Bayesian positive denominator unresolved")
    z=x[0]/y[1],x[1]/y[0];guard(L,*z);return z
def vbytes(x):
    return 1+(x.numerator.bit_length()+7)//8+(x.denominator.bit_length()+7)//8
def ebytes(e):
    return 1+sum(2+(r.bit_length()+7)//8+sum(1+(n.bit_length()+7)//8 for n in c)for r,c in e)
def pbytes(p):return 2+sum(map(vbytes,p))

def u(n):
    if type(n)is not int or n<0:raise ValueError("unsigned integer")
    b=bytearray()
    while n>=128:b.append((n&127)|128);n>>=7
    b.append(n);return bytes(b)
def rational(x):return u(x.numerator)+u(x.denominator)
class Read:
    def __init__(self,w,L):self.w=w;self.i=0;self.L=L
    def get(self,n):
        self.L.charge(n)
        if n<0 or self.i+n>len(self.w):raise ValueError("truncated Bayesian wire")
        z=self.w[self.i:self.i+n];self.i+=n;return z
    def uint(self):
        a=self.i;x=s=0
        while 1:
            b=self.get(1)[0]
            if self.L.bits is not None and s>self.L.bits+7:raise Refused("Bayesian wire integer width")
            x|=(b&127)<<s
            if not b&128:break
            s+=7
        if self.w[a:self.i]!=u(x):raise ValueError("noncanonical integer")
        return x
    def ratio(self):
        a,b=self.uint(),self.uint()
        if not b:raise ValueError("zero denominator")
        x=F(a,b);guard(self.L,x)
        if x.numerator!=a or x.denominator!=b:raise ValueError("nonprimitive ratio")
        return x

class Arena:
    """Append-only circuit; actual immutable positive support in alpha.
    Zero entries mean declared structural-zero outcomes, not Dir(0).
    The parameter prior is explicit; normalized probability-ticket scale
    in a point model does NOT identify a Dirichlet concentration.
    """
    def __init__(self,alpha,L):
        self.L=L;self.alpha=tuple(tuple(q(x,L)for x in r)for r in alpha)
        if any(not r or min(r)<0 or not any(r)for r in self.alpha):raise ValueError("actual parameter row support")
        for r in self.alpha:guard(L,*r)
        self.active=tuple(tuple(j for j,x in enumerate(r)if x)for r in self.alpha)
        self.params=tuple(tuple(r[j]for j in ids)for r,ids in zip(self.alpha,self.active))
        self.index=tuple({j:k for k,j in enumerate(ids)}for ids in self.active)
        self.tot=tuple(sum(r,F(0))for r in self.params)
        self.nodes=[];self.scopes=[];self.sizes=[];self.ids={};self.closed=False
        self.binding=None;self.parameter_token=None;self.revision=0
        self.owned=0;self.base=2+sum(2+sum(map(vbytes,r))+2*len(r)for r in self.alpha)
        L.take(self.base);self.owned=self.base
        try:self.zero=self.constant(ZERO);self.one=self.constant(ONE)
        except BaseException:self.close();raise
    def bind_program(self,P,parameter_token):
        from marked_latent_fact_forest import row_binding
        if type(parameter_token)is not bytes or len(parameter_token)!=32:raise ValueError("actual immutable parameter-bank identity")
        if len(P.choices)!=len(self.alpha)or any(tuple(bool(x)for x in c.tickets)!=tuple(bool(x)for x in a)for c,a in zip(P.choices,self.alpha)):raise ValueError("same actual fixed physical draw support")
        b=row_binding(P)
        if self.binding is None:self.binding=b;self.parameter_token=parameter_token
        elif self.parameter_token!=parameter_token or b!=self.binding:raise ValueError("actual same semantic row identities across resets; verified migration required")
    def prior_wire(self):
        return b'BYP1'+u(len(self.alpha))+b''.join(u(len(r))+b''.join(rational(x)for x in r)for r in self.alpha)
    @classmethod
    def read_prior(cls,w,L):
        R=Read(w,L)
        if R.get(4)!=b'BYP1':raise ValueError("Bayesian prior tag")
        rs=[]
        for _ in range(R.uint()):rs.append(tuple(R.ratio()for _ in range(R.uint())))
        if R.i!=len(w):raise ValueError("trailing prior bytes")
        return cls(tuple(rs),L)
    def _add(self,k,K):
        self.L.charge()
        v=self.ids.get(k)
        if v is not None:return v
        n=8+len(K)+(pbytes(k[1])if k[0]==C else 0)
        self.L.take(n)
        i=len(self.nodes)
        try:
            self.nodes.append(k);self.scopes.append(K);self.sizes.append(n);self.ids[k]=i
        except BaseException:
            del self.nodes[i:];del self.scopes[i:];del self.sizes[i:];self.ids.pop(k,None);self.L.release(n);raise
        self.owned+=n;return i
    def constant(self,p):
        z=pair(p,self.L);guard(self.L,*z);return self._add((C,z),frozenset())
    def mark(self,m):
        if len(m)!=3 or m[0]!='choice':raise ValueError("actual first/fresh physical draw mark")
        _,r,j=m
        if type(r)is not int or type(j)is not int or not 0<=r<len(self.alpha)or j not in self.index[r]:raise ValueError("mark outside actual prior support")
        if len(self.params[r])==1:return self.one
        return self._add((V,r,self.index[r][j]),frozenset((r,)))
    def var(self,r,k):
        if type(r)is not int or type(k)is not int or not 0<=r<len(self.params)or not 0<=k<len(self.params[r]):raise ValueError("actual variable")
        if len(self.params[r])==1:return self.one
        return self._add((V,r,k),frozenset((r,)))
    def _op(self,tag,a,b):
        self.L.charge()
        if not (type(a)is int and type(b)is int and 0<=a<len(self.nodes)and 0<=b<len(self.nodes)):raise ValueError("circuit node reference")
        if tag==A:
            if a==self.zero:return b
            if b==self.zero:return a
        elif tag==M:
            if a==self.zero or b==self.zero:return self.zero
            if a==self.one:return b
            if b==self.one:return a
        else:raise ValueError("actual circuit operator")
        x,y=self.nodes[a],self.nodes[b]
        if x[0]==y[0]==C:
            return self.constant((add if tag==A else mul)(x[1],y[1],self.L))
        if a>b:a,b=b,a
        return self._add((tag,a,b),self.scopes[a]|self.scopes[b])
    def add(self,a,b):return self._op(A,a,b)
    def mul(self,a,b):return self._op(M,a,b)
    def power(self,a,n):
        if type(n)is not int or n<0:raise ValueError("nonnegative exponent")
        z=self.one
        while n:
            self.L.charge()
            if n&1:z=self.mul(z,a)
            n>>=1
            if n:a=self.mul(a,a)
        return z
    def product(self,nodes):
        # Balanced by current actual multiplicity; independent of values.
        a=list(nodes);self.L.take(2*len(a));held=2*len(a)
        try:
            if not a:return self.one
            while len(a)>1:
                b=[]
                for i in range(0,len(a)-1,2):b.append(self.mul(a[i],a[i+1]))
                if len(a)&1:b.append(a[-1])
                a=b
            return a[0]
        finally:self.L.release(held)
    def snapshot(self):return len(self.nodes)
    def rollback(self,n):
        # Caller guarantees no returned/current roots reference this suffix.
        if not 2<=n<=len(self.nodes):raise ValueError("actual arena cut")
        z=0
        for i in range(len(self.nodes)-1,n-1,-1):
            del self.ids[self.nodes[i]];z+=self.sizes[i]
        del self.nodes[n:];del self.scopes[n:];del self.sizes[n:];self.owned-=z;self.L.release(z);self.revision+=1
    def close(self):
        if not self.closed:
            self.closed=True;self.L.release(self.owned);self.owned=0
            self.nodes.clear();self.scopes.clear();self.sizes.clear();self.ids.clear()
    def monomial(self,e):
        return self.product(self.power(self.var(r,j),n)for r,c in e for j,n in enumerate(c)if n)
    def from_poly(self,P,endpoint=None):
        """None preserves directed coefficients, 0/1 chooses exact
        rational lower/upper polynomial (new proper law if normalized)."""
        z=self.zero
        for e,p in P.terms.items():
            self.L.charge()
            w=p if endpoint is None else (p[endpoint],)*2
            z=self.add(z,self.mul(self.constant(w),self.monomial(e)))
        return z
    def factors(self,root):
        """Flatten actual product DAG using MULTIPLICITIES, not visited
        occurrence identity. Every shared product contributes each use."""
        L=self.L;D={root:1};keep=set();todo=[root];held=0
        def bump(i,n):
            a=D.get(i,0);b=a+n
            z=(b.bit_length()+7)//8-(a.bit_length()+7)//8
            if z:L.take(z)
            D[i]=b;return z
        try:
            while todo:
                i=todo.pop();L.charge()
                if i in keep:continue
                L.take(2);held+=2;keep.add(i)
                w=self.nodes[i]
                if w[0]==M:todo.extend(w[1:])
            L.take(len(keep)+1);held+=len(keep)+1
            for i in sorted(keep,reverse=True):
                L.charge();w=self.nodes[i]
                if w[0]!=M:continue
                n=D.pop(i,0)
                for j in w[1:]:
                    held+=bump(j,n)
            return tuple(self.power(i,n)for i,n in sorted(D.items())if n)
        finally:L.release(held)
    def evaluate(self,root,rows):
        """Actual rational parameter law evaluation, useful for finite
        moment quadrature. Directed constants still yield enclosures."""
        x=tuple(tuple(q(v,self.L)for v in r)for r in rows)
        if len(x)!=len(self.params)or any(len(r)!=len(a)or min(r)<0 or sum(r)!=1 for r,a in zip(x,self.params)):raise ValueError("actual parameter simplex")
        L=self.L;todo=[root];S=set();refs=Counter();P={};held=vector=0
        try:
            while todo:
                i=todo.pop();L.charge()
                if i in S:continue
                L.take(3);held+=3;S.add(i);w=self.nodes[i]
                if w[0]in(A,M):
                    for j in w[1:]:refs[j]+=1;todo.append(j)
            refs[root]+=1
            for i in sorted(S):
                L.charge();w=self.nodes[i];t=w[0]
                if t==C:p=w[1];children=()
                elif t==V:p=(x[w[1]][w[2]],)*2;children=()
                else:
                    children=w[1:];p=(add if t==A else mul)(P[children[0]],P[children[1]],L)
                n=pbytes(p)+2;L.take(n);vector+=n;P[i]=p
                for j in children:
                    refs[j]-=1
                    if not refs[j]:
                        n=pbytes(P.pop(j))+2;L.release(n);vector-=n
            return P[root]
        finally:L.release(held+vector)

def exadd(e,f,L):
    L.charge(1+len(e)+len(f))
    d=dict(e)
    for r,c in f:
        b=d.get(r)
        d[r]=c if b is None else tuple(x+y for x,y in zip(b,c))
    return tuple(sorted(d.items()))
def unit(r,k,d):return ((r,tuple(int(i==k)for i in range(d))),)
def rpow(x,n,L):
    z=F(1)
    while n:
        L.charge()
        if n&1:z*=x;guard(L,z)
        n>>=1
        if n:x*=x;guard(L,x)
    return z

class Poly:
    """Sparse positive monomial endpoints. Holds actual named cells;
    public caller closes after consuming. No assumption of exact boxes."""
    def __init__(self,L):self.L=L;self.terms={};self.cells=0;self.closed=False
    def put(self,e,p):
        self.L.charge();p=pair(p,self.L);guard(self.L,*p)
        old=self.terms.get(e)
        o=0 if old is None else ebytes(e)+pbytes(old)+2
        n=0 if not p[1]else ebytes(e)+pbytes(p)+2
        if n>o:self.L.take(n-o)
        try:
            if n:self.terms[e]=p
            else:self.terms.pop(e,None)
        except BaseException:
            if n>o:self.L.release(n-o)
            raise
        if n<o:self.L.release(o-n)
        self.cells+=n-o
    def add(self,e,p):self.put(e,add(self.terms.get(e,ZERO),p,self.L))
    def close(self):
        if not self.closed:self.closed=True;self.L.release(self.cells);self.cells=0;self.terms.clear()
    def copy(self):
        P=Poly(self.L)
        try:
            for e,w in self.terms.items():P.put(e,w)
            return P
        except BaseException:P.close();raise
    def exact(self):return all(a==b for a,b in self.terms.values())

class Moments:
    """Exact Dirichlet expectation, or termwise simplex maximum.
    A max-mode eliminated row is NOT a marginalization of a posterior.
    """
    def __init__(self,D,max_rows,offsets):
        self.D=D;self.L=D.L;self.max=frozenset(max_rows);self.offsets=offsets;self.memo={};self.held=0
    def get(self,r,c):
        L=self.L;k=(r,c);x=self.memo.get(k)
        if x is not None:return x
        L.charge(1+len(c));n=sum(c)
        if r in self.max:
            if r in self.offsets:
                c=tuple(a-b for a,b in zip(c,self.offsets[r]))
                if min(c)<0:raise AssertionError("global guaranteed row counts")
                n=sum(c)
            x=F(1)
            for z in c:
                if z:x*=rpow(F(z,n),z,L);guard(L,x)
        elif hasattr(self.D,"prior_moment"):
            x=self.D.prior_moment(r,c);guard(L,x)
            if not 0<=x<=1:raise ValueError("actual independent simplex-row prior moment")
        else:
            x=F(1);j=0;t=self.D.tot[r]
            L.charge(n)
            for a,k0 in zip(self.D.params[r],c):
                for i in range(k0):
                    x*= (a+i)/(t+j);j+=1;guard(L,x)
        z=3+sum(1+(a.bit_length()+7)//8 for a in c)+vbytes(x)
        # Cache only within actual remaining named cells; direct exact
        # recomputation otherwise. No invented cache capacity.
        if L.live+z<=L.cells:
            L.take(z);self.held+=z;self.memo[k]=x
        return x
    def drop(self,e,K):
        a=[];v=F(1)
        for r,c in e:
            if r in K:a.append((r,c))
            else:v*=self.get(r,c);guard(self.L,v)
        return tuple(a),v
    def close(self):self.L.release(self.held);self.held=0;self.memo.clear()

@dataclass(frozen=True)
class ProjectionReceipt:
    residual_keys:int
    max_retained_rows:int
    max_terms:int
    term_products:int

def project(D,root,keep=(),*,max_rows=(),offsets=None,receipt=False):
    """Exact row projection (unless max_rows explicitly makes UPPER
    envelope). At MUL preserve row intersection before integrating.
    Intermediate supports contain only the actual row separator; a row
    may repeat through different physical draws and DAG product uses.
    Task (node,kept-scope) memoization plus exact local last-use release.
    On Refused no partial polynomial is returned.
    """
    L=D.L;K=frozenset(keep);U=frozenset(max_rows)
    if not 0<=root<len(D.nodes)or not K<=D.scopes[root]or U&K or not U<=D.scopes[root]:raise ValueError("actual projection scope")
    def key(i,k):return i,k&D.scopes[i]
    offsets={}if offsets is None else dict(offsets)
    if not set(offsets)<=U or any(len(c)!=len(D.params[r])or min(c)<0 for r,c in offsets.items()):raise ValueError("actual guaranteed count offsets")
    # Verify the actual complete structural support; after projection
    # multiply the entire result by those factored θ^offset monomials.
    if offsets:
        v=dict(common_counts(D,root,offsets))
        if any(any(a>b for a,b in zip(c,v.get(r,(0,)*len(c))))for r,c in offsets.items()):raise ValueError("offset not guaranteed on every actual monomial")
    root=(root,K);Todo=[root];E={};refs=Counter();out={};held=0;T=Moments(D,U,offsets);maxterms=products=0
    try:
        while Todo:
            k=Todo.pop();L.charge()
            if k in E:continue
            i,J=k;n=D.nodes[i]
            if n[0]==A:children=tuple(key(j,J)for j in n[1:])
            elif n[0]==M:
                shared=D.scopes[n[1]]&D.scopes[n[2]]
                children=tuple(key(j,J|shared)for j in n[1:])
            else:children=()
            z=5+len(J)+sum(3+len(v[1])for v in children);L.take(z);held+=z;E[k]=children
            for j in children:refs[j]+=1;Todo.append(j)
        refs[root]+=1
        order=sorted(E,key=lambda k:(k[0],len(k[1]),tuple(sorted(k[1]))));L.take(len(order));held+=len(order)
        for k in order:
            i,J=k;n=D.nodes[i];ch=E[k];P=Poly(L)
            try:
                if n[0]==C:P.put((),n[1])
                elif n[0]==V:
                    r,j=n[1:];e=unit(r,j,len(D.params[r]))
                    a,b=T.drop(e,J);P.put(a,(b,b))
                elif n[0]==A:
                    for child in ch:
                        for e,w in out[child].terms.items():P.add(e,w)
                elif n[0]==M:
                    X,Y=(out[t]for t in ch)
                    L.charge(len(X.terms)*len(Y.terms));products+=len(X.terms)*len(Y.terms)
                    for e,w in X.terms.items():
                        for f,z in Y.terms.items():
                            g=exadd(e,f,L)
                            # A mixed prior can canonicalize its EXACT prior support
                            # (e.g. one-hot persistent identity rows). Never apply
                            # this rewrite to termwise max/offset envelopes.
                            if not U and hasattr(D,"reduce_exponents"):
                                g=D.reduce_exponents(g)
                                if g is None:continue
                            g,b=T.drop(g,J);P.add(g,mul(mul(w,z,L),(b,b),L))
                else:raise ValueError("actual DAG operator")
                maxterms=max(maxterms,len(P.terms));out[k]=P
            except BaseException:P.close();raise
            for child in ch:
                refs[child]-=1
                if not refs[child]:out.pop(child).close()
        p=out.pop(root)
        if out:p.close();raise AssertionError("actual projection last uses")
        report=ProjectionReceipt(len(E),max(map(lambda k:len(k[1]),E)),maxterms,products)
        return (p,report)if receipt else p
    finally:
        for p in out.values():p.close()
        T.close();L.release(held)

def integral(D,root,receipt=False):
    P,R=project(D,root,receipt=True)
    try:
        v=P.terms.get((),ZERO)
        if any(e for e in P.terms):raise AssertionError("constant projection")
        return (v,R)if receipt else v
    finally:P.close()

def common_counts(D,root,rows):
    """Componentwise minimum exponents over ALL possible monomials.
    For positive sums take minima, products add. A directed lower zero
    never deletes possible upper-positive support. Intended exact
    count factoring before making a prospective envelope."""
    L=D.L;R=frozenset(rows)&D.scopes[root];S=set();todo=[root];refs=Counter();out={};held=vector=0
    def size(d):return ebytes(tuple(sorted(d.items())))+1
    try:
        while todo:
            i=todo.pop();L.charge()
            if i in S:continue
            L.take(3);held+=3;S.add(i);w=D.nodes[i]
            if w[0]in(A,M):
                for j in w[1:]:refs[j]+=1;todo.append(j)
        refs[root]+=1
        for i in sorted(S):
            L.charge();w=D.nodes[i];t=w[0]
            if t==C:x={};ch=()
            elif t==V:
                r,k=w[1:];x=dict(unit(r,k,len(D.params[r])))if r in R else {};ch=()
            else:
                ch=w[1:];a,b=(out[j]for j in ch)
                if t==M:x=dict(exadd(tuple(sorted(a.items())),tuple(sorted(b.items())),L))
                else:
                    x={}
                    for r in a.keys()&b.keys():
                        v=tuple(min(c,d)for c,d in zip(a[r],b[r]))
                        if any(v):x[r]=v
            n=size(x);L.take(n);vector+=n;out[i]=x
            for j in ch:
                refs[j]-=1
                if not refs[j]:
                    n=size(out.pop(j));L.release(n);vector-=n
        return tuple(sorted(out[root].items()))
    finally:L.release(held+vector)

def shift(e,r,j,delta,width):
    d=dict(e);x=list(d.get(r,(0,)*width));x[j]+=delta
    if min(x)<0:raise AssertionError("negative monomial exponent")
    if any(x):d[r]=tuple(x)
    else:d.pop(r,None)
    return tuple(sorted(d.items()))
def pool(D,P):
    """Exact simplex identity θ^c sum_j θ[r,j] = θ^c.
    Common positive amount is removed from ALL siblings and added to
    their parent. Exact or directed endpoint polynomials unchanged on
    every simplex. Only support-nonincreasing moves are attempted.
    Transactional output; resource refusal discards scratch.
    """
    Q=P.copy();L=D.L
    try:
        while True:
            chosen=None
            for e,w in Q.terms.items():
                L.charge()
                if not w[0]:continue
                for r,c in e:
                    width=len(c)
                    for j,n in enumerate(c):
                        if not n:continue
                        a=shift(e,r,j,-1,width)
                        S=tuple(shift(a,r,k,1,width)for k in range(width))
                        L.charge(width)
                        z=min(Q.terms.get(x,ZERO)[0]for x in S)
                        if z and (a in Q.terms or any(Q.terms[x][1]==z for x in S)):
                            chosen=(a,S,z);break
                    if chosen:break
                if chosen:break
            if chosen is None:return Q
            a,S,z=chosen
            # Parent distinct from all siblings. Any exception invalidates
            # only scratch Q, never the caller's old polynomial.
            for x in S:
                l,h=Q.terms[x];Q.put(x,(l-z,h-z))
            Q.add(a,(z,z))
    except BaseException:Q.close();raise

@dataclass(frozen=True)
class Component:
    root:int
    rows:frozenset
    mass:tuple
@dataclass(frozen=True)
class Trial:
    owner:object
    revision:int
    epoch:int
    components:tuple
    probability:tuple
    reports:tuple
    reference:object=None # None = absolute probability; bytes = relative evidence
@dataclass(frozen=True)
class Envelope:
    owner:object
    revision:int
    epoch:int
    old_root:int
    components:tuple
    beta:F
    report:ProjectionReceipt

class Bank:
    """Exact factor-history posterior across independent semantic resets.
    Every component density is polynomial × independent prior, normalized
    by actual integral. New marked factors join ONLY overlapping row
    components; disjoint ones cancel in the predictive evidence ratio.
    A stage is immutable; commit only the actual observed event.
    """
    def __init__(self,D):
        self.D=D;self.components=();self.epoch=0
    def _check(self,components):
        used=set();prev=-1
        for c in components:
            if not 0<=c.root<len(self.D.nodes)or c.rows!=self.D.scopes[c.root] or not c.rows or used&c.rows or c.mass[0]<=0 or min(c.rows)<=prev:raise ValueError("actual ordered disjoint normalized posterior factors")
            prev=min(c.rows);used.update(c.rows)
    def stage(self,root,input_mass):
        return self._stage(root,input_mass,None)
    def stage_relative(self,root,reference_token,input_mass=ONE):
        """Relative evidence against SAME actual positive causal
        reference. No probability≤1 clamp. Parameter posterior itself
        unaffected by caller's parameter-independent reference mass."""
        if type(reference_token)is not bytes or len(reference_token)!=32:raise ValueError("actual common reference binding")
        return self._stage(root,input_mass,reference_token)
    def _stage(self,root,input_mass,reference):
        D=self.D;L=D.L;Z=pair(input_mass,L)
        if Z[0]<=0:raise Refused("actual common input mass lower unresolved")
        old=self.components;self._check(old)
        new=D.factors(root);p=ONE
        # Use actual factor scope hypergraph, including old correlated
        # roots. Constants affect evidence but not parameter posterior.
        kept=[]
        for a in new:
            if not D.scopes[a]:p=mul(p,integral(D,a),L)
            else:kept.append(a)
        n=len(old);R=tuple(c.root for c in old)+tuple(kept);m=len(R)
        H=list(range(m));owner={};held=3*m+sum(len(D.scopes[a])for a in R);L.take(held)
        def find(i):
            while H[i]!=i:H[i]=H[H[i]];i=H[i]
            return i
        def join(i,j):
            a,b=find(i),find(j)
            if a!=b:H[max(a,b)]=min(a,b)
        try:
            for i,a in enumerate(R):
                for r in D.scopes[a]:
                    L.charge();j=owner.get(r)
                    if j is None:owner[r]=i
                    else:join(i,j)
            groups={}
            for i in range(m):groups.setdefault(find(i),[]).append(i)
            C0=[];reports=[]
            for I in groups.values():
                if I[-1]<n:
                    if len(I)!=1:raise AssertionError("disjoint old components")
                    C0.append(old[I[0]]);continue
                t=D.product(R[i]for i in I);v,report=integral(D,t,receipt=True)
                if v[0]<=0:raise Refused("actual positive posterior factor evidence unresolved")
                w=ONE
                for i in I:
                    if i<n:w=mul(w,old[i].mass,L)
                p=mul(p,div(v,w,L),L);reports.append(report)
                C0.append(Component(t,D.scopes[t],v))
            P=div(p,Z,L)
            if reference is None:P=P[0],min(F(1),P[1])
            if P[0]>P[1]or P[0]<=0:raise Refused("actual positive proper conditional evidence unresolved")
            B=tuple(sorted(C0,key=lambda c:min(c.rows)));self._check(B)
            return Trial(self,D.revision,self.epoch,B,P,tuple(reports),reference)
        finally:L.release(held)
    def predict(self,root,input_mass=ONE,reference=None):
        """Noncommitting posterior expectation of a complete positive
        observed-event factor. Zero lower/zero true mass allowed here
        (unlike actual conditioning commit). For a full-law response
        partition, evaluate each factor and intersect total=1.
        Auxiliary circuit products retained until caller exact collect;
        no rollback invalidates live input/response packet IDs."""
        D=self.D;L=D.L;Z=pair(input_mass,L)
        if Z[0]<=0 or type(root)is not int or not 0<=root<len(D.nodes):raise Refused("actual positive prediction normalizer")
        if reference is not None and(type(reference)is not bytes or len(reference)!=32):raise ValueError("actual relative evidence binding")
        touched=tuple(c for c in self.components if c.rows&D.scopes[root]);old=ONE
        for c in touched:old=mul(old,c.mass,L)
        t=D.product((root,*(c.root for c in touched)));new=integral(D,t)
        p=div(div(new,old,L),Z,L)
        if reference is None:p=p[0],min(F(1),p[1])
        if p[0]>p[1]:raise ArithmeticError("actual directed predictive enclosure")
        return p
    def commit(self,T):
        if T.owner is not self or T.revision!=self.D.revision or T.epoch!=self.epoch:raise ValueError("stale actual Bayesian stage")
        self._check(T.components);self.components=T.components;self.epoch+=1
    def observe(self,root,input_mass):
        T=self.stage(root,input_mass);self.commit(T);return T
    def marginal(self,rows):
        D=self.D;R=frozenset(rows)
        if any(type(r)is not int or not 0<=r<len(D.alpha)for r in R):raise ValueError("actual row subset")
        # Joint density over R remains a factorized expression. Unknown/
        # untouched rows have their original prior. No dropping interaction.
        out=[]
        try:
            for c in self.components:
                K=R&c.rows
                if K:
                    P=project(D,c.root,K);out.append((K,P,c.mass))
            return tuple(out)
        except BaseException:
            for _,p,_ in out:p.close()
            raise
    def expectation(self,e):
        """Actual posterior moment E[prod θ_rj**e_rj]. Kept rows are
        jointly integrated within each correlated component; no mean
        product for rows sharing earlier ambiguous draws."""
        D=self.D;L=D.L
        if type(e)is not tuple or tuple(sorted(r for r,c in e))!=tuple(r for r,c in e)or len(dict(e))!=len(e)or any(type(r)is not int or not 0<=r<len(D.params)or type(c)is not tuple or len(c)!=len(D.params[r])or any(type(n)is not int or n<0 for n in c)for r,c in e):raise ValueError("actual nonnegative moment exponents")
        R={r:c for r,c in e if any(c)};p=ONE;T=Moments(D,(),{})
        try:
            for c in self.components:
                J=frozenset(R)&c.rows
                if not J:continue
                f=tuple((r,R.pop(r))for r in sorted(J))
                P=project(D,c.root,J)
                try:
                    z=ZERO
                    for g,w in P.terms.items():
                        _,a=T.drop(exadd(g,f,L),frozenset());z=add(z,mul(w,(a,a),L),L)
                    p=mul(p,div(z,c.mass,L),L)
                finally:P.close()
            for r,n in R.items():
                a=T.get(r,n);p=mul(p,(a,a),L)
            z=p[0],min(F(1),p[1])
            if z[0]>z[1]:raise ArithmeticError("actual moment probability enclosure")
            return z
        finally:T.close()
    def row_means(self,rows=None):
        """Actual posterior mean law for a publicly fixed single draw.
        As a frozen operation bank this is ONLY a candidate, not an
        equivalent repeated-draw predictor. Hidden row selection and
        all-use likelihood still require the full joint factor state."""
        D=self.D;R=range(len(D.alpha))if rows is None else tuple(rows);out=[]
        for r in R:
            if type(r)is not int or not 0<=r<len(D.alpha):raise ValueError("actual row id")
            v=tuple(self.expectation(unit(r,k,len(D.params[r])))for k in range(len(D.params[r])))
            x=[ZERO]*len(D.alpha[r])
            for j,w in zip(D.active[r],v):x[j]=w
            out.append((r,tuple(x)))
        return tuple(out)
    def collect(self):
        """Exact reachable-circuit compaction. Caller must have released
        all external symbolic roots/trials and temporary projections.
        The only live roots are this committed Bank. No posterior change."""
        D=self.D;L=D.L;self._check(self.components)
        todo=[D.zero,D.one]+[c.root for c in self.components];S=set();held=0
        try:
            while todo:
                i=todo.pop();L.charge()
                if i in S:continue
                L.take(1);held+=1;S.add(i);w=D.nodes[i]
                if w[0]in(A,M):todo.extend(w[1:])
            if len(S)==len(D.nodes):return False
            L.take(8*len(S));held+=8*len(S)
            I={i:j for j,i in enumerate(sorted(S))};N=[];K=[];Z=[];H={}
            for i in sorted(S):
                w=D.nodes[i];L.charge()
                if w[0]in(A,M):w=(w[0],I[w[1]],I[w[2]])
                H[w]=len(N);N.append(w);K.append(D.scopes[i]);Z.append(D.sizes[i])
            C0=tuple(Component(I[c.root],c.rows,c.mass)for c in self.components)
            old=sum(D.sizes);new=sum(Z)
            D.zero=I[D.zero];D.one=I[D.one];D.nodes=N;D.scopes=K;D.sizes=Z;D.ids=H
            D.owned-=old-new;L.release(old-new);self.components=C0;D.revision+=1
            return True
        finally:L.release(held)
    def envelope(self,root,keep):
        D=self.D;L=D.L;K=frozenset(keep)
        c=next((x for x in self.components if x.root==root),None)
        if c is None or not K<=c.rows:raise ValueError("actual current component/retained rows")
        # Preserve the actual guaranteed counts on each omitted row,
        # even if the residual hidden correlations must be forgotten.
        e=common_counts(D,root,c.rows-K)
        P,R=project(D,root,K,max_rows=c.rows-K,offsets=e,receipt=True)
        try:
            t=D.from_poly(P,endpoint=1);v=integral(D,t)
            if v[0]<=0 or v[0]!=v[1]:raise AssertionError("positive exact envelope normalizer")
            B=[];z=v[1]
            if D.scopes[t]:B.append(Component(t,D.scopes[t],v))
            for r,n in e:
                h=D.monomial(((r,n),));p=integral(D,h)
                if p[0]<=0 or p[0]!=p[1]:raise AssertionError("actual conjugate count mass")
                B.append(Component(h,D.scopes[h],p));z*=p[1];guard(L,z)
            beta=min(F(1),c.mass[0]/z);guard(L,beta)
            return Envelope(self,D.revision,self.epoch,root,tuple(B),beta,R)
        finally:P.close()
    def replace(self,E):
        """Only prospective from current history. Actual external policy
        must charge the all-future beta debit and actual code/work; no
        return to old exact posterior after discarding its factors."""
        if E.owner is not self or E.revision!=self.D.revision or E.epoch!=self.epoch or E.beta<=0:raise ValueError("stale/invalid envelope")
        B=[c for c in self.components if c.root!=E.old_root]
        if len(B)+1!=len(self.components):raise ValueError("actual replaced component")
        B.extend(E.components)
        B=tuple(sorted(B,key=lambda c:min(c.rows)));self._check(B);self.components=B;self.epoch+=1

def kt_prior(P):
    """Declared universal multinomial KT prior on ACTUAL active row
    support. This is a candidate code, not inferred population belief."""
    return tuple(tuple(F(1,2)if x else F(0)for x in c.tickets)for c in P.choices)
def kt_regret(D,degrees):
    """Exact pathwise likelihood-ratio bound for this KT bank against
    ANY fixed point row parameters. 'degrees' is a proven upper on
    each row's total physical draw uses over the compared stream.
    Positive marginal over actual paths preserves this bound."""
    L=D.L;S=tuple(degrees);R=dict(S);z=F(1)
    if len(R)!=len(S)or any(type(r)is not int or not 0<=r<len(D.params)or type(n)is not int or n<0 for r,n in R.items()):raise ValueError("actual total draw bounds")
    for r,a in enumerate(D.params):
        if a!=tuple(F(1,2)for _ in a):raise ValueError("declared exact KT prior")
        n=R.get(r,0)
        if type(n)is not int or n<0:raise ValueError("actual draw upper")
        k=len(a)
        if k==1:continue
        L.charge(n)
        for j in range(n):
            z*=F(k+2*j,1+2*j);guard(L,z)
    return z
def compiled_frame(D,X,seed,prepend,terminal,*,state_cells,parameter_token):
    """Actual marked forest adapter. Same physical row support. Caller
    provides actual complete terminal answer mass independent of θ except
    through facts, and same actual input normalizer X.mass.
    """
    from marked_latent_fact_forest import symbolic_expect
    D.bind_program(X.program,parameter_token)
    root=symbolic_expect(X,seed,prepend,terminal,state_cells=state_cells,alg=D)
    return root,pair(X.mass,D.L)

def observed_upper(D,root,input_mass):
    """Universal per-event conditional upper for ANY normalized prior
    or posterior on this fixed semantic parameter graph. No extra input
    replay; a bound, not the observed Bayesian likelihood."""
    Z=pair(input_mass,D.L)
    if Z[0]<=0:raise Refused("actual common input lower unresolved")
    P=project(D,root,max_rows=D.scopes[root])
    try:
        a=P.terms.get((),ZERO)[1]/Z[0];guard(D.L,a)
        return min(F(1),a)
    finally:P.close()
def observe_frame(B,X,seed,prepend,terminal,*,state_cells,parameter_token):
    """Transactional actual observed-frame commit. Source-only driver
    can use this on existing marked forests and retain complete score
    receipt; no grammar/provider replay here. Partial result is refusal."""
    D=B.D;n=D.snapshot()
    try:
        r,Z=compiled_frame(D,X,seed,prepend,terminal,state_cells=state_cells,parameter_token=parameter_token)
        T=B.stage(r,Z);B.commit(T);return T
    except BaseException:D.rollback(n);raise

def state_wire(B,binding):
    """Actual portable parameter-state payload for an EXACT committed
    density. The outer model/grammar/parameter prior and frame/old public
    state are separately bound by caller; no directed midpoint storage.
    Graph retains only reachable roots; no obsolete candidate nodes.
    """
    D=B.D;L=D.L;B._check(B.components)
    if type(binding)is not bytes or len(binding)!=32 or D.parameter_token!=binding:raise ValueError("actual outer CP/state binding digest and parameter identity")
    S=set();todo=[c.root for c in B.components];held=0
    try:
        while todo:
            i=todo.pop();L.charge()
            if i in S:continue
            L.take(1);held+=1;S.add(i);w=D.nodes[i]
            if w[0]in(A,M):todo.extend(w[1:])
        L.take(2*len(S));held+=2*len(S);I={i:j for j,i in enumerate(sorted(S))}
        out=bytearray()
        def emit(w):
            nonlocal held
            L.charge(len(w));L.take(len(w));held+=len(w);out.extend(w)
        emit(b'BYS1'+binding+sha256(D.prior_wire()).digest()+u(len(I)))
        for i in sorted(S):
            w=D.nodes[i];emit(bytes((w[0],)));L.charge()
            if w[0]==C:
                if w[1][0]!=w[1][1]:raise Refused("exact snapshot needs exact coefficients or declared new envelope law")
                emit(rational(w[1][0]))
            elif w[0]==V:emit(u(w[1])+u(w[2]))
            else:emit(u(I[w[1]])+u(I[w[2]]))
        emit(u(len(B.components)))
        for c in B.components:emit(u(I[c.root]))
        L.take(len(out));held+=len(out);return bytes(out)
    finally:L.release(held)
def read_state(D,w,binding):
    """Trusted actual committed snapshot, not proof of reachability.
    Valid new positive polynomial state is proper; rederive all masses.
    """
    if type(binding)is not bytes or len(binding)!=32 or D.parameter_token!=binding:raise ValueError("bind actual parameter program before restoring its committed state")
    R=Read(w,D.L)
    if R.get(4)!=b'BYS1'or R.get(32)!=binding or R.get(32)!=sha256(D.prior_wire()).digest():raise ValueError("actual bound Bayesian state")
    n=R.uint();D.L.take(n);I=[];k=D.snapshot()
    try:
        for i in range(n):
            t=R.get(1)[0]
            if t==C:x=R.ratio();j=D.constant((x,x))
            elif t==V:j=D.var(R.uint(),R.uint())
            elif t in(A,M):
                a,b=R.uint(),R.uint()
                if a>=i or b>=i:raise ValueError("actual topological references")
                j=(D.add if t==A else D.mul)(I[a],I[b])
            else:raise ValueError("actual graph tag")
            I.append(j)
        B=Bank(D);C0=[]
        for _ in range(R.uint()):
            i=R.uint()
            if i>=n:raise ValueError("actual component root")
            a=I[i];C0.append(Component(a,D.scopes[a],integral(D,a)))
        B.components=tuple(C0);B._check(B.components)
        if R.i!=len(w):raise ValueError("trailing Bayesian state")
        # No arbitrary graph gets claimed canonical; roundtrip equality.
        if state_wire(B,binding)!=w:raise ValueError("noncanonical Bayesian state")
        return B
    except BaseException:D.rollback(k);raise
    finally:D.L.release(n)

