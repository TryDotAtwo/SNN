"""Portable shared finite total operations and proper raw categorical heads.

No predetermined arithmetic: arbitrary finite mixed-radix input/output
maps, actual constant or coordinate-copy fallback plus sparse exact
exceptions, arbitrary composition by causal SSA caller. A physical
operation is shared across all actual uses. Native execution may choose
dense table/index, exact stored sparse fallback unchanged.

Raw head rows are proper integer-ticket mixtures of actual owner old
byte+STOP law and finite literal symbols. No hidden floating logits or
arbitrary fixed feature mask.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bisect import bisect_left
from causal_native_package import Reader,u,blob,finish,index

STOP=256
def nat(x):return type(x)is int and x>=0
def dims(X):
    if type(X)is not tuple or any(type(d)is not int or d<1 for d in X):raise ValueError("actual finite coordinate radices")
    return X
def values(T,X):
    if type(X)is not tuple or len(T)!=len(X)or any(not nat(x)or x>=d for x,d in zip(X,T)):raise ValueError("actual finite typed coordinate tuple")
    return X
def extent(T):
    n=1
    for d in T:n*=d
    return n
def flat(T,X):
    values(T,X);n=0
    for d,x in zip(T,X):n=n*d+x
    return n
def unflat(T,n):
    if not nat(n)or n>=extent(T):raise ValueError("actual mixed-radix code point")
    Q=[]
    for d in reversed(T):n,x=divmod(n,d);Q.append(x)
    return tuple(reversed(Q))
def vec(X):return u(len(X))+b"".join(map(u,X))
def readvec(R):return tuple(R.uint()for _ in range(R.uint()))
def _find(rows,k):
    lo=0;hi=len(rows)
    while lo<hi:
        m=(lo+hi)//2
        if rows[m][0]<k:lo=m+1
        else:hi=m
    return rows[lo][1]if lo<len(rows)and rows[lo][0]==k else None

@dataclass(frozen=True)
class Expr:
    kind:int # constant0, copy input coordinate1
    ref:int
    def __post_init__(self):
        if type(self.kind)is not int or self.kind not in(0,1)or not nat(self.ref):raise ValueError("actual finite coordinate expression")
    @classmethod
    def const(cls,v):return cls(0,v)
    @classmethod
    def copy(cls,i):return cls(1,i)
    def wire(self):return bytes((self.kind,))+u(self.ref)
    @classmethod
    def read(cls,R):return cls(R.raw(1)[0],R.uint())

@dataclass(frozen=True)
class Op:
    ins:tuple
    outs:tuple
    default:object=None # actual constant fallback tuple
    rows:tuple=() # sorted (flat actual input code, actual output tuple)
    coords:object=None # actual const/copy fallback expressions
    def __post_init__(self):
        dims(self.ins);dims(self.outs)
        if(self.default is None)==(self.coords is None):raise ValueError("exactly one actual finite fallback")
        if self.coords is None:values(self.outs,self.default)
        else:
            if type(self.coords)is not tuple or len(self.coords)!=len(self.outs)or any(not isinstance(e,Expr)for e in self.coords):raise ValueError("actual coordinate fallback")
            for e,d in zip(self.coords,self.outs):
                if e.kind:
                    if self.ins[index(e.ref,len(self.ins))]>d:raise ValueError("actual output radix admits entire copied input")
                elif e.ref>=d:raise ValueError("actual finite coordinate constant")
        if type(self.rows)is not tuple or any(type(r)is not tuple or len(r)!=2 or not nat(r[0])or r[0]>=extent(self.ins)for r in self.rows)or tuple(sorted(k for k,v in self.rows))!=tuple(k for k,v in self.rows)or len({k for k,v in self.rows})!=len(self.rows):raise ValueError("actual canonical sparse input rows")
        for k,v in self.rows:
            values(self.outs,v)
            if v==self.fallback(unflat(self.ins,k)):raise ValueError("redundant sparse operation exception")
    @classmethod
    def constant(cls,I,O,V):return cls(I,O,tuple(V))
    @classmethod
    def coordinate(cls,I,O,E):return cls(I,O,None,(),tuple(E))
    def fallback(self,X):
        return self.default if self.coords is None else tuple(X[e.ref]if e.kind else e.ref for e in self.coords)
    def apply(self,X):
        k=flat(self.ins,X);v=_find(self.rows,k)
        return self.fallback(X)if v is None else v
    def value_flat(self,k):return self.apply(unflat(self.ins,k))
    def with_row(self,X,Y):
        k=flat(self.ins,X);values(self.outs,Y);D=dict(self.rows)
        if Y==self.fallback(X):D.pop(k,None)
        else:D[k]=Y
        return Op(self.ins,self.outs,self.default,tuple(sorted(D.items())),self.coords)
    def wire(self):
        z=vec(self.ins)+vec(self.outs)+bytes((self.coords is not None,))
        z+=b"".join(map(u,self.default))if self.coords is None else b"".join(e.wire()for e in self.coords)
        return z+u(len(self.rows))+b"".join(u(k)+b"".join(map(u,v))for k,v in self.rows)
    @classmethod
    def read(cls,R):
        I,O=readvec(R),readvec(R);b=R.raw(1)[0]
        if b not in(0,1):raise ValueError("actual finite fallback tag")
        D=tuple(R.uint()for _ in O)if not b else None;C=tuple(Expr.read(R)for _ in O)if b else None;Q=tuple((R.uint(),tuple(R.uint()for _ in O))for _ in range(R.uint()));return cls(I,O,D,Q,C)


@dataclass(frozen=True)
class MatchOp:
    """Exact typed equality-conjunction compatibility, arbitrary signed
    meaning via nonnegative finite output tickets plus sparse exceptions.
    Optional compact physical basis; arbitrary total Op remains fallback.
    Both compared radices may differ: equality is equality of actual
    integer coordinate values, not equality of type identifiers."""
    ins:tuple
    outs:tuple
    pairs:tuple
    yes:tuple
    no:tuple
    rows:tuple=()
    def __post_init__(self):
        dims(self.ins);dims(self.outs);values(self.outs,self.yes);values(self.outs,self.no)
        if type(self.pairs)is not tuple or any(type(p)is not tuple or len(p)!=2 or not nat(p[0])or not nat(p[1])or not p[0]<p[1]<len(self.ins)for p in self.pairs)or tuple(sorted(set(self.pairs)))!=self.pairs:raise ValueError("actual ordered unique equality tests")
        if type(self.rows)is not tuple or any(type(r)is not tuple or len(r)!=2 or not nat(r[0])or r[0]>=extent(self.ins)for r in self.rows)or tuple(sorted(k for k,v in self.rows))!=tuple(k for k,v in self.rows)or len({k for k,v in self.rows})!=len(self.rows):raise ValueError("actual sparse compatibility exceptions")
        for k,v in self.rows:
            values(self.outs,v)
            if v==self.fallback(unflat(self.ins,k)):raise ValueError("redundant compatibility exception")
    def fallback(self,X):return self.yes if all(X[i]==X[j]for i,j in self.pairs)else self.no
    def apply(self,X):
        values(self.ins,X)
        v=_find(self.rows,flat(self.ins,X))if self.rows else None
        return self.fallback(X)if v is None else v
    def value_flat(self,k):return self.apply(unflat(self.ins,k))
    def with_row(self,X,Y):
        k=flat(self.ins,X);values(self.outs,Y);D=dict(self.rows)
        if Y==self.fallback(X):D.pop(k,None)
        else:D[k]=Y
        return MatchOp(self.ins,self.outs,self.pairs,self.yes,self.no,tuple(sorted(D.items())))
    def wire(self):
        return vec(self.ins)+vec(self.outs)+u(len(self.pairs))+b"".join(u(i)+u(j)for i,j in self.pairs)+b"".join(map(u,self.yes+self.no))+u(len(self.rows))+b"".join(u(k)+b"".join(map(u,v))for k,v in self.rows)
    @classmethod
    def read(cls,R):
        I,O=readvec(R),readvec(R);P=tuple((R.uint(),R.uint())for _ in range(R.uint()));Y,N=tuple(R.uint()for _ in O),tuple(R.uint()for _ in O)
        Q=tuple((R.uint(),tuple(R.uint()for _ in O))for _ in range(R.uint()));return cls(I,O,P,Y,N,Q)

@dataclass(frozen=True)
class Row:
    reserve:int=1
    literals:tuple=() # sorted (actual raw symbol0..256,positive ticket)
    def __post_init__(self):
        if not nat(self.reserve)or not self.reserve or type(self.literals)is not tuple or any(type(x)is not tuple or len(x)!=2 or not nat(x[0])or x[0]>STOP or not nat(x[1])or not x[1]for x in self.literals)or tuple(sorted(self.literals))!=self.literals or len({y for y,n in self.literals})!=len(self.literals):raise ValueError("actual strictly positive proper raw head")
    @property
    def total(self):return self.reserve+sum(n for y,n in self.literals)
    def target(self,y):return F(self.reserve,self.total),F(dict(self.literals).get(y,0),self.total)
    def emission(self):
        d=self.total;return Emission(F(self.reserve,d),tuple((y,F(n,d))for y,n in self.literals))
    def wire(self):return u(self.reserve)+u(len(self.literals))+b"".join(u(y)+u(n)for y,n in self.literals)
    @classmethod
    def read(cls,R):return cls(R.uint(),tuple((R.uint(),R.uint())for _ in range(R.uint())))

@dataclass(frozen=True)
class Head:
    keys:tuple
    default:Row=Row()
    rows:tuple=() # sorted flat code point -> actual raw Row
    def __post_init__(self):
        dims(self.keys)
        if not isinstance(self.default,Row)or type(self.rows)is not tuple or any(type(x)is not tuple or len(x)!=2 or not nat(x[0])or x[0]>=extent(self.keys)or not isinstance(x[1],Row)or x[1]==self.default for x in self.rows)or tuple(sorted(k for k,r in self.rows))!=tuple(k for k,r in self.rows)or len({k for k,r in self.rows})!=len(self.rows):raise ValueError("actual canonical finite raw head map")
    def row(self,X):
        r=_find(self.rows,flat(self.keys,X));return self.default if r is None else r
    def with_row(self,X,R):
        k=flat(self.keys,X);D=dict(self.rows)
        if R==self.default:D.pop(k,None)
        else:D[k]=R
        return Head(self.keys,self.default,tuple(sorted(D.items())))
    @property
    def old_floor(self):return min(F(r.reserve,r.total)for r in(self.default,*(r for k,r in self.rows)))
    def wire(self):return vec(self.keys)+self.default.wire()+u(len(self.rows))+b"".join(u(k)+r.wire()for k,r in self.rows)
    @classmethod
    def read(cls,R):
        T=readvec(R);d=Row.read(R);return cls(T,d,tuple((R.uint(),Row.read(R))for _ in range(R.uint())))

@dataclass(frozen=True)
class Emission:
    old:F
    literals:tuple # normalized exact positive literal masses
    def __post_init__(self):
        if not 0<=self.old<=1 or type(self.literals)is not tuple or any(not nat(y)or y>STOP or not 0<p<=1 for y,p in self.literals)or tuple(sorted(self.literals))!=self.literals or len({y for y,p in self.literals})!=len(self.literals)or self.old+sum(p for y,p in self.literals)!=1:raise ValueError("actual proper raw emission law")
    @classmethod
    def reserve(cls):return cls(F(1),())
    def target(self,y):return self.old,dict(self.literals).get(y,F(0))
    def probability(self,y,b):
        a,h=self.target(y);return a*F(b)+h
    def ratio(self,y,b):
        a,h=self.target(y);lo,hi=map(F,b)
        if not 0<lo<=hi<=1:raise ValueError("actual positive old target interval")
        return a+h/hi,a+h/lo
    @classmethod
    def mix(cls,rows):
        # Actual positive tickets; row entries are already proper.
        a=F(0);D={};n=0
        for w,R in rows:
            if not nat(w)or not isinstance(R,Emission):raise ValueError("actual positive emission mixture")
            if not w:continue
            n+=w;a+=w*R.old
            for y,p in R.literals:D[y]=D.get(y,F(0))+w*p
        if not n:return cls.reserve()
        return cls(a/n,tuple((y,p/n)for y,p in sorted(D.items())if p))

@dataclass(frozen=True)
class WordRow:
    reserve:int=1
    literals:tuple=() # sorted (actual raw field bytes,positive ticket)
    def __post_init__(self):
        if not nat(self.reserve)or not self.reserve or type(self.literals)is not tuple or any(type(x)is not tuple or len(x)!=2 or type(x[0])is not bytes or not nat(x[1])or not x[1]for x in self.literals)or tuple(sorted(self.literals))!=self.literals or len({w for w,n in self.literals})!=len(self.literals):raise ValueError("actual strictly positive proper raw field head")
    @property
    def total(self):return self.reserve+sum(n for w,n in self.literals)
    def target(self,w):return F(self.reserve,self.total),F(dict(self.literals).get(w,0),self.total)
    def emission(self):
        d=self.total;return WordEmission(F(self.reserve,d),tuple((w,F(n,d))for w,n in self.literals))
    def wire(self):return u(self.reserve)+u(len(self.literals))+b"".join(blob(w)+u(n)for w,n in self.literals)
    @classmethod
    def read(cls,R):return cls(R.uint(),tuple((R.blob(),R.uint())for _ in range(R.uint())))

@dataclass(frozen=True)
class WordHead:
    keys:tuple
    default:WordRow=WordRow()
    rows:tuple=()
    def __post_init__(self):
        dims(self.keys)
        if not isinstance(self.default,WordRow)or type(self.rows)is not tuple or any(type(x)is not tuple or len(x)!=2 or not nat(x[0])or x[0]>=extent(self.keys)or not isinstance(x[1],WordRow)or x[1]==self.default for x in self.rows)or tuple(sorted(k for k,r in self.rows))!=tuple(k for k,r in self.rows)or len({k for k,r in self.rows})!=len(self.rows):raise ValueError("actual canonical finite raw field head")
    def row(self,X):
        r=_find(self.rows,flat(self.keys,X));return self.default if r is None else r
    def with_row(self,X,R):
        k=flat(self.keys,X);D=dict(self.rows)
        if R==self.default:D.pop(k,None)
        else:D[k]=R
        return WordHead(self.keys,self.default,tuple(sorted(D.items())))
    @property
    def old_floor(self):return min(F(r.reserve,r.total)for r in(self.default,*(r for k,r in self.rows)))
    def wire(self):return vec(self.keys)+self.default.wire()+u(len(self.rows))+b"".join(u(k)+r.wire()for k,r in self.rows)
    @classmethod
    def read(cls,R):
        T=readvec(R);d=WordRow.read(R);return cls(T,d,tuple((R.uint(),WordRow.read(R))for _ in range(R.uint())))

@dataclass(frozen=True)
class WordEmission:
    old:F
    literals:tuple # actual finite raw words, each followed by STOP
    def __post_init__(self):
        if not 0<self.old<=1 or type(self.literals)is not tuple or any(type(w)is not bytes or not 0<p<=1 for w,p in self.literals)or tuple(sorted(self.literals))!=self.literals or len({w for w,p in self.literals})!=len(self.literals)or self.old+sum(p for w,p in self.literals)!=1:raise ValueError("actual proper raw field emission")
    @classmethod
    def reserve(cls):return cls(F(1),())
    def target(self,w):return self.old,dict(self.literals).get(w,F(0))
    def ratio(self,w,b):
        a,h=self.target(w);lo,hi=map(F,b)
        if not 0<lo<=hi<=1:raise ValueError("actual positive old complete field interval")
        return a+h/hi,a+h/lo
    def mass(self,prefix):
        p=tuple(prefix);n=len(p)
        if any(not nat(y)or y>STOP for y in p):raise ValueError("actual raw byte/STOP prefix")
        z=F(0)
        for w,a in self.literals:
            if n<=len(w)and tuple(w[:n])==p or n==len(w)+1 and p[-1]==STOP and tuple(w)==p[:-1]:z+=a
        return z
    @classmethod
    def mix(cls,rows):
        a=F(0);D={};n=0
        for w,R in rows:
            if not nat(w)or not isinstance(R,WordEmission):raise ValueError("actual proper field emission mixture")
            if not w:continue
            n+=w;a+=w*R.old
            for y,p in R.literals:D[y]=D.get(y,F(0))+w*p
        if not n:return cls.reserve()
        return cls(a/n,tuple((w,p/n)for w,p in sorted(D.items())if p))

@dataclass(frozen=True)
class LiteralRow:
    symbol:int
    def __post_init__(self):
        if not nat(self.symbol)or self.symbol>STOP:raise ValueError("actual literal raw byte/STOP")
    def emission(self):return Emission(F(0),((self.symbol,F(1)),))

@dataclass(frozen=True)
class LiteralHead:
    """Actual coordinate raw symbol renderer, no hidden 257-row table.
    Component has zero old reserve; full Output must guarantee its
    explicit proper old branch. This resolves exact count-attention
    mixture over actual next-symbol values.
    """
    keys:tuple
    expr:Expr
    def __post_init__(self):
        dims(self.keys)
        if not isinstance(self.expr,Expr):raise ValueError("actual literal finite coordinate")
        e=self.expr
        if e.kind:
            if self.keys[index(e.ref,len(self.keys))]>STOP+1:raise ValueError("actual entire raw copied symbol domain")
        elif e.ref>STOP:raise ValueError("actual raw symbol constant")
    def row(self,X):
        values(self.keys,X);return LiteralRow(X[self.expr.ref]if self.expr.kind else self.expr.ref)
    @property
    def old_floor(self):return F(0)
    def wire(self):return vec(self.keys)+self.expr.wire()
    @classmethod
    def read(cls,R):return cls(readvec(R),Expr.read(R))

@dataclass(frozen=True)
class AdaptiveHead:
    """Actual prequential raw count row state, explicit HeadWrite
    operation REQUIRED for observed updates. Base physical prior
    paid once, actual sparse count state separately priced.
    """
    base:object # Head or WordHead
    cap:int=0 # per literal count saturation, 0 exact count
    def __post_init__(self):
        if type(self.base)not in(Head,WordHead)or not nat(self.cap):raise ValueError("actual proper adaptive raw head")
    @property
    def keys(self):return self.base.keys
    @property
    def old_floor(self):return F(0) # no uniform all-history claim
    def row(self,X,counts=None):
        r=self.base.row(X)
        if not counts:return r
        D=dict(r.literals)
        for y,n in counts.items():D[y]=D.get(y,0)+n
        return type(r)(r.reserve,tuple(sorted(D.items())))
    def wire(self):return u(self.cap)+self.base.wire()
    @classmethod
    def read(cls,R,scope):
        c=R.uint();return cls((Head if scope==0 else WordHead).read(R),c)

