"""Exact joint unnormalized attention group-algebra tensor trains.
Declared integer group coordinates, rational coefficients/character
specialization; no claim standard exponential floats are exact rationals.
Known valid additive updates, including arbitrary point/block additions and
subtractions. Value channels last, together with denominator coordinate.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict,Counter
from time import perf_counter

class Limit(Exception):pass

def f(x):
    if isinstance(x,F):return x
    if type(x) is int:return F(x)
    raise ValueError('declare exact rational scalar, not float')
def bit(x):return abs(x.numerator).bit_length()+x.denominator.bit_length()
class Ledger:
    """Actual rational operations plus bit/record accounting. Not a FLOP
    or wall-time model. Cap bounds per explicit matrix/workspace, not RSS."""
    def __init__(self,max_matrix_records=None,max_arithmetic=None,max_bits=None):
        self.ops=Counter();self.max_bits=max_bits;self.max_matrix_records=max_matrix_records
        self.max_arithmetic=max_arithmetic;self.arithmetic=0;self.scalar_bit_traffic=0;self.peak_scalar_bits=0
        self.peak_matrix_records=0;self.peak_workspace_records=0;self.matrix_builds=0;self.structure_visits=0
    def op(self,k,a,b):
        self.arithmetic+=1;self.ops[k]+=1
        if self.max_arithmetic is not None and self.arithmetic>self.max_arithmetic:raise Limit('rational-operation cap')
        z=a+b if k=='add' else a-b if k=='sub' else a*b if k=='mul' else a/b
        s=max(bit(a),bit(b),bit(z));self.scalar_bit_traffic+=bit(a)+bit(b)+bit(z);self.peak_scalar_bits=max(self.peak_scalar_bits,s)
        if self.max_bits is not None and s>self.max_bits:raise Limit('coefficient bit cap')
        return z
    def add(self,a,b):return self.op('add',a,b)
    def sub(self,a,b):return self.op('sub',a,b)
    def mul(self,a,b):return self.op('mul',a,b)
    def div(self,a,b):return self.op('div',a,b)
    def records(self,n,workspace=False):
        if self.max_matrix_records is not None and n>self.max_matrix_records:raise Limit('matrix/workspace record cap')
        if workspace:self.peak_workspace_records=max(self.peak_workspace_records,n)
        else:self.peak_matrix_records=max(self.peak_matrix_records,n);self.matrix_builds+=1
    def visit(self,n=1):self.structure_visits+=n
    def report(self):
        return dict(ops=dict(self.ops),arithmetic=self.arithmetic,scalar_bit_traffic=self.scalar_bit_traffic,peak_scalar_bits=self.peak_scalar_bits,
                    peak_matrix_records=self.peak_matrix_records,peak_workspace_records=self.peak_workspace_records,
                    matrix_builds=self.matrix_builds,structure_visits=self.structure_visits)

def accum(D,k,v,L):
    if not v:return
    z=L.add(D[k],v) if k in D else v
    if z:D[k]=z
    else:D.pop(k,None)
def vec(v):return tuple(f(x) for x in v)
def vadd(a,b,L):
    if len(a)!=len(b):raise ValueError('value dimensions')
    return tuple(L.add(x,y) if x and y else x or y for x,y in zip(a,b))
def vscale(a,b,L):
    if b==1:return tuple(a)
    return tuple(L.mul(x,b) if x and b else F(0) for x in a)
def moment_mul(a,b,L):
    """Dual-number moment algebra: Cartesian convolution weights multiply,
    token values add. Other correlated values can be represented directly
    by a vector coefficient tensor (not assumed this product law)."""
    if len(a)!=len(b):raise ValueError('moment dimensions')
    d=L.mul(a[0],b[0]) if a[0] and b[0] else F(0);p=[]
    for x,y in zip(a[1:],b[1:]):
        u=L.mul(x,b[0]) if x and b[0] else F(0);v=L.mul(a[0],y) if a[0] and y else F(0)
        p.append(L.add(u,v) if u and v else u or v)
    return (d,*p)
def output(a,L):
    if a[0]<0 or a[0]==0 and any(a[1:]):raise ValueError('invalid attention measure')
    return tuple(L.div(x,a[0]) for x in a[1:]) if a[0] else None

class Powers:
    def __init__(self,x,L):
        self.x=vec(x);self.L=L;self.cache={}
        if any(z<=0 for z in self.x):raise ValueError('positive rational character')
    def __call__(self,i,k):
        key=i,k
        if key not in self.cache:
            x=self.x[i];n=k;z=F(1)
            if n<0:x=self.L.div(F(1),x);n=-n
            while n:
                if n&1:z=self.L.mul(z,x)
                n>>=1
                if n:x=self.L.mul(x,x)
            self.cache[key]=z
        return self.cache[key]
    def key(self,k):
        if len(k)!=len(self.x):raise ValueError('key dimension')
        z=F(1)
        for i,a in enumerate(k):
            x=self(i,a)
            if x!=1:z=self.L.mul(z,x) if z!=1 else x
        return z

@dataclass(frozen=True)
class Mat:
    n:int
    m:int
    D:dict
    @classmethod
    def make(cls,n,m,D,L):
        if n<0 or m<0:raise ValueError('matrix shape')
        S={k:f(v) for k,v in D.items() if v}
        if any(not 0<=i<n or not 0<=j<m for i,j in S):raise ValueError('matrix entry')
        L.records(len(S));return cls(n,m,S)
    def rowmaps(self):
        R=defaultdict(dict)
        for (i,j),w in self.D.items():R[i][j]=w
        return R
    def mul(self,y,L):
        if self.m!=y.n:raise ValueError('matrix product')
        C={};R=y.rowmaps()
        for (i,k),x in self.D.items():
            for j,z in R.get(k,{}).items():
                accum(C,(i,j),L.mul(x,z),L)
        return Mat.make(self.n,y.m,C,L)
    def scale(self,x,L):
        return Mat.make(self.n,self.m,{k:L.mul(v,x) for k,v in self.D.items()} if x else {},L)
    def plus(self,y,L):
        if (self.n,self.m)!=(y.n,y.m):raise ValueError('matrix sum')
        D=dict(self.D)
        for k,v in y.D.items():accum(D,k,v,L)
        return Mat.make(self.n,self.m,D,L)
    def kron(self,y,L):
        D={(i*y.n+k,j*y.m+l):L.mul(x,z) for (i,j),x in self.D.items() for (k,l),z in y.D.items()}
        return Mat.make(self.n*y.n,self.m*y.m,D,L)
    def payload(self):return sum(bit(v) for v in self.D.values())
    @property
    def nnz(self):return len(self.D)

def rank_factor(M,L):
    """M=A B exactly. Sparse row-echelon basis, no tolerance/SVD.
    Each newly normalized residual has a fresh pivot; earlier coordinates
    of its source row plus the residual pivot form its coefficients."""
    R=M.rowmaps();basis=[];piv=[];selected=[];C={}
    for i in sorted(R):
        v=dict(R[i]);coeff={}
        for k,(p,e) in enumerate(zip(piv,basis)):
            L.visit();x=v.get(p,F(0))
            if not x:continue
            coeff[k]=x
            for j,y in e.items():
                t=L.mul(x,y);z=L.sub(v.get(j,F(0)),t)
                if z:v[j]=z
                else:v.pop(j,None)
        if v:
            p=min(v);z=v[p];coeff[len(basis)]=z;selected.append(i);piv.append(p)
            e={j:L.div(x,z) for j,x in v.items()};basis.append(e)
        C.update({(i,k):x for k,x in coeff.items() if x})
        L.records(len(C)+sum(len(e) for e in basis)+len(v),True)
    n=len(basis);D={(i,j):x for i,e in enumerate(basis) for j,x in e.items()}
    return Mat.make(M.n,n,C,L),Mat.make(n,M.m,D,L),tuple(selected)

def matrow(v,L):return Mat.make(1,len(v),{(0,j):x for j,x in enumerate(v) if x},L)
def rowvec(B,i):return tuple(B.D.get((i,j),F(0)) for j in range(B.m))
def matzero(a,b,L):return Mat.make(a,b,{},L)

class TT:
    """Finite joint coefficient tensor with d group exponent axes and
    final m-vector output core. Arbitrary rational signed internal factors;
    caller supplies legal positive-measure attention edits."""
    def __init__(self,d,m,cores,B,zero=False):
        self.d=d;self.m=m;self.cores=tuple(cores);self.B=B;self.zero=zero
        if d<0 or m<1:raise ValueError('TT dimension')
        if zero:
            self.ranks=tuple(0 for _ in range(d+1));return
        if len(cores)!=d or B.m!=m:raise ValueError('TT shape')
        r=[1]
        for G in cores:
            shapes={(A.n,A.m) for A in G.values()}
            if len(shapes)!=1:raise ValueError('core slices')
            a,b=next(iter(shapes))
            if a!=r[-1] or not b:raise ValueError('bond')
            r.append(b)
        if B.n!=r[-1]:raise ValueError('output')
        self.ranks=tuple(r)
    @classmethod
    def empty(cls,d,m,L):return cls(d,m,(),matzero(0,m,L),True)
    @classmethod
    def point(cls,key,v,L):
        k=tuple(key);v=vec(v)
        if any(type(x) is not int for x in k) or not v:raise ValueError('key/values')
        if not any(v):return cls.empty(len(k),len(v),L)
        A=Mat.make(1,1,{(0,0):F(1)},L)
        return cls(len(k),len(v),tuple({x:A} for x in k),matrow(v,L))
    @classmethod
    def separable(cls,axes,v,L):
        v=vec(v);axes=tuple({k:f(w) for k,w in a.items() if w} for a in axes)
        if any(not a for a in axes) or not any(v):return cls.empty(len(axes),len(v),L)
        if any(type(k) is not int for a in axes for k in a):raise ValueError('axis')
        return cls(len(axes),len(v),tuple({k:Mat.make(1,1,{(0,0):w},L) for k,w in a.items()} for a in axes),matrow(v,L))
    @classmethod
    def from_dict(cls,d,m,D,L):
        """Exact successive sparse unfolding factorization. At each cut
        only actual suffix/channel columns and nonzero predecessor rows;
        residual rows are rank basis, no full Cartesian tensor or prefix
        trie inflated rank. Full-column prefix interface => minimal ranks.
        """
        D={tuple(k):vec(v) for k,v in D.items() if any(v)}
        if any(len(k)!=d or len(v)!=m or any(type(x) is not int for x in k) for k,v in D.items()):raise ValueError('coefficient dictionary')
        if not D:return cls.empty(d,m,L)
        V={(0,k,j):x for k,v in D.items() for j,x in enumerate(v) if x};a=1;C=[]
        for i in range(d):
            I=tuple(sorted({(b,k[0]) for b,k,j in V}));J=tuple(sorted({(k[1:],j) for b,k,j in V}))
            ix={x:t for t,x in enumerate(I)};jx={x:t for t,x in enumerate(J)}
            M=Mat.make(len(I),len(J),{(ix[b,k[0]],jx[k[1:],j]):v for (b,k,j),v in V.items()},L)
            P,Q,_=rank_factor(M,L)
            if not P.m:return cls.empty(d,m,L)
            H=defaultdict(dict)
            for (r,c),v in P.D.items():b,k=I[r];H[k][b,c]=v
            C.append({k:Mat.make(a,P.m,G,L) for k,G in H.items() if G})
            a=P.m;V={(b,J[t][0],J[t][1]):v for (b,t),v in Q.D.items()}
            L.records(len(V),True)
        B=Mat.make(a,m,{(b,j):v for (b,k,j),v in V.items()},L)
        return cls(d,m,C,B)
    def shape(self):
        return dict(ranks=self.ranks,axis_sizes=[len(a) for a in self.cores],records=self.records(),coefficient_bits=self.payload())
    def records(self):return 0 if self.zero else sum(A.nnz for G in self.cores for A in G.values())+self.B.nnz
    def payload(self):return 0 if self.zero else sum(A.payload() for G in self.cores for A in G.values())+self.B.payload()
    def _same(self,y):
        if (self.d,self.m)!=(y.d,y.m):raise ValueError('TT dimensions')
    def scale(self,s,L):
        s=f(s)
        if self.zero or not s:return TT.empty(self.d,self.m,L)
        return TT(self.d,self.m,self.cores,self.B.scale(s,L))
    def add(self,y,L,reduce=True):
        self._same(y)
        if self.zero:return y
        if y.zero:return self
        if not self.d:
            return TT.point((),vadd(rowvec(self.B,0),rowvec(y.B,0),L),L)
        C=[]
        for i,(G,H) in enumerate(zip(self.cores,y.cores)):
            out={};a,b=self.ranks[i:i+2];c,d=y.ranks[i:i+2]
            for s in sorted(set(G)|set(H)):
                D=dict(G[s].D) if s in G else {}
                if s in H:D.update({(j+(a if i else 0),k+b):x for (j,k),x in H[s].D.items()})
                if D:out[s]=Mat.make(a+c if i else 1,b+d,D,L)
            C.append(out)
        D=dict(self.B.D);D.update({(i+self.B.n,j):x for (i,j),x in y.B.D.items()})
        z=TT(self.d,self.m,C,Mat.make(self.B.n+y.B.n,self.m,D,L))
        return z.reduce(L) if reduce else z
    def convolve(self,y,L,reduce=True):
        self._same(y)
        if self.zero or y.zero:return TT.empty(self.d,self.m,L)
        C=[]
        for G,H in zip(self.cores,y.cores):
            D={}
            for a,A in G.items():
                for b,B in H.items():
                    k=a+b;z=A.kron(B,L)
                    D[k]=D[k].plus(z,L) if k in D else z
            C.append({k:A for k,A in D.items() if A.D})
            if not C[-1]:return TT.empty(self.d,self.m,L)
        D={}
        for i in range(self.B.n):
            a=rowvec(self.B,i)
            for j in range(y.B.n):
                w=moment_mul(a,rowvec(y.B,j),L)
                D.update({(i*y.B.n+j,k):v for k,v in enumerate(w) if v})
        z=TT(self.d,self.m,C,Mat.make(self.B.n*y.B.n,self.m,D,L))
        return z.reduce(L) if reduce else z
    def reduce(self,L):
        if self.zero:return self
        if not self.B.D:return TT.empty(self.d,self.m,L)
        if not self.d:return TT.point((),rowvec(self.B,0),L)
        C=[dict(G) for G in self.cores];B=self.B
        # Full-column-rank left interfaces, by exact row rank factors.
        for i,G in enumerate(C):
            K=tuple(sorted(G));a,b=next(iter(G.values())).n,next(iter(G.values())).m
            D={(j*a+r,k):v for j,key in enumerate(K) for (r,k),v in G[key].D.items()}
            P,Q,_=rank_factor(Mat.make(len(K)*a,b,D,L),L)
            if not P.m:return TT.empty(self.d,self.m,L)
            H=defaultdict(dict)
            for (j,k),v in P.D.items():H[K[j//a]][j%a,k]=v
            C[i]={s:Mat.make(a,P.m,D0,L) for s,D0 in H.items() if D0}
            if i+1<len(C):
                U={s:Q.mul(A,L) for s,A in C[i+1].items()}
                C[i+1]={s:A for s,A in U.items() if A.D}
                if not C[i+1]:return TT.empty(self.d,self.m,L)
            else:B=Q.mul(B,L)
        # Full-row-rank right interfaces. Earlier left interfaces multiply
        # by full-column-rank factors, so all final cut ranks are minimal.
        P,B,_=rank_factor(B,L)
        if not P.m:return TT.empty(self.d,self.m,L)
        C[-1]={s:A.mul(P,L) for s,A in C[-1].items()}
        C[-1]={s:A for s,A in C[-1].items() if A.D}
        if not C[-1]:return TT.empty(self.d,self.m,L)
        for i in range(len(C)-1,0,-1):
            G=C[i];K=tuple(sorted(G));a,b=next(iter(G.values())).n,next(iter(G.values())).m
            D={(r,j*b+k):v for j,key in enumerate(K) for (r,k),v in G[key].D.items()}
            P,Q,_=rank_factor(Mat.make(a,len(K)*b,D,L),L)
            if not P.m:return TT.empty(self.d,self.m,L)
            H=defaultdict(dict)
            for (r,j),v in Q.D.items():H[K[j//b]][r,j%b]=v
            C[i]={s:Mat.make(Q.n,b,D0,L) for s,D0 in H.items() if D0}
            U={s:A.mul(P,L) for s,A in C[i-1].items()}
            C[i-1]={s:A for s,A in U.items() if A.D}
            if not C[i-1]:return TT.empty(self.d,self.m,L)
        return TT(self.d,self.m,C,B)
    def coefficient(self,key,L):
        if len(key)!=self.d:raise ValueError('key dimension')
        if self.zero:return (F(0),)*self.m
        v=matrow((F(1),),L)
        for k,G in zip(key,self.cores):
            if k not in G:return (F(0),)*self.m
            v=v.mul(G[k],L)
            if not v.D:return (F(0),)*self.m
        return rowvec(v.mul(self.B,L),0)
    def evaluate(self,x,L):
        if len(x)!=self.d:raise ValueError('query dimension')
        if self.zero:return (F(0),)*self.m
        W=Powers(x,L);v=matrow((F(1),),L)
        for i,G in enumerate(self.cores):
            D={};a,b=next(iter(G.values())).n,next(iter(G.values())).m
            for s,A in G.items():
                z=W(i,s)
                for k,w in A.D.items():accum(D,k,L.mul(w,z),L)
            v=v.mul(Mat.make(a,b,D,L),L)
            if not v.D:return (F(0),)*self.m
        return rowvec(v.mul(self.B,L),0)
    def expand(self,L,max_terms=None,max_prefixes=None):
        D={};visits=0
        if self.zero:return D
        def rec(i,k,v):
            nonlocal visits
            visits+=1
            if max_prefixes is not None and visits>max_prefixes:raise Limit('TT expansion prefix cap')
            if i==self.d:
                q=rowvec(v.mul(self.B,L),0)
                if any(q):
                    D[k]=q
                    if max_terms is not None and len(D)>max_terms:raise Limit('TT expansion term cap')
                return
            for s,A in self.cores[i].items():
                z=v.mul(A,L)
                if z.D:rec(i+1,k+(s,),z)
        rec(0,(),matrow((F(1),),L));L.visit(visits);return D
