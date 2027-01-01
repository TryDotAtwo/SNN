"""Clock-free source relation action/representation proposal.

Actual source supplies typed exact feature vectors and CAUSAL action
labels. The endpoint relations are offered hypotheses, not hidden
supervision. No fixed group/family/clock. Reference arithmetic here
is rational; the closure theorem works over any field. Physical
partial-map CP pays the actual coefficient representation.

No data. Exact forced-path computation never guesses unseen columns.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from numbers import Rational
from itertools import chain
from causal_native_package import u,blob,Reader as Code,finish
from predictive_state_operations import Refused

def rat(x):
    if isinstance(x,bool)or not isinstance(x,Rational):raise ValueError('actual exact field coefficient')
    return F(x)
def vec(x,d):
    A=tuple(map(rat,x))
    if len(A)!=d:raise ValueError('actual vector width')
    return A
def zero(d):return (F(0),)*d
def unit(d,j):return tuple(F(i==j)for i in range(d))
def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))
def axpy(a,b,c):return tuple(x+c*y for x,y in zip(a,b))
def charge(W,n=1,records=0,kind='partial_action'):
    if W is not None:W.charge(n,records,kind)

class Span:
    """Canonical exact RREF row space. Named arithmetic/coeff records;
    rational limbs, Python memory and wall remain separately charged."""
    def __init__(self,d,rows=(),work=None):
        if type(d)is not int or d<0:raise ValueError('actual finite dimension')
        self.d=d;self.W=work;self.D={}
        for v in rows:self.add(v)
    @property
    def rank(self):return len(self.D)
    @property
    def pivots(self):return tuple(sorted(self.D))
    @property
    def rows(self):return tuple(self.D[i]for i in self.pivots)
    @property
    def free(self):return tuple(j for j in range(self.d)if j not in self.D)
    def reduce(self,v):
        x=vec(v,self.d)
        for j,a in sorted(self.D.items()):
            if x[j]:
                charge(self.W,self.d,(self.rank+1)*self.d,'partial_span_reduce');x=axpy(x,a,-x[j])
        return x
    def add(self,v):
        x=self.reduce(v);j=next((i for i,a in enumerate(x)if a),None)
        if j is None:return False
        q=x[j];charge(self.W,self.d,(self.rank+1)*self.d,'partial_span_pivot');x=tuple(a/q for a in x)
        for i,a in tuple(self.D.items()):
            if a[j]:
                charge(self.W,self.d,(self.rank+1)*self.d,'partial_span_rref');self.D[i]=axpy(a,x,-a[j])
        self.D[j]=x;return True
    def quotient(self,v):
        x=self.reduce(v);return tuple(x[j]for j in self.free)
    def lift(self,y):
        y=vec(y,self.d-self.rank);D=dict(zip(self.free,y));return tuple(D.get(j,F(0))for j in range(self.d))
    def kernel(self):
        R=[]
        for j in self.free:
            v=list(unit(self.d,j))
            for i,a in self.D.items():v[i]=-a[j]
            R.append(tuple(v))
        return tuple(R)

class PairSpan:
    """Simultaneous elimination of input rows and output rows.
    A zero input residual returns its exact output relation.
    """
    def __init__(self,n,m,work=None):
        self.n=n;self.m=m;self.W=work;self.D={}
    @property
    def rank(self):return len(self.D)
    @property
    def rows(self):return tuple(self.D[j]for j in sorted(self.D))
    def residual(self,x,y):
        a=vec(x,self.n);b=vec(y,self.m)
        for j,(u,v)in sorted(self.D.items()):
            if a[j]:
                c=a[j];charge(self.W,self.n+self.m,(len(self.D)+1)*(self.n+self.m),'partial_pair_reduce')
                a=axpy(a,u,-c);b=axpy(b,v,-c)
        return a,b
    def add(self,x,y):
        a,b=self.residual(x,y);j=next((i for i,z in enumerate(a)if z),None)
        if j is None:return b
        q=a[j];charge(self.W,self.n+self.m,(self.rank+1)*(self.n+self.m),'partial_pair_pivot');a=tuple(z/q for z in a);b=tuple(z/q for z in b)
        for i,(u,v)in tuple(self.D.items()):
            if u[j]:
                c=u[j];charge(self.W,self.n+self.m,(self.rank+1)*(self.n+self.m),'partial_pair_rref')
                self.D[i]=axpy(u,a,-c),axpy(v,b,-c)
        self.D[j]=a,b;return None

class Relations:
    """Exact source hypothesis compression: for each actual causal
    action label preserve the span of (input,output) pairs only.
    No raw occurrence tape retained by this algebraic object.
    """
    def __init__(self,d,work=None):
        if type(d)is not int or d<0:raise ValueError('actual feature dimension')
        self.d=d;self.W=work;self.D={}
    def declare(self,label):
        if type(label)is not bytes:raise ValueError('actual causal action code')
        if label not in self.D:self.D[label]=Span(2*self.d,work=self.W)
    def add(self,label,x,y):
        self.declare(label);self.D[label].add(vec(x,self.d)+vec(y,self.d))
    def rows(self,label):
        d=self.d;return tuple((z[:d],z[d:])for z in self.D[label].rows)
    def merge(self,dispatch):
        """Actual offered action aliases. Reuses relation spans, not
        corpus. Merged equality hypothesis is not observed truth."""
        R=Relations(self.d,self.W)
        for k in sorted(self.D):
            j=dispatch.get(k,k);R.declare(j)
            for x,y in self.rows(k):R.add(j,x,y)
        return R

@dataclass(frozen=True)
class Partial:
    n:int
    pairs:tuple
    def __post_init__(self):
        P=PairSpan(self.n,self.n)
        for x,y in self.pairs:
            z=P.add(x,y)
            if z is not None and any(z):raise ValueError('inconsistent actual partial map')
        if P.rows!=tuple(self.pairs):raise ValueError('canonical partial-map basis')
        object.__setattr__(self,'pairs',P.rows)
    @classmethod
    def build(cls,n,pairs,work=None):
        P=PairSpan(n,n,work)
        for x,y in pairs:
            z=P.add(x,y)
            if z is not None and any(z):raise ValueError('actual inconsistent action')
        return cls(n,P.rows)
    @property
    def rank(self):return len(self.pairs)
    @property
    def pivots(self):return tuple(next(i for i,z in enumerate(x)if z)for x,y in self.pairs)
    @property
    def free(self):
        p=set(self.pivots);return tuple(j for j in range(self.n)if j not in p)
    def domain(self,work=None):return Span(self.n,(x for x,y in self.pairs),work)
    def image(self,work=None):return Span(self.n,(y for x,y in self.pairs),work)
    def split(self,x,work=None):
        a=vec(x,self.n);v=zero(self.n)
        for p,(u,y)in zip(self.pivots,self.pairs):
            c=a[p]
            if c:
                charge(work,2*self.n,(self.rank+2)*2*self.n,'partial_action_apply')
                a=axpy(a,u,-c);v=axpy(v,y,c)
        return a,v
    def apply(self,x,work=None):
        a,v=self.split(x,work);return None if any(a)else v
    def canonical_extension(self,work=None,reversible=False):
        """One actual reference completion, NOT inferred unseen
        action. Zero on complement or extend two bases bijectively."""
        if not reversible:
            Q=list(self.pairs)+[(unit(self.n,j),zero(self.n))for j in self.free]
            return Partial.build(self.n,Q,work)
        X=self.domain(work);Y=self.image(work)
        if X.rank!=Y.rank:raise ValueError('no invertible completion')
        a=[];b=[]
        for j in range(self.n):
            e=unit(self.n,j)
            if X.add(e):a.append(e)
            if Y.add(e):b.append(e)
        return Partial.build(self.n,self.pairs+tuple(zip(a,b)),work)
    def inverse(self,work=None):
        if self.image(work).rank!=self.rank:raise ValueError('actual reversible partial support')
        return Partial.build(self.n,((y,x)for x,y in self.pairs),work)

def _kernel_images(W0,rows,reverse,work):
    P=PairSpan(W0.d-W0.rank,W0.d,work)
    for x,y in rows:
        if reverse:x,y=y,x
        z=P.add(W0.quotient(x),y)
        if z is not None and any(z):yield z

@dataclass(frozen=True)
class Closed:
    bank:object
    conflict:object
    rounds:int
    observed_rank:int

def close(R,collisions=(),readouts=(),reversible=False):
    """Least forced quotient kernel. All feasible LINEAR quotient
    representations with these selected source equations are
    quotients of this maximal-information representation. Reversible means each observed partial map extends
    to an invertible linear map, not a finite group assumption.
    """
    d=R.d;work=R.W;L=tuple(vec(x,d)for x in readouts);W=Span(d,collisions,work);rounds=0
    rows={k:R.rows(k)for k in sorted(R.D)};total=sum(len(A)for A in rows.values())
    def bad():
        return next(((x,w)for w in W.rows for x in L if dot(x,w)),None)
    z=bad()
    if z is not None:return Closed(None,z,rounds,total)
    while True:
        k0=W.rank;W0=Span(d,W.rows,work);rounds+=1
        for k,A in rows.items():
            for rev in ((False,True)if reversible else(False,)):
                for w in _kernel_images(W0,A,rev,work):W.add(w)
        z=bad()
        if z is not None:return Closed(None,z,rounds,total)
        if W.rank==k0:break
    P=tuple((k,Partial.build(d-W.rank,((W.quotient(x),W.quotient(y))for x,y in A),work))for k,A in rows.items())
    return Closed(Bank(d,W.rows,P,bool(reversible)),None,rounds,total)

def fw(x):
    return u(2*x.numerator if x>=0 else -2*x.numerator-1)+u(x.denominator)
def fr(R):
    z=R.uint();p=z//2 if z%2==0 else -(z//2)-1;return F(p,R.uint())
def vw(v):
    a=b'\0'+b''.join(map(fw,v));q=tuple((j,x)for j,x in enumerate(v)if x)
    b=b'\1'+u(len(q))+b''.join(u(j)+fw(x)for j,x in q);return min((a,b),key=lambda w:(len(w),w))
def vr(R,d):
    k=R.raw(1)[0]
    if k==0:return tuple(fr(R)for _ in range(d))
    if k!=1:raise ValueError('actual vector storage')
    v=[F(0)]*d;old=-1
    for _ in range(R.uint()):
        j=R.uint()
        if not old<j<d:raise ValueError('actual sparse coordinate')
        x=fr(R)
        if not x:raise ValueError('canonical sparse coefficient')
        v[j]=x;old=j
    return tuple(v)

class Bank:
    """Actual portable partial action payload. Feature codec, event
    recognizer, renderer and raw gate are separate paid definitions.
    """
    def __init__(self,d,ker,actions,reversible=False):
        self.d=d;self.ker=tuple(ker);self.W=Span(d,self.ker)
        if self.W.rows!=self.ker:raise ValueError('canonical quotient kernel')
        self.n=d-self.W.rank;self.actions=tuple(actions);self.D=dict(self.actions);self.reversible=bool(reversible)
        if tuple(self.D)!=tuple(sorted(set(self.D)))or len(self.D)!=len(self.actions)or any(type(k)is not bytes or not isinstance(A,Partial)or A.n!=self.n for k,A in self.actions):raise ValueError('canonical actual action bank')
        if self.reversible and any(A.image().rank!=A.rank for k,A in self.actions):raise ValueError('actual reversible action support')
    def encode(self,x,work=None):
        if work is None:return self.W.quotient(x)
        a=vec(x,self.d)
        for j,u0 in zip(self.W.pivots,self.W.rows):
            if a[j]:charge(work,self.d,(self.W.rank+1)*self.d,'partial_encode');a=axpy(a,u0,-a[j])
        return tuple(a[j]for j in self.W.free)
    def readout(self,l):
        l=vec(l,self.d)
        if any(dot(l,w)for w in self.ker):raise ValueError('readout not preserved by learned quotient')
        return tuple(l[j]for j in self.W.free)
    def wire(self):
        z=b'PLA1'+u(self.d)+bytes((self.reversible,))+u(len(self.ker))+b''.join(vw(x)for x in self.ker)+u(len(self.actions))
        for k,A in self.actions:z+=blob(k)+u(A.rank)+b''.join(vw(x)+vw(y)for x,y in A.pairs)
        return z
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'PLA1':raise ValueError('actual partial action payload')
        d=R.uint();r=R.raw(1)[0]
        if r not in(0,1):raise ValueError('actual reversible flag')
        K=tuple(vr(R,d)for _ in range(R.uint()));n=d-len(K)
        if n<0:raise ValueError('actual quotient width')
        A=[]
        for _ in range(R.uint()):
            k=R.blob();P=tuple((vr(R,n),vr(R,n))for _ in range(R.uint()));A.append((k,Partial(n,P)))
        X=cls(d,K,tuple(A),bool(r));finish(R,X.wire());return X
    def step(self,k,x,work=None,inverse=False):
        A=self.D.get(k)
        if A is None:return None
        if inverse:
            if not self.reversible:raise ValueError('actual inverse not declared')
            A=A.inverse(work)
        return A.apply(x,work)
    def run(self,word,x,work=None):
        x=vec(x,self.n)
        for k in word:
            x=self.step(k,x,work)
            if x is None:return None
        return x

def max_forced(bank,work=None,include_inverses=False):
    """Largest subspace whose complete state after EVERY word over
    declared actions is the same in every tied completion. On it
    native known-domain action is closed. Readout-only invariance
    can be larger; use symbolic observer for that distinction.
    """
    A=tuple(v for k,v in bank.actions)
    if include_inverses:
        if not bank.reversible:raise ValueError('actual inverse action contract')
        A+=tuple(v.inverse(work)for v in A)
    R=Span(bank.n,work=work)
    for P in A:
        for l in P.domain(work).kernel():R.add(l)
    C=tuple(P.canonical_extension(work,bank.reversible)for P in A)
    columns=tuple(tuple(P.apply(unit(bank.n,j),work)for j in range(bank.n))for P in C)
    while True:
        n=R.rank
        for l in R.rows:
            for M in columns:R.add(tuple(dot(l,v)for v in M))
        if R.rank==n:return R.kernel()

def _addpoly(D,S,c,var,work,records):
    if not c:return
    for k,v in S.items():
        charge(work,1,records+len(D),'partial_symbolic_term')
        p=k if var is None else tuple(sorted(k+(var,)));a=D.get(p,F(0))+c*v
        if a:D[p]=a
        elif p in D:del D[p]

def symbolic(bank,word,x,work=None):
    """Exact tied affine-completion polynomial over Q for one forward
    action word. Variables are shared across ALL occurrences of an
    actual label. No finite-field/PIT claim. Refusal unresolved."""
    n=bank.n;V=tuple({():z}if z else{}for z in vec(x,n));ids={k:j for j,(k,A)in enumerate(bank.actions)}
    for k in word:
        A=bank.D.get(k)
        if A is None:raise Refused('unoffered actual action label')
        R=[{}for _ in range(n)];piv=A.pivots;fixed=sum(map(len,V))
        for p,(a,b)in zip(piv,A.pairs):
            for i,y in enumerate(b):_addpoly(R[i],V[p],y,None,work,fixed+sum(map(len,R)))
        for j in A.free:
            Q=dict(V[j])
            for p,(a,b)in zip(piv,A.pairs):_addpoly(Q,V[p],-a[j],None,work,fixed+sum(map(len,R)))
            for i in range(n):
                v=(ids[k]*n+j)*n+i
                _addpoly(R[i],Q,F(1),v,work,fixed+len(Q)+sum(map(len,R)))
        V=tuple(R)
    return V

def observe_poly(V,L,work=None):
    if L is None:return V
    n=len(V);A=[]
    for l in L:
        l=vec(l,n);D={}
        for c,x in zip(l,V):_addpoly(D,x,c,None,work,sum(map(len,V))+sum(map(len,A)))
        A.append(D)
    return tuple(A)

@dataclass(frozen=True)
class Forced:
    value:object
    status:str

def forced(bank,word,x,L=None,work=None):
    """Return exact endpoint across ALL completions, or unresolved.
    Direct domain path first; symbolic repair may recover outputs
    even where a missing intermediate column is later annihilated.
    """
    word=tuple(word);x=vec(x,bank.n);L=None if L is None else tuple(L)
    try:
        y=bank.run(word,x,work)
        if y is not None:return Forced(y if L is None else tuple(dot(vec(l,bank.n),y)for l in L),'forced native partial path')
        V=observe_poly(symbolic(bank,word,x,work),L,work)
        if any(any(k for k in p)for p in V):return Forced(None,'not determined over rational completions')
        return Forced(tuple(p.get((),F(0))for p in V),'forced tied symbolic endpoint')
    except (Refused,MemoryError,RecursionError)as e:return Forced(None,'resource/unoffered unresolved: '+(str(e)or type(e).__name__))

def equivalent(bank,u0,v0,anchors,L=None,work=None):
    """Exact relative path equality on the supplied anchor span,
    uniformly over all rational completions. Forward words only.
    Nonidentity is not an exclusion for a smaller finite ticket menu."""
    u0=tuple(u0);v0=tuple(v0);L=None if L is None else tuple(L)
    if any(k not in bank.D for k in u0+v0):return None
    try:
        A=Span(bank.n,anchors,work)
        for x in A.rows:
            a=observe_poly(symbolic(bank,u0,x,work),L,work);b=observe_poly(symbolic(bank,v0,x,work),L,work)
            if a!=b:return False
        return True
    except (Refused,MemoryError,RecursionError):return None

def onehot(sizes,indices):
    A=tuple(sizes);I=tuple(indices)
    if len(A)!=len(I)or any(type(n)is not int or n<1 or type(j)is not int or not 0<=j<n for n,j in zip(A,I)):raise ValueError('actual product values')
    return tuple(F(i==j)for n,j in zip(A,I)for i in range(n))

def _decode(sizes,v):
    z=[];p=0
    for n in sizes:
        w=v[p:p+n];p+=n
        if len(w)!=n or any(x not in(0,1)for x in w)or sum(w)!=1:return None
        z.append(w.index(F(1)))
    return tuple(z)if p==len(v)else None

@dataclass(frozen=True)
class ProductAction:
    inputs:tuple
    outputs:tuple
    rows:tuple # (input factor index or -1, actual output atom table)
    def __post_init__(self):
        A=tuple(self.inputs);B=tuple(self.outputs);R=tuple((j,tuple(v))for j,v in self.rows)
        if any(type(n)is not int or n<1 for n in A+B)or len(R)!=len(B):raise ValueError('actual factor sizes')
        for m,(j,v)in zip(B,R):
            if type(j)is not int or not -1<=j<len(A)or len(v)!=(1 if j<0 else A[j])or any(type(x)is not int or not 0<=x<m for x in v):raise ValueError('actual product action')
            if j>=0 and len(set(v))==1:raise ValueError('canonical constant output factor')
        object.__setattr__(self,'inputs',A);object.__setattr__(self,'outputs',B);object.__setattr__(self,'rows',R)
    def apply(self,x):
        I=tuple(x)
        if len(I)!=len(self.inputs)or any(type(j)is not int or not 0<=j<n for n,j in zip(self.inputs,I)):raise ValueError('actual product argument')
        return tuple(v[0 if j<0 else I[j]]for j,v in self.rows)
    def wire(self):
        return b'PFA1'+u(len(self.inputs))+b''.join(map(u,self.inputs))+u(len(self.outputs))+b''.join(map(u,self.outputs))+b''.join(u(j+1)+b''.join(map(u,v))for j,v in self.rows)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'PFA1':raise ValueError('actual product action payload')
        A=tuple(R.uint()for _ in range(R.uint()));B=tuple(R.uint()for _ in range(R.uint()));Z=[]
        for _ in B:
            j=R.uint()-1
            if not -1<=j<len(A):raise ValueError('actual input factor')
            Z.append((j,tuple(R.uint()for _ in range(1 if j<0 else A[j]))))
        X=cls(A,B,tuple(Z));finish(R,X.wire());return X

def compile_product(inputs,outputs,apply,work=None):
    """Compile ANY linear action on the span of a full one-hot
    product into its native factor maps iff it maps every valid
    tuple to a valid one-hot product. Only reference + single
    factor variations needed. apply must be known linear on that
    span, None if insufficiently identified.
    """
    A=tuple(inputs);B=tuple(outputs)
    if any(type(n)is not int or n<1 for n in A+B):raise ValueError('actual factor sizes')
    z=(0,)*len(A);r=apply(onehot(A,z))
    if r is None:return None,'unresolved reference action'
    r=_decode(B,tuple(r))
    if r is None:return None,'invalid reference output'
    D=[[None,None]for _ in B]
    for j,n in enumerate(A):
        V=[list(r) for _ in range(n)]
        for i in range(1,n):
            x=list(z);x[j]=i;charge(work,sum(A)+sum(B),sum(A)+sum(B),'product_single_factor_witness')
            y=apply(onehot(A,x))
            if y is None:return None,'unresolved single-factor action'
            y=_decode(B,tuple(y))
            if y is None:return None,'invalid single-factor output'
            V[i]=list(y)
        for k in range(len(B)):
            v=tuple(y[k]for y in V)
            if any(x!=r[k]for x in v):
                if D[k][0]is not None:return None,'two independent changes violate categorical linearity'
                D[k]=[j,v]
    R=tuple((-1,(r[i],))if j is None else(j,v)for i,(j,v)in enumerate(D))
    return ProductAction(A,B,R),'exact native factor action on every product tuple'
