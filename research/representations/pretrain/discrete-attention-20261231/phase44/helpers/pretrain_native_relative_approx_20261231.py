"""Certified approximate normalized relative memory, positive rational realization.
Actual state bytearrays, no exact shadow. Fixed value classes and positive priors.
All resource ledger measures explicit payload/arithmetic, not Python RSS or GPU.
"""
from fractions import Fraction as F
from math import lcm
from time import perf_counter
from collections import defaultdict
from functools import cmp_to_key
import hashlib
import pretrain_native_record_key_exact_20261231 as D
import pretrain_native_rational_relative_20261231 as C
import pretrain_native_rational_relative_deploy_20261231 as R
import pretrain_native_relative_kernel_20261231 as W

class Limit(RuntimeError):pass
def positive(M):
    if not M.positive_by_representation:raise ValueError('nonnegative realization required')
def event(M,k,y):
    if k is None:
        if y is not None:raise ValueError('empty tick')
    elif type(k) is not int or type(y) is not int or not(0<=k<M.K and 0<=y<M.A):raise ValueError('event')
def query(M,q):
    if type(q) is not int or not 0<=q<M.Q:raise ValueError('query')
def ceil_log2(x):
    x=F(x)
    if x<=0:raise ValueError('positive logarithm input')
    n,d=x.numerator,x.denominator;b=n.bit_length()-d.bit_length()
    if (n>d<<b if b>=0 else n<<(-b)>d):b+=1
    return b
def two(e):return F(1<<e) if e>=0 else F(1,1<<(-e))
def bound_eta(tv=None,logloss=None):
    a=[]
    if tv is not None:
        tv=C.frac(tv)
        if not 0<=tv<1:raise ValueError('TV tolerance in [0,1)')
        a.append(tv)
    if logloss is not None:
        logloss=C.frac(logloss)
        if logloss<0:raise ValueError('logloss tolerance')
        a.append(logloss/(1+logloss))
    if not a:raise ValueError('declared error contract required')
    return min(a)
def trim(M):
    positive(M);X=W.reachable(M.P,{i for u in M.U for i,x in u})
    r=[[] for i in M.P]
    for i,v in enumerate(M.P):
        for j,x in v:r[j].append((i,x))
    Y=W.reachable(r,{i for u in M.R for i,x in u});S=tuple(sorted(X&Y));ix={i:j for j,i in enumerate(S)}
    v=lambda a:tuple((ix[i],x) for i,x in a if i in ix)
    return C.Realization(tuple(v(M.P[i]) for i in S),tuple(v(a) for a in M.U),tuple(v(a) for a in M.R),M.prior),S
def pack(M):
    positive(M)
    def rows(V):return b''.join(W.uint(len(a))+b''.join(W.uint(i)+W.uint(x.numerator)+W.uint(x.denominator) for i,x in a) for a in V)
    return b'RPR1'+b''.join(W.uint(x) for x in (M.n,M.K,M.Q,M.A))+rows(M.P)+rows(M.U)+rows(M.R)+b''.join(W.uint(x.numerator)+W.uint(x.denominator) for a in M.prior for x in a)
def unpack(w):
    r=W.Reader(w)
    if r.get(4)!=b'RPR1':raise ValueError('wire')
    n,K,Q,A=(r.u() for _ in range(4))
    def rows(N):return tuple(tuple((r.u(),F(r.u(),r.u())) for _ in range(r.u())) for _ in range(N))
    M=C.Realization(rows(n),rows(K),rows(Q),tuple(tuple(F(r.u(),r.u()) for _ in range(A)) for _ in range(Q)))
    if r.i!=len(w) or pack(M)!=w:raise ValueError('noncanonical wire')
    return M
def incoming(M):
    I=[[] for _ in M.P]
    for i,v in enumerate(M.P):
        for j,x in v:I[j].append((i,x))
    return tuple(map(tuple,I))
def depth(n):return (max(1,n)-1).bit_length()
def ceil_int(x):return -((-x.numerator)//x.denominator)

class Fields:
    def __init__(self,widths):
        self.widths=tuple(widths);s=0;self.offset=[]
        for w in self.widths:
            if w<1:raise ValueError('field width')
            self.offset.append(s);s+=w
        self.bits=s;self.buf=bytearray((s+7)//8)
    def get(self,i):
        w=self.widths[i];j,k=divmod(self.offset[i],8);n=(k+w+7)//8
        return (int.from_bytes(self.buf[j:j+n],'little')>>k)&((1<<w)-1)
    def put(self,i,x):
        w=self.widths[i]
        if type(x) is not int or x<0 or x.bit_length()>w:raise ArithmeticError('proved field overflow')
        j,k=divmod(self.offset[i],8);n=(k+w+7)//8;u=int.from_bytes(self.buf[j:j+n],'little')
        u=(u&~(((1<<w)-1)<<k))|(x<<k);self.buf[j:j+n]=u.to_bytes(n,'little')
    def restore(self,b):
        if len(b)!=len(self.buf) or b and self.bits%8 and b[-1]>>(self.bits%8):raise ValueError('payload')
        self.buf[:]=b

class UniformFields(Fields):
    """Fixed-width bit tape; O(1) metadata, no per-position index."""
    def __init__(self,n,w):
        if type(n) is not int or n<0 or type(w) is not int or w<1:raise ValueError('field shape')
        self.n=n;self.w=w;self.bits=n*w;self.buf=bytearray((self.bits+7)//8)
    def get(self,i):
        if not 0<=i<self.n:raise IndexError(i)
        w=self.w;j,k=divmod(i*w,8);n=(k+w+7)//8
        return (int.from_bytes(self.buf[j:j+n],'little')>>k)&((1<<w)-1)
    def put(self,i,x):
        if not 0<=i<self.n:raise IndexError(i)
        w=self.w
        if type(x) is not int or x<0 or x.bit_length()>w:raise ArithmeticError('proved field overflow')
        j,k=divmod(i*w,8);n=(k+w+7)//8;u=int.from_bytes(self.buf[j:j+n],'little')
        u=(u&~(((1<<w)-1)<<k))|(x<<k);self.buf[j:j+n]=u.to_bytes(n,'little')

class Ledger:
    def __init__(self):self.add=self.mul=self.div=self.read=self.write=self.bit_cost_proxy=0;self.max_operand_bits=0;self.max_scratch_records=0
    def ar(self,op,*x):
        b=max((abs(i).bit_length() for i in x),default=0);self.max_operand_bits=max(self.max_operand_bits,b)
        setattr(self,op,getattr(self,op)+1)
        # Transparent arithmetic operand-width proxy, not an implementation wall-time bound.
        self.bit_cost_proxy+=b if op=='add' else b*b
    def scratch(self,n):self.max_scratch_records=max(self.max_scratch_records,n)
    def report(self):return dict(vars(self))

def sumdy(a,p,up=False,L=None):
    a=[x for x in a if x[0]]
    if L:L.scratch(len(a))
    while len(a)>1:
        z=[]
        for i in range(0,len(a)-1,2):
            if L:L.ar('add',*a[i],*a[i+1])
            z.append(D.m_add(a[i],a[i+1],p,up))
        if len(a)&1:z.append(a[-1])
        a=z
    return a[0] if a else (0,0)

def randbelow(n,rng):
    if n<=0:raise ValueError('positive sample range')
    if n==1:return 0
    b=(n-1).bit_length()
    while True:
        v=rng.getrandbits(b)
        if v<n:return v
def bernoulli_dyadic(a,b,rng):
    """a,b normalized same-p positive dyadics, a<=b. Early fail many
    exponent zeros, no huge power materialized and bounded expected bits."""
    m,e=a;n,f=b
    if not m:return False
    if D.cmp(a,b)>0:raise ValueError('probability >1')
    z=f-e
    if m>n:
        if z<1:raise ArithmeticError('normalization')
        z-=1;n*=2
    for _ in range(z):
        if rng.getrandbits(1):return False
    return randbelow(n,rng)<m

class Law:
    """Implicit exact normalized law of approximating weights. The
    separate eta is a true-law relative envelope, not uncertainty
    in our own weights. No huge shift in ordinary dyadic consumer.
    """
    def __init__(self,weights,eta,p=None):
        self.weights=tuple(map(F,weights)) if p is None else tuple(weights);self.eta=F(eta);self.p=p
        if not 0<=self.eta<1 or not self.weights:raise ValueError('law envelope')
        if p is None:
            if any(x<=0 for x in self.weights):raise ValueError('positive prior')
        elif any(m<=0 or m.bit_length()!=p for m,e in self.weights):raise ValueError('normalized positive dyadic weights')
    def mode(self):
        if self.p is None:return max(range(len(self.weights)),key=lambda i:(self.weights[i],-i))
        return min(range(len(self.weights)),key=cmp_to_key(lambda i,j:-D.cmp(self.weights[i],self.weights[j]) or (i>j)-(i<j)))
    def true_mode(self):
        y=self.mode();a=1-self.eta;w=self.weights[y]
        for j,v in enumerate(self.weights):
            if j==y:continue
            if self.p is None:c=(a*w>v)-(a*w<v)
            else:c=D.cmp((w[0]*a.numerator,w[1]),(v[0]*a.denominator,v[1]))
            if c<0 or c==0 and j<y:return None
        return y
    def sample(self,rng):
        y=self.mode();w=self.weights[y];n=len(self.weights)
        while True:
            i=randbelow(n,rng);a=self.weights[i]
            if self.p is None:
                r=a/w
                if randbelow(r.denominator,rng)<r.numerator:return i
            elif bernoulli_dyadic(a,w,rng):return i
    def log_error_upper(self):return self.eta/(1-self.eta)
    def prob_interval(self,y,p):
        """True normalized mass interval with coupled numerator and
        complement. All ordinary operations outward, no giant exponents."""
        if type(y) is not int or not 0<=y<len(self.weights):raise ValueError('label')
        A=D.Arithmetic(p)
        if self.p is None:V=tuple(A.point(x) for x in self.weights)
        else:V=tuple((D.norm(m,e,p,False),D.norm(m,e,p,True)) for m,e in self.weights)
        w=V[y];z=(sumdy((a[0] for j,a in enumerate(V) if j!=y),p),sumdy((a[1] for j,a in enumerate(V) if j!=y),p,True));a=A.point(1-self.eta)
        # w/(w+others/a), w/(w+a*others).
        lo=A.div(w,A.add(w,A.div(z,a)))[0];hi=A.div(w,A.add(w,A.mul(z,a)))[1]
        return lo,min(hi,A.one[1],key=cmp_to_key(D.cmp))
    def exact_diagnostic(self):
        """Explicit large exact weights are intentionally opt-in, charged
        by caller: may need O(T) bit integers even for approximate law."""
        V=self.weights if self.p is None else tuple(m*two(e) for m,e in self.weights)
        z=sum(V);return tuple(x/z for x in V)

class Relative:
    def __init__(self,M,H,eta,p=None,allocate=True):
        positive(M)
        if type(H) is not int or H<0 or not 0<eta<1:raise ValueError('finite horizon/positive tolerance')
        eta=F(eta);self.M=M;self.H=H;self.t=0;self.L=Ledger();I=incoming(M)
        self.d=2+depth(max((len(v)+1 for v in I),default=1));self.read_depth=tuple(2+depth(len(v)+1) for v in M.R)
        self.Lmax=H*self.d+max(self.read_depth);need=max(3,1+ceil_log2(F(self.Lmax)/eta))
        self.p=need if p is None else p
        if type(self.p) is not int or self.p<need:raise ValueError('precision below accuracy proof')
        self.delta=two(1-self.p);self.eta_max=self.Lmax*self.delta
        C0=[x for r in (M.P,M.U,M.R) for v in r for i,x in v]+[x for v in M.prior for x in v]
        b=max(max(ceil_log2(x),ceil_log2(1/x)) for x in C0);z=max(depth(max((len(v)+1 for v in I),default=1)),max(depth(len(v)+1) for v in M.R))
        a=ceil_log2(1/(1-self.eta_max))
        # Includes all positive rounded coefficients, term products,
        # partial sums, and read masses. Lower state/read product uses
        # at most H+1 coefficients. Outward consumer interval separately.
        self.emin=-(H+1)*b-a-self.p;self.emax=(H+1)*(b+z)+1
        self.eb=max(1,(self.emax-self.emin).bit_length());self.w=self.p+self.eb
        self.payload_bits=M.n*M.A*self.w;self.payload_bytes=(self.payload_bits+7)//8;self.fields=None
        if allocate:self.allocate()
        cv=lambda V:tuple(tuple((i,D.ratio(x.numerator,x.denominator,self.p,False)) for i,x in v) for v in V)
        self.I=cv(I);self.U=cv(M.U);self.R=cv(M.R);self.prior=tuple(tuple(D.ratio(x.numerator,x.denominator,self.p,False) for x in v) for v in M.prior)
        self.prepared=b''.join(W.uint(len(v))+b''.join(W.uint(i)+W.uint(m)+R.sint(e) for i,(m,e) in v) for T in (self.I,self.U,self.R) for v in T)+b''.join(W.uint(m)+R.sint(e) for v in self.prior for m,e in v)
    def allocate(self):
        if self.fields is None:self.fields=UniformFields(self.M.n*self.M.A,self.w)
        return self
    def snapshot_upper(self):return 36+2*len(W.uint(self.H))+len(W.uint(self.p))+self.payload_bytes
    def get(self,i,c):
        self.L.read+=1;x=self.fields.get(i*self.M.A+c);m=x&((1<<self.p)-1)
        return (m,(x>>self.p)+self.emin) if m else (0,0)
    def put(self,F0,i,c,v):
        m,e=v
        if m and not (self.emin<=e<=self.emax and m.bit_length()==self.p):raise ArithmeticError('exponent proof overflow')
        F0.put(i*self.M.A+c,m|((e-self.emin)<<self.p) if m else 0);self.L.write+=1
    def mul(self,a,b):
        self.L.ar('mul',*a,*b);return D.m_mul(a,b,self.p,False)
    def step(self,k,y):
        if self.t>=self.H:raise Limit('declared live horizon')
        event(self.M,k,y);U={} if k is None else dict(self.U[k]);B=UniformFields(self.M.n*self.M.A,self.w)
        for i,v in enumerate(self.I):
            for a in range(self.M.A):
                z=[self.mul(c,self.get(j,a)) for j,c in v]
                if a==y and i in U:z.append(U[i])
                self.put(B,i,a,sumdy(z,self.p,L=self.L))
        self.fields=B;self.t+=1
    def law(self,q):
        query(self.M,q)
        z=tuple(sumdy([self.prior[q][a]]+[self.mul(c,self.get(i,a)) for i,c in self.R[q]],self.p,L=self.L) for a in range(self.M.A))
        return Law(z,(self.t*self.d+self.read_depth[q])*self.delta,self.p)
    def snapshot(self):
        return b'RPF2'+hashlib.sha256(pack(self.M)).digest()+W.uint(self.H)+W.uint(self.t)+W.uint(self.p)+bytes(self.fields.buf)
    def reset(self):self.fields.buf[:]=b'\0'*len(self.fields.buf);self.t=0
    def report(self):
        return dict(backend='relative',n=self.M.n,horizon=self.H,t=self.t,p=self.p,delta=str(self.delta),eta_max=str(self.eta_max),exponent_range=(self.emin,self.emax),exponent_bits=self.eb,packed_payload_bits=self.fields.bits,state_payload_bytes=len(self.fields.buf),snapshot_bytes=len(self.snapshot()),compiled_table_bytes=len(self.prepared),model_bytes=len(pack(self.M)),scratch_payload_bytes=len(self.fields.buf),ledger=self.L.report())
