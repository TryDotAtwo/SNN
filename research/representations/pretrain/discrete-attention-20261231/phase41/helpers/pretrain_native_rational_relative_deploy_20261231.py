"""Portable rational recurrence kernel and actual finite-width integer
companion deployment for the good cyclotomic/nilpotent class. All K
assumed nonnegative, not decided for signed source by finite samples.
Exact history fallback remains for bad/uncertified recurrence.
"""
from fractions import Fraction as F
from math import lcm,comb
from time import perf_counter
import hashlib
import pretrain_native_rational_relative_20261231 as C
import pretrain_native_relative_kernel_20261231 as W
from pretrain_native_relative_packed_20261231 import get,put
import pretrain_native_fresh_lexical_20261231 as L

class Kernel:
    """Common monic recurrence and first r exact values for every q,k.
    Defines all future kernels; positivity is a declared contract.
    Classification requires minimality; from_analysis guarantees it.
    """
    def __init__(self,p,initial,prior):
        self.p=tuple(C.frac(x) for x in p);self.r=len(self.p)-1
        if self.r<0 or self.p[-1]!=1:raise ValueError('monic recurrence')
        self.initial=tuple(tuple(tuple(C.frac(x) for x in v) for v in a) for a in initial)
        self.prior=tuple(tuple(C.frac(x) for x in v) for v in prior);self.Q=len(self.initial)
        if not self.Q or not self.initial[0] or len(self.prior)!=self.Q or not self.prior[0]:raise ValueError('domains')
        self.K=len(self.initial[0]);self.A=len(self.prior[0])
        if any(len(a)!=self.K or any(len(v)!=self.r or any(x<0 for x in v) for v in a) for a in self.initial) or any(len(v)!=self.A or any(x<=0 for x in v) for v in self.prior):raise ValueError('initial/positive prior')
    @classmethod
    def from_analysis(cls,T):
        M=T.M;r=len(T.p)-1
        return cls(T.p,tuple(tuple(v[:r] for v in a) for a in T.S),M.prior)
    def check(self,k,y):
        if k is None:
            if y is not None:raise ValueError('empty tick')
        elif type(k) is not int or not 0<=k<self.K or type(y) is not int or not 0<=y<self.A:raise ValueError('event')
    def query(self,q):
        if type(q) is not int or not 0<=q<self.Q:raise ValueError('query')
    def advance(self,v):
        if not self.r:return ()
        x=-sum((a*b for a,b in zip(self.p[:-1],v)),F(0))
        return v[1:]+(x,)
    def values(self,q,k,T):
        self.query(q);self.check(k,0);v=self.initial[q][k];out=[]
        for _ in range(T):
            out.append(v[0] if v else F(0));v=self.advance(v)
        if any(x<0 for x in out):raise ValueError('kernel violates contract')
        return tuple(out)
    def minimal(self):
        n=self.r;S=tuple(self.values(q,k,2*n) for q in range(self.Q) for k in range(self.K))
        return C.min_poly(S,n)[0]

def sint(x):return W.uint(2*x if x>=0 else -2*x-1)
def unpack_s(r):
    x=r.u();return -(x+1)//2 if x&1 else x//2
def wire_rat(x):return sint(x.numerator)+W.uint(x.denominator)
def read_rat(r):
    a,b=unpack_s(r),r.u()
    if b<1:raise ValueError('rational denominator')
    x=F(a,b)
    if (x.numerator,x.denominator)!=(a,b):raise ValueError('noncanonical rational')
    return x
def pack(M):
    # Direct rational coefficients; actual common-scale dense integer
    # alternative below may be shorter. Compare literal bytes.
    head=b'RRC1'+b''.join(W.uint(x) for x in (M.K,M.Q,M.A,M.r));p=b''.join(wire_rat(x) for x in M.p[:-1])
    V=tuple(tuple(x for v in a for x in v) for a in M.initial);Z=tuple(x for a in V for x in a)+tuple(x for a in M.prior for x in a)
    direct=b'\x00'+b''.join(wire_rat(x) for x in Z)
    D=lcm(*(x.denominator for x in Z)) if Z else 1
    A=tuple(tuple((j,int(x*D)) for j,x in enumerate(v) if x) for v in V);B=tuple(tuple((j,int(x*D)) for j,x in enumerate(v)) for v in M.prior)
    scaled=b'\x01'+W.uint(D)+W.pack_table(A,M.K*M.r)+W.pack_table(B,M.A)
    return head+p+(scaled if len(scaled)<len(direct) else direct)
def unpack(w):
    R=W.Reader(w)
    if R.get(4)!=b'RRC1':raise ValueError('recurrence model wire')
    K,Q,A,n=(R.u() for _ in range(4));p=tuple(read_rat(R) for i in range(n))+(F(1),);mode=R.get(1)[0]
    if mode==0:
        V=tuple(tuple(tuple(read_rat(R) for j in range(n)) for k in range(K)) for q in range(Q));P=tuple(tuple(read_rat(R) for a in range(A)) for q in range(Q))
    elif mode==1:
        D=R.u()
        if D<1:raise ValueError('scale')
        X=W.read_table(R,Q,K*n);Y=W.read_table(R,Q,A)
        V=[]
        for a in X:
            d=dict(a);V.append(tuple(tuple(F(d.get(k*n+j,0),D) for j in range(n)) for k in range(K)))
        P=[]
        for a in Y:
            d=dict(a);P.append(tuple(F(d.get(j,0),D) for j in range(A)))
    else:raise ValueError('wire mode')
    M=Kernel(p,V,P)
    if R.i!=len(w) or pack(M)!=w:raise ValueError('noncanonical recurrence model')
    return M

def validate_good(p,g):
    """Check actual positive class certificate by exact factor product,
    not a caller's label. Factor order/degree bound from p, zero powers."""
    n=len(p)-1;e=g.get('zero_multiplicity')
    if type(e) is not int or not 0<=e<=n:return False
    if g.get('memory')=='constant':return e==n and p==(0,)*n+(1,)
    if g.get('memory')!='logarithmic' or not g.get('cyclotomic'):return False
    a=(1,)
    for m,k in g['cyclotomic']:
        if type(m) is not int or type(k) is not int or m<1 or k<1 or m>2*n*n:return False
        z=m;d=m;t=2
        while t*t<=z:
            if z%t==0:
                d-=d//t
                while z%t==0:z//=t
            t+=1
        if z>1:d-=d//z
        if len(a)-1+k*d+e>n:return False
        b,_=C.cyclotomic(m,d)
        for j in range(k):
            V=[0]*(len(a)+len(b)-1)
            for i,x in enumerate(a):
                for h,y in enumerate(b):V[i+h]+=x*y
            a=tuple(V)
    return (0,)*e+a==p

class Good:
    """Exact integer scale and width proof via reciprocal generating
    polynomial. Does not materialize lcm of huge cyclotomic periods.
    Caller supplies proven cyclotomic/nilpotent classification; validate
    independently from p when public construction asks."""
    def __init__(self,M,classification=None):
        self.M=M;g=C.classify(M.p) if classification is None else classification
        if g['memory'] not in ('constant','logarithmic'):raise L.Limit('not a certified good recurrence')
        if any(a.denominator!=1 for a in M.p):raise ArithmeticError('integral recurrence')
        self.g=g;self.p=tuple(map(int,M.p));self.r=M.r
        if not validate_good(self.p,g):raise ValueError('unverified good recurrence certificate')
        self.e=g['zero_multiplicity'];self.s=M.r-self.e
        self.D=lcm(*(x.denominator for a in M.initial for v in a for x in v),*(x.denominator for a in M.prior for x in a))
        self.B=tuple(tuple(tuple(int(self.D*x) for x in v) for v in a) for a in M.initial)
        self.prior=tuple(tuple(int(self.D*x) for x in v) for v in M.prior);Q=self.p[::-1]
        self.major=[];self.finite=[]
        for a in self.B:
            self.finite.append(sum(max(v[j] for v in a) for j in range(self.r)))
            const=0
            for v in a:
                # Generating numerator degree<r, exact signed integer.
                b=tuple(sum(Q[i]*v[j-i] for i in range(j+1)) for j in range(self.r))
                const=max(const,sum(map(abs,b)))
            self.major.append(const)
    def bounds(self,T):
        if type(T) is not int or T<0:raise ValueError('horizon')
        if not self.r:return (0,)*self.M.Q
        if not self.s:return tuple(self.finite)
        # Inverse reciprocal polynomial coefficient absolute bounded by
        # binom(d+s−1,s−1) since all complex roots modulus<=1.
        # Coordinate offset j<=r−1. Sum over all possible past writes.
        a=self.r-1+self.s-1
        N=comb(T+a,self.s)-comb(a,self.s)
        return tuple(b*N for b in self.major)
    def widths(self,T):return tuple(max(1,b.bit_length()) for b in self.bounds(T))
    def report(self,T):
        b=self.bounds(T);w=self.widths(T)
        return dict(common_scale_bits=self.D.bit_length(),degree=self.r,zero_multiplicity=self.e,nonzero_root_degree=self.s,
                    numerator_majorants=tuple(self.major),bounds=b,widths=w,payload_bits=self.r*self.M.A*sum(w),
                    signed_last_row_temp_bits=tuple(max(1,(z*sum(abs(x) for x in self.p[:-1])).bit_length()+1) for z in b))

def header(tag,M,t,H):return tag+hashlib.sha256(pack(M)).digest()+W.uint(t)+W.uint(H)
class Companion:
    """Per query/class scaled integer count recurrence. All future raw
    K values nonnegative by contract, so stored reachable states
    nonnegative although final signed recurrence row may subtract.
    Exact cyclic ring slots shift costs pointer only.
    """
    def __init__(self,M,H,max_state_bytes=None,classification=None,grow=False):
        self.M=M;self.G=Good(M,classification);self.H=H;self.t=0;self.grow=grow;self.cap=max_state_bytes
        self.w=self.G.widths(H);self.layout()
        if self.cap is not None and self.state_upper()>self.cap:raise L.Limit('integer companion state cap')
        self.buf=bytearray((self.bits+7)//8);self.ops=0;self.reads=0;self.writes=0;self.repacks=0;self.repack_records=0
    def layout(self):
        self.off=[];t=0
        for w in self.w:self.off.append(t);t+=self.M.r*self.M.A*w
        self.bits=t
    def state_upper(self):return len(header(b'RCS1',self.M,self.H,self.H))+(self.bits+7)//8
    def slot(self,q,j):
        r=self.M.r;return self.off[q]+((j+self.t)%r)*self.M.A*self.w[q]
    def get(self,q,j,c):
        self.reads+=1;w=self.w[q];return get(self.buf,self.slot(q,j)+c*w,w)
    def put(self,q,j,c,x):
        w=self.w[q];put(self.buf,self.slot(q,j)+c*w,w,x);self.writes+=1
    def grow_to(self,H):
        if H<self.H:raise ValueError('grow only')
        w=self.G.widths(H);bits=self.M.r*self.M.A*sum(w)
        if self.cap is not None and len(header(b'RCS1',self.M,H,H))+(bits+7)//8>self.cap:raise L.Limit('grown companion cap')
        if w!=self.w:
            M=self.M;v=tuple(tuple(tuple(self.get(q,j,c) for c in range(M.A)) for j in range(M.r)) for q in range(M.Q))
            self.w=w;self.layout();self.buf=bytearray((self.bits+7)//8)
            for q,a in enumerate(v):
                for j,b in enumerate(a):
                    for c,x in enumerate(b):self.put(q,j,c,x)
            self.repacks+=1;self.repack_records+=M.Q*M.r*M.A
        self.H=H
    def step(self,k,y):
        M=self.M;M.check(k,y)
        if self.t>=self.H:
            if not self.grow:raise L.Limit('fixed horizon')
            self.grow_to(self.t+1)
        r=M.r;V=[]
        if r:
            for q in range(M.Q):
                a=[0]*M.A
                for j,p in enumerate(self.G.p[:-1]):
                    if p:
                        for c in range(M.A):a[c]-=p*self.get(q,j,c);self.ops+=2
                if any(x<0 for x in a):raise ValueError('negative reachable count contradicts contract')
                V.append(tuple(a))
        self.t+=1
        if r:
            for q,v in enumerate(V):
                for c,x in enumerate(v):self.put(q,r-1,c,x)
                if k is not None:
                    for j,b in enumerate(self.G.B[q][k]):
                        if b:self.put(q,j,y,self.get(q,j,y)+b);self.ops+=1
    def counts(self,q):
        self.M.query(q);p=self.G.prior[q]
        if self.M.r:self.ops+=self.M.A;return tuple(x+self.get(q,0,c) for c,x in enumerate(p))
        return p
    def law(self,q):
        x=self.counts(q);z=sum(x);return tuple(F(a,z) for a in x)
    def snapshot(self):return header(b'RCS1',self.M,self.t,self.H)+bytes(self.buf)
    @classmethod
    def restore(cls,M,w,max_state_bytes=None,grow=False,classification=None):
        R=W.Reader(w)
        if R.get(4)!=b'RCS1' or R.get(32)!=hashlib.sha256(pack(M)).digest():raise ValueError('companion identity')
        t,H=R.u(),R.u();o=cls(M,H,max_state_bytes,classification,grow)
        if t>H:raise ValueError('time')
        x=R.get(len(o.buf))
        if R.i!=len(w) or x and o.bits%8 and x[-1]>>(o.bits%8):raise ValueError('payload')
        o.buf[:]=x;o.t=t;b=o.G.bounds(t)
        for q in range(M.Q):
            for j in range(M.r):
                if sum(o.get(q,j,c) for c in range(M.A))>b[q]:raise ValueError('state violates width proof')
        # A trusted checkpoint has reachable moments; this local bound
        # alone cannot authenticate arbitrary external state histories.
        return o
    def report(self):
        return dict(method='companion',horizon=self.H,t=self.t,payload_bytes=len(self.buf),state_wire_bytes=len(self.snapshot()),
                    state_wire_upper=self.state_upper(),integer_core_ops=self.ops,field_reads=self.reads,field_writes=self.writes,
                    repacks=self.repacks,repack_records=self.repack_records,width_proof=self.G.report(self.H))

class History:
    """Exact complete rational recurrence fallback, including bad
    p-adic/Arch place. Packed raw keys/values; O(T)-bit recurrence
    arithmetic for fixed rational coefficients and domains."""
    def __init__(self,M,H,max_state_bytes=None,grow=False):
        if type(H) is not int or H<0:raise ValueError('horizon')
        self.M=M;self.H=H;self.t=0;self.cap=max_state_bytes;self.grow=grow;self.w=(M.K*M.A).bit_length()
        if self.cap is not None and self.state_upper()>self.cap:raise L.Limit('history state cap')
        self.buf=bytearray((H*self.w+7)//8);self.ops=0;self.peak_arith_bits=0
    def state_upper(self):return len(header(b'RCH1',self.M,self.H,self.H))+(self.H*self.w+7)//8
    def step(self,k,y):
        self.M.check(k,y)
        if self.t>=self.H:
            if not self.grow:raise L.Limit('fixed horizon')
            H=self.t+1
            if self.cap is not None and len(header(b'RCH1',self.M,H,H))+(H*self.w+7)//8>self.cap:raise L.Limit('grown history cap')
            self.buf.extend(b'\0'*((H*self.w+7)//8-len(self.buf)));self.H=H
        put(self.buf,self.t*self.w,self.w,0 if k is None else 1+k*self.M.A+y);self.t+=1
    def counts(self,q):
        M=self.M;M.query(q);out=list(M.prior[q]);v=list(M.initial[q])
        for t in range(self.t-1,-1,-1):
            code=get(self.buf,t*self.w,self.w)
            if code and M.r:
                k,y=divmod(code-1,M.A);x=v[k][0]
                if x<0:raise ValueError('negative observed kernel')
                out[y]+=x;self.ops+=1
            if t and M.r:
                v=[M.advance(x) for x in v];self.ops+=2*M.K*M.r
            self.peak_arith_bits=max(self.peak_arith_bits,sum(abs(x.numerator).bit_length()+x.denominator.bit_length() for a in v for x in a)+sum(abs(x.numerator).bit_length()+x.denominator.bit_length() for x in out))
        return tuple(out)
    def law(self,q):
        a=self.counts(q);z=sum(a,F(0));return tuple(x/z for x in a)
    def snapshot(self):return header(b'RCH1',self.M,self.t,self.H)+bytes(self.buf)
    @classmethod
    def restore(cls,M,w,max_state_bytes=None,grow=False):
        R=W.Reader(w)
        if R.get(4)!=b'RCH1' or R.get(32)!=hashlib.sha256(pack(M)).digest():raise ValueError('history identity')
        t,H=R.u(),R.u();o=cls(M,H,max_state_bytes,grow)
        if t>H:raise ValueError('time')
        x=R.get(len(o.buf))
        if R.i!=len(w) or x and H*o.w%8 and x[-1]>>(H*o.w%8):raise ValueError('payload')
        o.buf[:]=x;o.t=t
        if any(get(o.buf,j*o.w,o.w)>M.K*M.A for j in range(t)):raise ValueError('event code')
        return o
    def report(self):return dict(method='history',horizon=self.H,t=self.t,payload_bytes=len(self.buf),state_wire_bytes=len(self.snapshot()),
                                 state_wire_upper=self.state_upper(),rational_core_ops=self.ops,peak_integer_payload_bits=self.peak_arith_bits)

def plan(T,H,queries=None,max_state_bytes=None,max_core_ops=None,grow=False,prefer='core'):
    """Certified class + actual physical state/code choices. Integer vs
    rational operation units exposed. Declared lexicographic proxy
    core count then bytes, or memory first; not physical equal cost."""
    t=perf_counter();M=Kernel.from_analysis(T);g=T.g
    if queries is None:queries=H
    if type(H) is not int or H<0 or type(queries) is not int or queries<0:raise ValueError('consumer')
    hb=len(header(b'RCH1',M,H,H))+(H*(M.K*M.A).bit_length()+7)//8;hc=queries*H*(1+2*M.K*M.r)
    V=[dict(method='history',bytes=hb,core_upper=hc,unit='rational')]
    G=None
    if g['memory'] in ('constant','logarithmic'):
        G=Good(M,g);pb=len(header(b'RCS1',M,H,H))+(G.report(H)['payload_bits']+7)//8
        pc=H*M.Q*(2*M.A*sum(bool(x) for x in G.p[:-1])+M.r)+queries*M.A
        V.append(dict(method='companion',bytes=pb,core_upper=pc,unit='integer'))
    A=[z for z in V if (max_state_bytes is None or z['bytes']<=max_state_bytes) and (max_core_ops is None or z['core_upper']<=max_core_ops)]
    if not A:raise L.Limit('no admitted exact recurrence backend')
    # Avoid inventing scalar relative rational/integer hardware price:
    # if companion fits and query work proxy no worse choose it; else
    # both remain viable and expose costs. History exact fallback.
    if prefer=='core':key=lambda z:(z['core_upper'],z['bytes'],z['method'])
    elif prefer=='memory':key=lambda z:(z['bytes'],z['core_upper'],z['method'])
    else:raise ValueError('declared preference')
    z=min(A,key=key)
    o=Companion(M,H,max_state_bytes,g,grow) if z['method']=='companion' else History(M,H,max_state_bytes,grow)
    return o,dict(chosen=z['method'],plans=V,selected_core_upper=z['core_upper'],model_bytes=len(pack(M)),classification=g,
                  analysis=T.report(),seconds=perf_counter()-t)
