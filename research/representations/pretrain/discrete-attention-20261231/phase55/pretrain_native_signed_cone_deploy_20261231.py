"""Primitive integer homogeneous signed predictor and portable SCN1.
Probability scale is kept separately per symbol; state gcd gauge is
exact and never modifies the normalized law."""
from fractions import Fraction as F
from math import gcd,lcm
from time import perf_counter
import pretrain_native_signed_cone_20261231 as C
import pretrain_native_relative_kernel_20261231 as W

def signed(n):return W.uint(2*n if n>=0 else -2*n-1)
def read_signed(r):
    x=r.u();return x//2 if x%2==0 else -(x//2)-1
def rat(x):return signed(x.numerator)+W.uint(x.denominator-1)
def read_rat(r):
    a=read_signed(r);b=r.u()+1;x=F(a,b)
    if x.numerator!=a or x.denominator!=b:raise ValueError('canonical rational')
    return x
def vwire(v):return b''.join(rat(x) for x in v)
def vmatrix(r,n):return tuple(tuple(read_rat(r) for j in range(n)) for i in range(n))

def integer_operator(T):
    n=len(T);a,c=C.primitive(tuple(x for r in T for x in r))
    return tuple(tuple(a[i*n+j] for j in range(n)) for i in range(n)),c
def mul(x,T):
    return tuple(sum(a*b for a,b in zip(x,v)) for v in zip(*T))
def normalize(x):
    g=gcd(*x)
    return tuple(v//g for v in x) if g else tuple(x)

class Native:
    """Certified signed state, no hidden cone ray mixture. State is a
    primitive integer homogeneous vector with positive mass coordinate.
    Readout does only signed dot products of first-column weights."""
    def __init__(self,M,certificate):
        if certificate.M is not M or not certificate.ok:raise ValueError('verified model required')
        self.M=M;self.C=certificate;self.T=tuple(integer_operator(T) for T in M.T)
        self.readout=tuple(tuple(r[0] for r in A) for A,c in self.T);self.scales=tuple(c for A,c in self.T)
        self.zero=C.primitive(M.alpha)[0];self.x=self.zero;self.t=0
        self.multiplies=0;self.adds=0;self.gcd_calls=0;self.peak_bits=0;self.read_multiplies=0;self.read_adds=0
        self.see()
    def reset(self):self.x=self.zero;self.t=0;self.see()
    def see(self):
        self.peak_bits=max(self.peak_bits,sum(abs(v).bit_length()+int(v<0) for v in self.x))
    def probability(self,a):
        i=self.M.at[a];x=self.x;v=sum(k*b for k,b in zip(x,self.readout[i]))
        self.read_multiplies+=len(x);self.read_adds+=len(x)
        return self.scales[i]*F(v,x[0])
    def law(self):
        p=tuple(self.probability(a) for a in self.M.A);q=p+(1-sum(p,F(0)),)
        if any(v<0 for v in q):raise ArithmeticError('cone certificate broken')
        return q
    def step(self,a):
        i=self.M.at[a];A,c=self.T[i];x=self.x;v=mul(x,A)
        self.multiplies+=len(x)*len(x);self.adds+=len(x)*len(x)
        p=c*F(v[0],x[0])
        if p<=0:raise ValueError('zero-probability actual symbol')
        self.x=normalize(v);self.gcd_calls+=1;self.see();self.t+=1
        if self.x[0]<=0:raise ArithmeticError('positive homogeneous gauge')
        return p
    def score(self,w,complete=True):
        self.reset();z=F(1)
        for a in w:z*=self.step(a)
        return z*self.law()[-1] if complete else z
    def state_wire(self):
        return b'SCS1'+W.uint(len(self.x))+b''.join(signed(v) for v in self.x)
    def restore(self,w):
        r=W.Reader(w)
        if r.get(4)!=b'SCS1' or r.u()!=len(self.x):raise ValueError('state wire')
        x=tuple(read_signed(r) for _ in self.x)
        if r.i!=len(w) or x[0]<=0 or normalize(x)!=x or not self.M.C.contains(x):raise ValueError('state outside certified cone')
        self.x=x;self.see()
    def report(self):
        return dict(ticks_since_reset=self.t,integer_multiply=self.multiplies,integer_add=self.adds,gcd_calls=self.gcd_calls,
            read_integer_multiply=self.read_multiplies,read_integer_add=self.read_adds,
            max_named_signed_state_bits=self.peak_bits,state_wire_bytes=len(self.state_wire()),
            actual_integer_operator_bits=sum(abs(v).bit_length()+int(v<0) for A,c in self.T for r in A for v in r))

def pack(M,cert):
    if cert.M is not M or not cert.ok:raise ValueError('certified model')
    C0=M.C;T=tuple(dict.fromkeys(M.T));at={A:i for i,A in enumerate(T)}
    # Primitive integer matrix plus scale; identical operators shared.
    algebraic=any(cert.results[A].lam is None for A in T)
    out=bytearray((b'SCN2' if algebraic else b'SCN1')+W.uint(C0.d)+W.uint(len(M.A))+b''.join(W.uint(a) for a in M.A)+vwire(M.alpha)+rat(C0.H))
    G=C0.G;n=len(G);ident=G==C.eye(n);out+=b'\0' if ident else b'\1'+vwire(tuple(G[i][j] for i in range(n) for j in range(i,n)))
    out+=W.uint(len(T))
    for A in T:
        B,c=integer_operator(A);out+=rat(c)+b''.join(signed(v) for r in B for v in r)
        lam=cert.results[A].lam
        if lam is None:
            q=cert.results[A]
            if q.interval is None:raise ValueError('isolated algebraic witness')
            out+=b'\1'+vwire(q.interval)
        else:out+=(b'\0' if algebraic else b'')+rat(lam)
    out+=b''.join(W.uint(at[A]) for A in M.T)
    if cert.margin is not None:out+=b'\0'+rat(cert.margin)
    else:out+=b'\1'+vwire(cert.h)
    return bytes(out)

def unpack(w):
    r=W.Reader(w)
    magic=r.get(4)
    if magic not in (b'SCN1',b'SCN2'):raise ValueError('model wire')
    d=r.u();n=r.u();A=tuple(r.u() for _ in range(n));alpha=tuple(read_rat(r) for _ in range(d));H=read_rat(r)
    g=r.get(1);m=d-1
    if g==b'\0':G=C.eye(m)
    elif g==b'\1':
        S={(i,j):read_rat(r) for i in range(m) for j in range(i,m)};G=tuple(tuple(S[min(i,j),max(i,j)] for j in range(m)) for i in range(m))
    else:raise ValueError('metric tag')
    cone=C.Cone(G,H);T=[];L=[];I=[]
    for k in range(r.u()):
        c=read_rat(r);B=tuple(tuple(read_signed(r) for j in range(d)) for i in range(d));T.append(C.mscale(B,c))
        tag=r.get(1) if magic==b'SCN2' else b'\0'
        if tag==b'\0':L.append(read_rat(r));I.append(None)
        elif tag==b'\1':L.append(None);I.append((read_rat(r),read_rat(r)))
        else:raise ValueError('multiplier tag')
    ids=tuple(r.u() for _ in A)
    if any(i>=len(T) for i in ids):raise ValueError('operator id')
    M=C.Model(cone,A,alpha,tuple(T[i] for i in ids));D={a:L[i] for a,i in zip(A,ids) if L[i] is not None};J={a:I[i] for a,i in zip(A,ids) if I[i] is not None};tag=r.get(1)
    if tag==b'\0':cert=C.Certificate(M,lambda0=D,max_checks=1,algebraic_intervals=J,stop_margin=read_rat(r))
    elif tag==b'\1':cert=C.Certificate(M,lambda0=D,max_checks=1,algebraic_intervals=J,h=tuple(read_rat(r) for _ in range(d)))
    else:raise ValueError('potential tag')
    if not cert.ok or r.i!=len(w) or pack(M,cert)!=w:raise ValueError('invalid/noncanonical certified model')
    return M,cert
