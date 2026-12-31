"""AT1 exact portable attention state codec. Variable-width rational
coefficients, not a claim of fixed low-bit hardware. Caches and input
operation log are not semantic state; finite-domain reconstruction
recomputed at decode and its cost explicitly measured.
"""
from fractions import Fraction as F
from itertools import product
from math import prod
import pretrain_native_attention_tensor_20261231 as T
import pretrain_native_attention_backends_20261231 as B

def vi(n):
    if type(n) is not int or n<0:raise ValueError('unsigned')
    o=[]
    while n>=128:o.append((n&127)|128);n>>=7
    return bytes(o+[n])
def si(n):return vi(2*n if n>=0 else -2*n-1)
def rat(x):return si(x.numerator)+vi(x.denominator)
class Reader:
    def __init__(self,w):self.w=bytes(w);self.i=0
    def take(self,n):
        if n<0 or self.i+n>len(self.w):raise ValueError('short state')
        z=self.w[self.i:self.i+n];self.i+=n;return z
    def u(self):
        p=self.i;s=0;n=0
        while True:
            c=self.take(1)[0];n|=(c&127)<<s;s+=7
            if c<128:
                if self.w[p:self.i]!=vi(n):raise ValueError('noncanonical unsigned')
                return n
    def signed(self):
        n=self.u();return n//2 if n%2==0 else -(n//2)-1
    def q(self):
        a,b=self.signed(),self.u()
        if not b:raise ValueError('rational')
        x=F(a,b)
        if (x.numerator,x.denominator)!=(a,b):raise ValueError('noncanonical rational')
        return x
    def done(self):
        if self.i!=len(self.w):raise ValueError('trailing state')
def encmat(A):
    sparse=b'\1'+vi(A.nnz)+b''.join(vi(i*A.m+j)+rat(x) for (i,j),x in sorted(A.D.items()))
    # Each dense rational ≥2 bytes, so never allocate a huge dense
    # candidate that cannot strictly improve actual wire.
    if 1+2*A.n*A.m>=len(sparse):return sparse
    dense=b'\0'+b''.join(rat(A.D.get((i,j),F(0))) for i in range(A.n) for j in range(A.m))
    return min((sparse,dense),key=lambda w:(len(w),w))
def decmat(R,n,m,L):
    k=R.take(1)[0];D={}
    if k==0:
        for i in range(n):
            for j in range(m):
                x=R.q()
                if x:D[i,j]=x
    elif k==1:
        p=-1
        for _ in range(R.u()):
            z=R.u();x=R.q()
            if z<=p or z>=n*m or not x:raise ValueError('sparse matrix')
            p=z;D[z//m,z%m]=x
    else:raise ValueError('matrix codec')
    return T.Mat.make(n,m,D,L)
def encvec(v):return b''.join(rat(x) for x in v)
def encdict(D):
    return vi(len(D))+b''.join(b''.join(si(x) for x in k)+encvec(v) for k,v in sorted(D.items()))
def decdict(R,d,m):
    D={}
    for _ in range(R.u()):
        k=tuple(R.signed() for _ in range(d));v=tuple(R.q() for _ in range(m))
        if k in D or not any(v):raise ValueError('dictionary')
        D[k]=v
    return D
def encset(V,d,encode):
    V=tuple(sorted(set(V)));direct=b'\0'+vi(len(V))+b''.join(encode(x) for v in V for x in v)
    if not V:return direct
    A=tuple(tuple(sorted({v[j] for v in V})) for j in range(d))
    if prod(map(len,A))!=len(V):return direct
    factor=b'\1'+b''.join(vi(len(a))+b''.join(encode(x) for x in a) for a in A)
    return min((direct,factor),key=lambda w:(len(w),w))
def decset(R,d,decode,max_domain_records=None):
    k=R.take(1)[0]
    if k==0:
        n=R.u()
        if max_domain_records is not None and n>max_domain_records:raise T.Limit('domain record cap')
        V=tuple(tuple(decode() for _ in range(d)) for _ in range(n))
    elif k==1:
        A=tuple(tuple(decode() for _ in range(R.u())) for _ in range(d))
        if max_domain_records is not None and prod(map(len,A))>max_domain_records:raise T.Limit('Cartesian domain expansion cap')
        V=tuple(product(*A))
    else:raise ValueError('domain codec')
    if len(set(V))!=len(V):raise ValueError('domain duplicates')
    return V

def pack(state):
    A=state.A;head=lambda k:b'AT1'+bytes([k])+vi(A.d)+vi(A.m)
    if isinstance(state,B.Dictionary):return head(0)+encdict(state.D)
    if isinstance(state,B.Train):
        q=state.T
        if q.zero:return head(1)+b'\0'
        out=bytearray(head(1)+b'\1'+b''.join(vi(x) for x in q.ranks[1:]))
        for G in q.cores:
            out+=vi(len(G))
            for a,M in sorted(G.items()):out+=si(a)+encmat(M)
        out+=encmat(q.B);return bytes(out)
    if isinstance(state,B.Circuit):
        ids=A.traverse(state.active);mp={i:j for j,i in enumerate(ids)};out=bytearray(head(2)+vi(len(ids)))
        for i in ids:
            N=A.nodes[i]
            if N.kind=='literal':out+=b'\0'+encdict(dict(N.arg))
            elif N.kind=='sum':out+=b'\1'+vi(len(N.arg))+b''.join(vi(mp[j])+rat(w) for j,w in N.arg)
            else:out+=b'\2'+vi(len(N.arg))+b''.join(vi(mp[j]) for j in N.arg)
        out+=vi(len(state.active))+b''.join(vi(mp[i])+rat(w) for i,w in sorted(state.active.items()))
        return bytes(out)
    if isinstance(state,B.Finite):
        P=state.plan
        # Canonical sorted domain may change which independent queries
        # are chosen. Retain exact current evaluations in that canonical
        # basis, computed from old state via reconstruction (charged).
        q=tuple(sorted(P.Q));L=state.L;N=P if q==P.Q else B.FinitePlan(q,P.K,L)
        z=tuple(state.state) if N is P else tuple(state.query(x) for x in N.basis);out=bytearray(head(3)+encset(q,A.d,rat))
        out+=b'\0' if P.K is None else b'\1'+encset(P.K,A.d,si)
        out+=vi(N.rank)+b''.join(encvec(v) for v in z);return bytes(out)
    raise TypeError('backend')

def unpack(w,L,max_domain_records=None):
    R=Reader(w)
    if R.take(3)!=b'AT1':raise ValueError('header')
    k=R.take(1)[0];d,m=R.u(),R.u();A=B.Arena(d,m);zero=A.literal({})
    if k==0:
        z=B.Dictionary(A,zero,L);z.D=decdict(R,d,m)
    elif k==1:
        flag=R.take(1)[0];z=B.Train(A,zero,L)
        if flag==0:z.T=T.TT.empty(d,m,L)
        elif flag==1:
            r=(1,)+tuple(R.u() for _ in range(d));C=[]
            for i in range(d):
                G={}
                for _ in range(R.u()):
                    a=R.signed()
                    if a in G:raise ValueError('axis duplicate')
                    G[a]=decmat(R,r[i],r[i+1],L)
                C.append(G)
            z.T=T.TT(d,m,C,decmat(R,r[-1],m,L))
        else:raise ValueError('zero flag')
    elif k==2:
        ids=[]
        for _ in range(R.u()):
            op=R.take(1)[0]
            if op==0:i=A.literal(decdict(R,d,m))
            elif op==1:i=A.sum([(ids[R.u()],R.q()) for _ in range(R.u())])
            elif op==2:i=A.product([ids[R.u()] for _ in range(R.u())])
            else:raise ValueError('node')
            ids.append(i)
        z=B.Circuit(A,zero,L);z.active={}
        for _ in range(R.u()):
            i=ids[R.u()];v=R.q()
            if i in z.active or not v:raise ValueError('active root')
            z.active[i]=v
    elif k==3:
        Q=decset(R,d,R.q,max_domain_records);flag=R.take(1)[0]
        if flag==0:K=None
        elif flag==1:K=decset(R,d,R.signed,max_domain_records)
        else:raise ValueError('key domain flag')
        P=B.FinitePlan(Q,K,L);r=R.u()
        if r!=P.rank:raise ValueError('finite rank')
        z=B.Finite(A,zero,L,P);z.state=[tuple(R.q() for _ in range(m)) for _ in range(r)]
    else:raise ValueError('backend flag')
    R.done();return z
