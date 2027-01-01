"""PIM1 portable finite-grid proper joint predictive instrument.

The finite deployed law uses deterministic exact integer PSD rounding
of the TRUE normalized posterior after each observed byte. This is a
different explicitly defined model from the unrounded instrument.
One physical CP owns old reference, typed complete rational frame bank,
shadow routes, gates, initialization and grid precision. Directed
execution may retain a finite set of possible exact rounded states;
on cap pressure a universal PSD enclosure (not a substituted state)
or explicit refusal. No raw loader/test/run or native throughput claim.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from functools import reduce
from collections import defaultdict
from types import MappingProxyType
from causal_native_package import u,blob,Reader as Code,finish
from signed_sequence_model import vector_wire,vector_read,base_control
from pst_memory_bridge import Gate
from predictive_state_operations import Refused
from joint_predictive_instrument import Bank,Mode,Channel,negative_witness,eye

def canonical_Z(z):
    z=tuple(z)
    if not z or any(type(x)is not int for x in z):raise ValueError("actual signed integer density")
    g=reduce(gcd,(abs(x)for x in z),0)
    if not g:raise ValueError("nonzero actual density")
    return tuple(x//g for x in z)
def upper(A):return tuple(A[i][j]for i in range(len(A))for j in range(i,len(A)))
def square(z,n):
    if len(z)!=n*(n+1)//2:raise ValueError("actual symmetric stored extent")
    A=[[0]*n for _ in range(n)];k=0
    for i in range(n):
        for j in range(i,n):A[i][j]=A[j][i]=z[k];k+=1
    return tuple(tuple(r)for r in A)
def shift(n):return (n+1)//2
def payload_bits(n,D):
    # Fixed signed lane width with magnitude ≤ D+ceil(n/2).
    return (n*(n+1)//2)*(1+(D+shift(n)).bit_length())
def payload_bytes(n,D):return (payload_bits(n,D)+7)//8

def matrix_wire(A):return u(len(A))+u(len(A[0]))+b''.join(vector_wire(r)for r in A)
def matrix_read(w):
    R=Code(w);n,m=R.uint(),R.uint()
    if n<1 or m<1:raise ValueError("actual rectangular operator extent")
    A=tuple(vector_read(R,m)for _ in range(n));finish(R,matrix_wire(A));return A
def bank_wire(B):
    direct=b'\0'+B.wire()
    K=sorted(set(matrix_wire(A)for M in B.modes for y,V in M.outputs for A in V));ids={w:i for i,w in enumerate(K)}
    z=b'\1'+u(len(B.dims))+b''.join(u(n)for n in B.dims)+u(len(K))+b''.join(blob(w)for w in K)
    z+=b''.join(u(len(M.routes))+b''.join(bytes([c])+u(t)for c,t in M.routes)+u(len(M.outputs))+
        b''.join(bytes([c])+u(len(V))+b''.join(u(ids[matrix_wire(A)])for A in V)for c,V in M.outputs)for M in B.modes)
    return min((direct,z),key=lambda w:(len(w),w))
def bank_read(w):
    if not w or w[0]>1:raise ValueError("actual instrument bank layout")
    if w[0]==0:B=Bank.read(w[1:])
    else:
        R=Code(w);R.raw(1);D=tuple(R.uint()for _ in range(R.uint()));K=tuple(matrix_read(R.blob())for _ in range(R.uint()));M=[]
        for n in D:
            routes=tuple((R.raw(1)[0],R.uint())for _ in range(R.uint()));V={}
            for _ in range(R.uint()):
                c=R.raw(1)[0];ids=tuple(R.uint()for _ in range(R.uint()))
                if c in V or any(x>=len(K)for x in ids):raise ValueError("actual shared complete operator reference")
                V[c]=tuple(K[x]for x in ids)
            M.append(Mode.build(n,routes,V))
        B=Bank(D,tuple(M));finish(R,w)
    if bank_wire(B)!=w:raise ValueError("noncanonical actual bank payload")
    return B
def channel_wire(U):return u(U.out)+blob(U.mode.wire())
def channel_read(w):
    R=Code(w);m=R.uint();U=Channel(Mode.read(R.blob()),m);finish(R,channel_wire(U));return U
def default_channel(n,m):
    # Actual known trace-preserving coordinate retain/pad; discarded
    # diagonal mass reset to first destination coordinate.
    A=tuple(tuple(int(i==j)for j in range(n))for i in range(m));B=[A]
    for j in range(m,n):B.append(tuple(tuple(int(i==0 and k==j)for k in range(n))for i in range(m)))
    return Channel.build(n,m,B)
def spec_wire(D,G):
    A=tuple(u(d)+g.wire()for d,g in zip(D,G));p=b'\0'+b''.join(A);K=tuple(sorted(set(A)));ids={w:i for i,w in enumerate(K)}
    q=b'\1'+u(len(K))+b''.join(blob(w)for w in K)+b''.join(u(ids[w])for w in A)
    return min((p,q),key=lambda w:(len(w),w))
def spec_read(w,n):
    R=Code(w);tag=R.raw(1)[0]
    def row(R):return R.uint(),Gate(R.uint(),R.uint())
    if tag==0:A=tuple(row(R)for _ in range(n))
    elif tag==1:
        K=[]
        for _ in range(R.uint()):
            z=R.blob();r=Code(z);v=row(r);finish(r,u(v[0])+v[1].wire());K.append(v)
        ids=tuple(R.uint()for _ in range(n))
        if any(t>=len(K)for t in ids):raise ValueError("actual grid/gate reference")
        A=tuple(K[t]for t in ids)
    else:raise ValueError("actual grid/gate layout")
    D,G=tuple(d for d,g in A),tuple(g for d,g in A);finish(R,spec_wire(D,G));return D,G

@dataclass(frozen=True)
class Model:
    old:bytes
    bank:Bank
    grids:tuple
    gates:tuple
    initial_type:int
    initial:tuple
    overrides:tuple=() # ((source type, byte), Channel)
    def __post_init__(self):
        if type(self.old)is not bytes or not isinstance(self.bank,Bank):raise ValueError("actual reference/instrument CP")
        base_control(self.old);B=self.bank;D=tuple(self.grids);G=tuple(self.gates);t=self.initial_type
        if len(D)!=len(B.dims)or len(G)!=len(D)or any(type(x)is not int or x<1 for x in D)or any(not isinstance(g,Gate)for g in G)or type(t)is not int or not 0<=t<len(D):raise ValueError("actual finite typed grid and reserve")
        z=tuple(self.initial);n=B.dims[t];X=square(z,n)
        if z!=canonical_Z(z)or any(abs(x)>D[t]+shift(n)for x in z)or sum(X[i][i]for i in range(n))<=0 or negative_witness(X)is not None:raise ValueError("actual finite proper initial density")
        A=tuple(self.overrides);keys=tuple(k for k,U in A);C={}
        if keys!=tuple(sorted(set(keys))):raise ValueError("canonical shadow overrides")
        def get(n,m):
            if (n,m)not in C:C[n,m]=default_channel(n,m)
            return C[n,m]
        for i,n in enumerate(B.dims):
            for y in set(B.modes[i].R)|{0}:get(n,B.dims[B.dest(i,y)])
            get(n,n)
        for (i,y),U in A:
            n=B.dims[i];m=B.dims[B.dest(i,y)]
            if not isinstance(U,Channel)or U.mode.n!=n or U.out!=m or U==get(n,m):raise ValueError("actual typed nondefault shadow channel")
        object.__setattr__(self,"grids",D);object.__setattr__(self,"gates",G);object.__setattr__(self,"initial",z);object.__setattr__(self,"overrides",A)
        object.__setattr__(self,"shadow_defaults",MappingProxyType(C));object.__setattr__(self,"shadow_overrides",MappingProxyType(dict(A)))
    def shadow(self,t,y):
        m=self.bank.dims[self.bank.dest(t,y)];n=self.bank.dims[t]
        return self.shadow_overrides.get((t,y),self.shadow_defaults[n,m])
    def wire(self):
        K=tuple(sorted(set(channel_wire(U)for k,U in self.overrides)));ids={w:i for i,w in enumerate(K)}
        return (b'PIM1'+blob(self.old)+blob(bank_wire(self.bank))+blob(spec_wire(self.grids,self.gates))+
            u(self.initial_type)+vector_wire(self.initial)+u(len(K))+b''.join(blob(w)for w in K)+u(len(self.overrides))+
            b''.join(u(t)+bytes([y])+u(ids[channel_wire(U)])for (t,y),U in self.overrides))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'PIM1':raise ValueError("actual PIM1 checkpoint")
        old=R.blob();B=bank_read(R.blob());D,G=spec_read(R.blob(),len(B.dims));t=R.uint()
        if t>=len(B.dims):raise ValueError("actual initial type")
        n=B.dims[t];z=vector_read(R,n*(n+1)//2);K=tuple(channel_read(R.blob())for _ in range(R.uint()));A=[]
        for _ in range(R.uint()):
            a,y,j=R.uint(),R.raw(1)[0],R.uint()
            if j>=len(K):raise ValueError("actual shared shadow reference")
            A.append(((a,y),K[j]))
        X=cls(old,B,D,G,t,z,tuple(A));finish(R,X.wire());return X
    def reader(self,resources,limits):return Reader(self,resources,limits)

class Limits:
    """Finite named magnitude bits for every instrument-runtime
    arithmetic integer, packed state/scratch byte contracts. Python
    object/allocator/RSS and old law resident are separate actual caps.
    Conservative prechecks may refuse an operation that would cancel."""
    def __init__(self,bit_cap,state_bytes,scratch_bytes,log_bits,W=None):
        if any(type(x)is not int or x<1 for x in(bit_cap,state_bytes,scratch_bytes,log_bits))or log_bits<2:raise ValueError("actual finite instrument resource contract")
        self.bits=bit_cap;self.state_bytes=state_bytes;self.scratch_bytes=scratch_bytes;self.log_bits=log_bits;self.W=W
        self.intbytes=(bit_cap+7)//8+1;self.peak=0;self.scratch_peak=0;self.state_peak=0
    def charge(self,n=1,r=0,k="finite instrument work",*,kind=None):
        if kind is not None:
            if k!="finite instrument work" and k!=kind:raise ValueError("conflicting work label")
            k=kind
        if self.W is not None:self.W.charge(n,r,kind=k)
    def scratch(self,slots,extra=0):
        v=slots*self.intbytes+extra
        if v>self.scratch_bytes:raise Refused("actual named instrument scratch cap")
        self.scratch_peak=max(self.scratch_peak,v)
    def states(self,old,new):
        v=old+new
        if v>self.state_bytes:raise Refused("actual packed directed state-set cap")
        self.state_peak=max(self.state_peak,v)
    def ck(self,x):
        if type(x)is not int:raise ValueError("actual integer arithmetic")
        b=abs(x).bit_length()
        if b>self.bits:raise Refused("actual instrument integer magnitude cap")
        self.peak=max(self.peak,b);return x
    def pre(self,b):
        if b>self.bits:raise Refused("actual instrument pre-arithmetic bit cap")
    def add(self,a,b):
        self.ck(a);self.ck(b)
        if a and b and (a>0)==(b>0):self.pre(max(abs(a).bit_length(),abs(b).bit_length())+1)
        return self.ck(a+b)
    def sub(self,a,b):return self.add(a,-b)
    def mul(self,a,b):
        self.ck(a);self.ck(b)
        if not a or not b:return 0
        if abs(a)==1:return self.ck(a*b)
        if abs(b)==1:return self.ck(a*b)
        self.pre(abs(a).bit_length()+abs(b).bit_length());return self.ck(a*b)
    def shl(self,a,k):
        self.ck(a)
        if type(k)is not int or k<0:raise ValueError("actual integer shift")
        if not a:return 0
        self.pre(abs(a).bit_length()+k);return self.ck(a<<k)
    def rat(self,n,d=1):
        self.ck(n);self.ck(d)
        if not d:raise ValueError("actual rational denominator")
        return F(n,d)
    def q(self,a):
        if isinstance(a,bool)or not isinstance(a,(int,F)):raise ValueError("actual exact endpoint")
        if type(a)is int:self.ck(a)
        a=F(a);self.ck(a.numerator);self.ck(a.denominator);return a
    def qadd(self,a,b):
        a,b=self.q(a),self.q(b);g=gcd(a.denominator,b.denominator);x=a.denominator//g;y=b.denominator//g
        return self.rat(self.add(self.mul(a.numerator,y),self.mul(b.numerator,x)),self.mul(a.denominator,y))
    def qsub(self,a,b):return self.qadd(a,-self.q(b))
    def qmul(self,a,b):
        a,b=self.q(a),self.q(b);g=gcd(abs(a.numerator),b.denominator);h=gcd(abs(b.numerator),a.denominator)
        return self.rat(self.mul(a.numerator//g,b.numerator//h),self.mul(a.denominator//h,b.denominator//g))
    def qdiv(self,a,b):
        b=self.q(b)
        if not b:raise ValueError("actual nonzero divisor")
        return self.qmul(a,self.rat(b.denominator,b.numerator))
    def cmp(self,a,b):
        a,b=self.q(a),self.q(b)
        if a.denominator==b.denominator:return(a.numerator>b.numerator)-(a.numerator<b.numerator)
        g=gcd(a.denominator,b.denominator)
        x=self.mul(a.numerator,b.denominator//g);y=self.mul(b.numerator,a.denominator//g)
        return(x>y)-(x<y)
    def min(self,a,b):return a if self.cmp(a,b)<=0 else b
    def max(self,a,b):return a if self.cmp(a,b)>=0 else b
    def pair(self,p):
        a,b=map(self.q,p)
        if a<=0 or self.cmp(a,b)>0 or self.cmp(b,1)>0:raise ValueError("actual positive directed target")
        return a,b
    def dyadic(self,x):
        m,e=x
        if type(m)is not int or m<0 or type(e)is not int:raise ValueError("native directed dyadic")
        if not m:return F(0)
        if e>=0:return self.rat(self.shl(m,e))
        # Cancel powers of 2 BEFORE forming the denominator.
        v=(m&-m).bit_length()-1;k=min(v,-e);m>>=k;e+=k
        return self.rat(m,self.shl(1,-e))
    def sum(self,A):
        v=0
        for x in A:v=self.add(v,x)
        return v
    def qsum(self,A):
        v=F(0)
        for x in A:v=self.qadd(v,x)
        return v
    def log(self,x):
        """Directed log2 ticks by finite fixed-point binary squaring.
        Stop at a certified ambiguous bit; adapt precision only
        within actual limb bound. No giant exact power or log series."""
        x=self.q(x);k=self.log_bits
        if x<=0:raise ValueError("positive actual log argument")
        if x==1:return 0,0
        n,d=x.numerator,x.denominator;e=n.bit_length()-d.bit_length()
        if (n<self.shl(d,e)if e>=0 else self.shl(n,-e)<d):e-=1
        if e>=0:d=self.shl(d,e)
        else:n=self.shl(n,-e)
        E=self.mul(e,self.shl(1,k))
        if n==d:return E,E
        # n' and d' normalization exact; scale multiply and every
        # subsequent square fit within the actual declared cap.
        Bmax=min(self.bits-max(n.bit_length(),d.bit_length())-2,(self.bits-4)//2)
        if Bmax<1:return E,self.add(E,self.shl(1,k))
        B=min(Bmax,k+(k+1).bit_length()+2)
        def run(B):
            S=self.shl(1,B);v=self.mul(n,S);a,r=divmod(v,d);b=self.add(a,int(bool(r)));z=0
            for j in range(k):
                self.charge(1,kind="bounded directed binary log")
                if a==b==S:
                    y=self.add(E,self.shl(z,k-j));return y,y,True
                x=self.mul(a,a)//S;v=self.mul(b,b);y,r=divmod(v,S);y=self.add(y,int(bool(r)))
                T=self.add(S,S)
                if x>=T:
                    z=self.add(self.add(z,z),1);a=x//2;b=y//2+int(bool(y%2))
                elif y<=T:z=self.add(z,z);a=x;b=y
                else:
                    l=self.add(E,self.shl(z,k-j));h=self.add(l,self.shl(1,k-j));return l,h,False
            l=self.add(E,z);return (l,l,True)if a==b==S else(l,self.add(l,1),True)
        while True:
            a,b,done=run(B)
            if done or B==Bmax:return a,b
            B=min(Bmax,max(B+1,2*B))

def imul(A,B,L):
    if len(A[0])!=len(B):raise ValueError("actual integer product")
    C=tuple(zip(*B));L.charge(len(A)*len(B)*len(C),len(A)*len(C),"actual bounded integer map")
    return tuple(tuple(L.sum(L.mul(x,y)for x,y in zip(r,c))for c in C)for r in A)
def iadd(A,B,L):
    return tuple(tuple(L.add(x,y)for x,y in zip(r,s))for r,s in zip(A,B))
def scale(A,x,L):return tuple(tuple(L.mul(x,a)for a in r)for r in A)
def itr(A,L):return L.sum(A[i][i]for i in range(len(A)))
def num_map(M,y,Z,m,L):
    A=tuple((0,)*m for _ in range(m))
    for B in M.D.get(y,()):
        if len(B)!=m:raise ValueError("actual typed integer map shape")
        C=imul(imul(B,Z,L),tuple(zip(*B)),L);A=iadd(A,C,L)
    return A
def near(n,d,L):
    if d<=0:raise ValueError("positive actual posterior norm")
    q,r=divmod(abs(n),d)
    if r>=d-r:q=L.add(q,1)
    return -q if n<0 else q
def raw_grid(Y,D,L):
    t=itr(Y,L)
    if t<=0:raise ValueError("actual nonzero positive posterior")
    Z=tuple(L.mul(D,Y[i][j])for i in range(len(Y))for j in range(i,len(Y)))
    return tuple(near(x,t,L)for x in Z),all(not x%t for x in Z)
def finalize_grid(R,n,D,L,exact=False):
    if exact:return canonical_Z(R)
    a=shift(n);k=0;z=[]
    for i in range(n):
        for j in range(i,n):
            x=R[k];k+=1
            z.append(L.add(x,a)if i==j else x)
    Z=canonical_Z(z)
    if any(abs(x)>D+a for x in Z):raise AssertionError("actual finite PSD grid bound")
    return Z
def grid_numerator(Y,D,L):
    R,exact=raw_grid(Y,D,L);return finalize_grid(R,len(Y),D,L,exact)

def checked_affine(A,B,p,L):
    p=L.q(p);return iadd(scale(A,p.numerator,L),scale(B,p.denominator,L),L)
def possible_grids(A,B,p,D,L,base_slots):
    """Exact generator of finite successor states for one exact
    input density and uncertain positive scalar p. Fractional-linear
    coordinate monotonicity: all half-grid crossings, plus integer
    crossings of one varying coordinate for exact-lattice exception.
    No Cartesian product or guessed tie."""
    from functools import cmp_to_key
    lo,hi=L.pair(p);n=len(A)
    X,ex=raw_grid(checked_affine(A,B,lo,L),D,L)
    if lo==hi:yield finalize_grid(X,n,D,L,ex);return
    Y,ey=raw_grid(checked_affine(A,B,hi,L),D,L)
    ta,tb=itr(A,L),itr(B,L);vary=None;k=0
    for i in range(n):
        for j in range(i,n):
            if vary is None and L.mul(A[i][j],tb)!=L.mul(B[i][j],ta):vary=(i,j,k)
            k+=1
    if vary is None:yield finalize_grid(X,n,D,L,ex);return
    cross=sum(abs(a-b)+2 for a,b in zip(X,Y)if a!=b)+abs(X[vary[2]]-Y[vary[2]])+2
    # Packed rational crossing packet and sorted view/temporary,
    # plus existing integer matrix scratch. Actual Python RSS is
    # separate; refuse before enumerating giant crossing ranges.
    L.scratch(base_slots+12*(n*n+1),4*(cross+4)*L.intbytes)
    P={lo,hi};k=0
    def add(i,j,q):
        den=L.sub(L.mul(L.add(D,D),A[i][j]),L.mul(q,ta))
        num=L.sub(L.mul(q,tb),L.mul(L.add(D,D),B[i][j]))
        if den:
            t=L.rat(num,den)
            if L.cmp(lo,t)<=0 and L.cmp(t,hi)<=0:P.add(t)
    for i in range(n):
        for j in range(i,n):
            a,b=sorted((X[k],Y[k]));k+=1
            if a==b:continue
            for v in range(a-1,b+1):
                L.charge(1,kind="actual posterior half-grid crossing")
                add(i,j,L.add(L.add(v,v),1))
    # Any exact D-lattice posterior must hit an integer at this
    # one nonconstant coordinate; all such points are explicit.
    i,j,k=vary;a,b=sorted((X[k],Y[k]))
    for v in range(a-1,b+1):
        L.charge(1,kind="actual exact-grid crossing");add(i,j,L.add(v,v))
    P=sorted(P,key=cmp_to_key(L.cmp))
    for t in P:yield grid_numerator(checked_affine(A,B,t,L),D,L)
    for a,b in zip(P,P[1:]):
        yield grid_numerator(checked_affine(A,B,L.qdiv(L.qadd(a,b),2),L),D,L)

def effects_interval(X,y,M,U,D,p,gate,L):
    n=M.n;m=U.out
    L.scratch(12*(n*n+m*m+n*m+1))
    Z=square(X,n);t=itr(Z,L);b,a=gate.b,gate.a
    if t<=0:raise AssertionError("actual finite PSD state trace")
    S=num_map(U.mode,0,Z,m,L)
    if not a:return F(0),S,None  # gate off: ratio exactly one, U state
    J=num_map(M,y,Z,m,L)
    e=L.rat(itr(J,L),L.mul(M.scale,t))
    A=scale(S,L.mul(b,M.scale),L);B=scale(J,L.mul(a,U.mode.scale),L)
    return e,A,B

def mix_interval(e,p,gate,L):
    lo,hi=L.pair(p);a,b=gate.a,gate.b;d=L.add(a,b)
    r=L.rat(b,d);s=L.rat(a,d);l,h=e
    qlo=L.qadd(L.qmul(r,lo),L.qmul(s,l));qhi=L.qadd(L.qmul(r,hi),L.qmul(s,h))
    rlo=L.qadd(r,L.qdiv(L.qmul(s,l),hi));rhi=L.qadd(r,L.qdiv(L.qmul(s,h),lo))
    return (qlo,L.min(F(1),qhi)),(rlo,rhi)

def common_ray(M,y,U,gate,D,L):
    """Cheap exact recovery from unknown state: all installed
    actual Kraus column images share one output ray. No assertion
    that every synchronizer has this syntactic certificate."""
    v=None;i0=None
    A=U.mode.D[0]+(M.D.get(y,())if gate.a else ())
    for B in A:
        for x in zip(*B):
            j=next((j for j,t in enumerate(x)if t),None)
            if j is None:continue
            if v is None:v=tuple(x);i0=j
            else:
                if any(L.mul(a,v[i0])!=L.mul(x[i0],b)for a,b in zip(x,v)):return None
            L.charge(len(x),kind="actual common poststate ray")
    if v is None:raise AssertionError("trace-preserving shadow nonempty")
    X=tuple(tuple(L.mul(a,b)for b in v)for a in v)
    return grid_numerator(X,D,L)

class Filter:
    """Directed observer of ONE fixed portable finite-grid law.
    states=None is unknown whole PSD set, never a substituted
    density. All reported q/r intervals contain actual model values.
    Exact source scoring may refuse or give wide bounds, not guess."""
    def __init__(self,M,L):
        self.M=M;self.L=L;self.reset()
    def reset(self):
        self.t=self.M.initial_type;self.states=(self.M.initial,);self.ambiguous=self.deferred=self.recovered=self.events=0
        n=self.M.bank.dims[self.t];d=self.M.grids[self.t]
        try:self.L.states(payload_bytes(n,d),0)
        except Refused:self.states=None;self.deferred=1
    def recover(self,y,t,D,U,G):
        m=self.M.bank.dims[t]
        if m==1:return ((1,),)
        try:
            n=self.M.bank.dims[self.t];self.L.scratch(6*(n*n+m*m+n*m+1))
            z=common_ray(self.M.bank.modes[self.t],y,U,G,D,self.L)
            return None if z is None else(z,)
        except (Refused,MemoryError):return None
    def semantic(self,y):
        """Actual native probability interval for current state set.
        Unknown state uses the exact sound universal [0,1]."""
        M=self.M.bank.modes[self.t];n=M.n;m=self.M.bank.dims[self.M.bank.dest(self.t,y)];L=self.L
        if y not in M.D:return F(0),F(0)
        if self.states is None:return F(0),F(1)
        try:
            L.scratch(8*(n*n+m*m+n*m+1));a=b=None
            for X in self.states:
                Z=square(X,n);J=num_map(M,y,Z,m,L);e=L.rat(itr(J,L),L.mul(M.scale,itr(Z,L)))
                a=e if a is None else L.min(a,e);b=e if b is None else L.max(b,e)
            return a,b
        except (Refused,MemoryError):return F(0),F(1)
    def law(self,P):
        G=self.M.gates[self.t];P=tuple(P)
        if len(P)!=256:raise ValueError("actual full positive base intervals")
        n=self.M.bank.dims[self.t];m=max(self.M.bank.dims[self.M.bank.dest(self.t,y)]for y in range(256))
        self.L.scratch(8*(n*n+m*m+n*m+1)+16*256)
        if not G.a:return tuple(self.L.pair(p)for p in P)
        return tuple(mix_interval(self.semantic(y),p,G,self.L)[0]for y,p in enumerate(P))
    def step(self,y,p):
        M=self.M;L=self.L;B=M.bank;t=self.t;d=B.dest(t,y);D=M.grids[d];G=M.gates[t];U=M.shadow(t,y);m=B.dims[d]
        p=L.pair(p);old=self.states;fallback=(F(0),F(0)if y not in B.modes[t].D else F(1));E=fallback;R=None
        if old is not None:
            try:
                Z=set();a=b=None;n=B.dims[t];oldbytes=len(old)*payload_bytes(n,M.grids[t])
                for X in old:
                    e,A,C=effects_interval(X,y,B.modes[t],U,D,p,G,L)
                    if G.a:
                        a=e if a is None else L.min(a,e);b=e if b is None else L.max(b,e)
                        P=possible_grids(A,C,p,D,L,12*(n*n+m*m+n*m+1))
                    else:P=(grid_numerator(A,D,L),)
                    for z in P:
                        if z not in Z:
                            L.states(oldbytes,(len(Z)+1)*payload_bytes(m,D));Z.add(z)
                E=(a,b)if G.a else(F(0),F(0));R=tuple(sorted(Z))
            except (Refused,MemoryError):R=None;E=fallback
        rec=self.recovered;defer=self.deferred;amb=self.ambiguous
        if R is None:
            R=self.recover(y,d,D,U,G)
            if R is not None:
                try:L.states(0 if old is None else len(old)*payload_bytes(B.dims[t],M.grids[t]),payload_bytes(m,D))
                except Refused:R=None
            if R is not None:rec=L.add(rec,1)
            else:defer=L.add(defer,1)
        if R is not None and len(R)>1:amb=L.add(amb,1)
        q,r=(p,(F(1),F(1)))if not G.a else mix_interval(E,p,G,L)
        event=L.add(self.events,1)
        # Entire new observer state is computed before commit.
        self.states,self.t,self.events,self.recovered,self.deferred,self.ambiguous=R,d,event,rec,defer,amb
        return q,r
    @property
    def exact_state(self):return self.states is not None and len(self.states)==1
    def receipt(self):
        return dict(events=self.events,ambiguous_steps=self.ambiguous,deferred_steps=self.deferred,recovered_steps=self.recovered,
          exact_current_state=self.exact_state,possible_states=None if self.states is None else len(self.states),
          actual_checked_magnitude_bits=self.L.peak,named_state_peak_bytes=self.L.state_peak,named_scratch_peak_bytes=self.L.scratch_peak)

class BoundedOld:
    """Reuse the ONE installed exact/interval old observer. For a
    native directed R32 endpoint, check shift size before converting
    to rational. Bounded static ICP1 normalization is a directed
    affine box + global actual weight range, not a renormalized
    midpoint. Old observer/CP preparation has its own Resources."""
    def __init__(self,cp,R,L):
        from role_old_law import OldReader,old_definition
        base,w=base_control(cp);self.O=OldReader(old_definition(base),R,track_public=False);self.w=w;self.L=L
        for a in w.values():L.q(a)
    def reset(self):self.O.reset()
    def native_pair(self,z):
        a,b=map(self.L.dyadic,z);return self.L.pair((a,self.L.min(b,F(1))))
    def raw_prob(self,y):
        O=self.O
        if O.native is not None and not O.exact:return self.native_pair(O.native.probability(y,O.remain()))
        return self.L.pair(O.p(y))
    def denom(self,P):
        L=self.L;lo=hi=F(1);wlo=whi=F(1)
        for c,g in self.w.items():
            a,b=P[c];d=L.qsub(g,1)
            lo=L.qadd(lo,L.qmul(d,a if d>=0 else b));hi=L.qadd(hi,L.qmul(d,b if d>=0 else a))
            wlo=L.min(wlo,g);whi=L.max(whi,g)
        lo=L.max(lo,wlo);hi=L.min(hi,whi)
        if lo<=0 or L.cmp(lo,hi)>0:raise Refused("actual bounded corrected denominator")
        return lo,hi
    def correct(self,y,p,z):
        L=self.L;g=self.w.get(y,F(1));a,b=p;l,h=z
        return L.pair((L.qdiv(L.qmul(a,g),h),L.min(F(1),L.qdiv(L.qmul(b,g),l))))
    def observe(self,y):
        z=self.denom({c:self.raw_prob(c)for c in self.w});v=self.O.observe_packet(y)
        p=self.L.pair(v)if self.O.exact else self.native_pair(v)
        return self.correct(y,p,z)
    def weights(self):
        self.L.scratch(16*256)
        O=self.O
        if O.native is not None and not O.exact:P=tuple(self.native_pair(z)for z in O.native.weights(O.remain()))
        else:P=tuple(self.raw_prob(y)for y in range(256))
        z=self.denom(P);return tuple(self.correct(y,p,z)for y,p in enumerate(P))
    def close(self):self.O.close()

class Reader:
    def __init__(self,M,resources,L):
        self.M=M;self.L=L;self.F=Filter(M,L);self.old=BoundedOld(M.old,resources,L);self.failed=False
    def reset(self):
        self.old.reset();self.F.reset();self.failed=False
    def law(self):
        if self.failed:raise RuntimeError("actual observer invalid after refusal; reset/replay")
        # Whole row is an enclosure of the same proper law, not
        # independent endpoint probabilities to be sampled.
        return self.F.law(self.old.weights())
    def greedy(self):
        try:
            A=self.law();L=self.L
            for i,(a,b)in enumerate(A):
                if all(L.cmp(a,h)>0 if j<i else L.cmp(a,h)>=0 for j,(l,h)in enumerate(A)if j!=i):return i
            return None
        except Refused:return None
    def observe_ratio(self,y):
        if self.failed:raise RuntimeError("actual observer invalid after refusal; reset/replay")
        self.M.bank.dest(self.F.t,y)
        try:
            p=self.old.observe(y);return self.F.step(y,p)
        except BaseException:self.failed=True;raise
    def observe(self,y):
        p,r=self.observe_ratio(y);return p[0]if p[0]==p[1]else p
    def close(self):self.old.close()

def score_packets(M,docs,L):
    """One bounded exact/directed rounded source likelihood ratio.
    Caller supplies precisely the actual corrected old target
    endpoints on the same observed whole source, ordered per doc.
    Each doc yields (actual byte, exact p interval). Never a midpoint.
    No growing unnormalized rational products; bounded log sums."""
    A=Filter(M,L);lo=hi=N=docs_n=amb=defer=rec=0
    for doc in docs:
        A.reset();docs_n=L.add(docs_n,1)
        for y,p in doc:
            _,(a,b)=A.step(y,p);lo=L.add(lo,L.log(a)[0]);hi=L.add(hi,L.log(b)[1]);N=L.add(N,1)
        amb=L.add(amb,A.ambiguous);defer=L.add(defer,A.deferred);rec=L.add(rec,A.recovered)
    return (lo,hi),dict(events=N,docs=docs_n,ambiguous=amb,
        deferred=defer,recovered=rec,
        actual_checked_magnitude_bits=L.peak,named_state_peak_bytes=L.state_peak,named_scratch_peak_bytes=L.scratch_peak)

def score_reader(cp,documents,resources,L):
    """Canonical decoded complete reference fallback. Actual old
    observer updated once. Native batch source should use the same
    Filter semantics and shared selected endpoint packet instead."""
    M=Model.read(cp);A=M.reader(resources,L);lo=hi=N=0;D=0
    try:
        for doc in documents:
            A.reset();D=L.add(D,1)
            for y in doc:
                _,(a,b)=A.observe_ratio(y);lo=L.add(lo,L.log(a)[0]);hi=L.add(hi,L.log(b)[1]);N=L.add(N,1)
        return lo,hi
    finally:A.close()

def rounding_tariff(M,destination_counts,L):
    """Directed upper bits ticks on unrounded-vs-rounded pathwise
    one-sided regret, independent of base reservoir or future
    noncommuting operations. Actual destination count contract.
    Dimension1 and exact lattice updates incur zero (bound ignores
    unobserved exact-lattice events conservatively)."""
    A=tuple(destination_counts)
    if len(A)!=len(M.bank.dims)or any(type(x)is not int or x<0 for x in A):raise ValueError("actual typed horizon counts")
    z=0
    for n,D,m in zip(M.bank.dims,M.grids,A):
        if n==1 or not m:continue
        eta=L.rat(L.mul(n,L.add(L.mul(2,shift(n)),1)),L.mul(2,D))
        h=L.log(L.qadd(1,eta))[1]
        z=L.add(z,L.mul(m,h))
    return z

def precision_offer(dims,counts,regret,max_payload_bytes,limb_bits):
    """Minimal *peak singleton packed density payload* permitting
    this sufficient analytic rounding certificate, under declared
    horizon counts, maximum payload and magnitude bits. NOT a
    universal optimal policy or execution proof. Additional CP,
    uncertain-state/scratch/old observer resources charged separately.
    Sequentially shrink unused excess scale at that peak; other
    allocations/representations remain possible.
    """
    if isinstance(regret,bool)or not isinstance(regret,(int,F)):raise ValueError("actual rational regret budget")
    D=tuple(dims);N=tuple(counts);e=F(regret)
    if not D or len(D)!=len(N)or any(type(n)is not int or n<1 for n in D)or any(type(n)is not int or n<0 for n in N)or e<=0 or any(type(x)is not int or x<1 for x in(max_payload_bytes,limb_bits)):raise ValueError("actual precision/quality/storage contract")
    A=tuple(F(3*n*m*(2*shift(n)+1),4)if n>1 else F(0)for n,m in zip(D,N)) # 1/ln2<3/2
    def choices(B):
        G=[]
        for n,a in zip(D,A):
            if not a:g=1
            else:
                lanes=n*(n+1)//2;w=min((8*B)//lanes,limb_bits+1)
                if w<2:return None
                g=(1<<(w-1))-1-shift(n)
                if g<1:return None
            if payload_bytes(n,g)>B:return None
            G.append(g)
        return G if sum(x/g for x,g in zip(A,G))<=e else None
    H=choices(max_payload_bytes)
    if H is None:return None
    l,h=1,max_payload_bytes
    while l<h:
        b=(l+h)//2
        if choices(b)is None:l=b+1
        else:h=b
    G=choices(l)
    # Actual acceptable smaller scales reduce code/operation width.
    # Feasible greedy shrink, not a global minimum wire claim.
    for i,a in enumerate(A):
        if not a:continue
        r=e-sum(x/g for j,(x,g)in enumerate(zip(A,G))if j!=i)
        q=a/r;v=max(1,-(-q.numerator//q.denominator));G[i]=min(G[i],v)
    return tuple(G),l,sum(x/g for x,g in zip(A,G))
