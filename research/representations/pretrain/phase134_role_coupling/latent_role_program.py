"""Latent causal role coupling over an untouched positive old byte law.

Source-only exact reference; no corpus loader or data. One prebyte fresh
binary role has a neutral fair mixture equal to old B, optionally
conditioned on earlier addressed latent roles by a learned arbitrary
positive Boolean kernel. Actual shared op bank and causal public
guard/key/capture provider, no supplied boundary/target/role label.
Finite named resources with explicit refusal; exact directed offline
factor scoring/optimized variable elimination may use the same Plans.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import reduce
from math import gcd
from collections import defaultdict
from causal_native_package import u,blob,Reader as Code,finish,index
from pst_structured_memory_model import KeySpec,INVALID,guard_wire,guard_read,boundary
from pst_memory_bridge import Guard
from role_old_law import old_definition
from predictive_state_operations import Refused

def charge(W,n=1,r=0,k="latent role program"):
    if W is not None:W.charge(n,r,kind=k)
def signed(x):return u(2*x if x>=0 else -2*x-1)
def unsign(x):return x//2 if x%2==0 else -(x//2)-1
def read_flag(R):
    k=R.raw(1)[0]
    if k not in (0,1):raise ValueError("actual binary code field")
    return bool(k)
def exact(x):
    if isinstance(x,bool)or not isinstance(x,(F,int)):raise ValueError("actual exact rational role parameter")
    return F(x)
def parity_set(A):
    D=set()
    for x in A:
        if x in D:D.remove(x)
        else:D.add(x)
    return tuple(sorted(D))
def prod(A):
    z=1
    for x in A:z*=x
    return z

@dataclass(frozen=True)
class Op:
    """One shared conditional p(s|arguments)=(1+s f(args))/2.
    Sparse Walsh route uses exact L1 reserve certificate; arbitrary
    strictly positive finite Boolean kernels have direct table fallback.
    Argument is parity over a causal selector's actual handle bundle.
    """
    n:int
    den:int
    tag:int
    data:tuple
    def __post_init__(self):
        if type(self.n)is not int or self.n<0 or type(self.den)is not int or self.den<1 or type(self.tag)is not int or self.tag not in (0,1):
            raise ValueError("actual operator extent/rational scale")
        D=tuple(self.data);coeff=[]
        if self.tag==0:
            A=tuple((tuple(i),c)for i,c in D)
            if A!=tuple(sorted(A))or len({i for i,c in A})!=len(A)or any(i!=tuple(sorted(set(i)))or any(type(j)is not int or not 0<=j<self.n for j in i)or type(c)is not int or not c for i,c in A):raise ValueError("actual canonical sparse contrast terms")
            coeff=[c for i,c in A]
            if sum(map(abs,coeff))>=self.den:raise ValueError("sparse term L1 must leave positive old reserve; use full table fallback")
            D=A
        else:
            if not D or len(D)&(len(D)-1)or len(D).bit_length()-1!=self.n or any(type(c)is not int or abs(c)>=self.den for c in D):raise ValueError("actual complete strict conditional table")
            coeff=list(D)
        if reduce(gcd,(abs(c)for c in coeff),self.den)!=1:raise ValueError("actual primitive coefficient scale")
        object.__setattr__(self,"data",D)
        object.__setattr__(self,"_cap",F(sum(map(abs,coeff))if self.tag==0 else max(map(abs,coeff)),self.den))
    @classmethod
    def sparse(cls,n,terms):
        D=defaultdict(F)
        for I,c in terms:D[parity_set(I)]+=exact(c)
        T=tuple((i,c)for i,c in sorted(D.items())if c);d=1
        from math import lcm
        for i,c in T:d=lcm(d,c.denominator)
        return cls(n,d,0,tuple((i,int(c*d))for i,c in T))
    @classmethod
    def table(cls,n,values):
        from math import lcm
        V=tuple(map(exact,values));d=1
        for c in V:d=lcm(d,c.denominator)
        return cls(n,d,1,tuple(int(c*d)for c in V))
    def eval(self,A):
        A=tuple(A)
        if len(A)!=self.n or any(x not in (-1,1)for x in A):raise ValueError("actual argument bundle parity")
        if self.tag==0:return F(sum(c*prod(A[i]for i in I)for I,c in self.data),self.den)
        j=sum((x==-1)<<i for i,x in enumerate(A));return F(self.data[j],self.den)
    @property
    def kappa(self):
        return self._cap
    def terms(self,W=None):
        if self.tag==0:return tuple((I,F(c,self.den))for I,c in self.data)
        # Walsh-Hadamard transform of actual full table. Exact table
        # is always a valid general evaluation route without transform.
        A=list(self.data);N=len(A);charge(W,N*self.n,N,"actual table Fourier terms");k=1
        while k<N:
            for i in range(0,N,2*k):
                for j in range(i,i+k):
                    p,q=A[j],A[j+k];A[j],A[j+k]=p+q,p-q
            k*=2
        return tuple((tuple(i for i in range(self.n)if j>>i&1),F(c,self.den*N))for j,c in enumerate(A)if c)
    def wire(self):
        data=(u(len(self.data))+b"".join(u(len(I))+b"".join(map(u,I))+signed(c)for I,c in self.data)
              if self.tag==0 else u(len(self.data))+b"".join(map(signed,self.data)))
        return u(self.n)+u(self.den)+bytes((self.tag,))+data
    @classmethod
    def read(cls,w):
        R=Code(w);n,d,t=R.uint(),R.uint(),R.raw(1)[0];k=R.uint()
        if t==0:A=tuple((tuple(R.uint()for _ in range(R.uint())),unsign(R.uint()))for _ in range(k))
        elif t==1:A=tuple(unsign(R.uint())for _ in range(k))
        else:raise ValueError("actual operator encoding")
        X=cls(n,d,t,A);finish(R,X.wire());return X

@dataclass(frozen=True)
class Writer:
    key:KeySpec
    previous:bool=False
    retain_all:bool=False
    def __post_init__(self):
        if not isinstance(self.key,KeySpec)or type(self.previous)is not bool or type(self.retain_all)is not bool:raise ValueError("actual typed role writer")
    def wire(self):return self.key.wire()+bytes((self.previous,self.retain_all))
    @classmethod
    def read(cls,R):return cls(KeySpec.read(R),read_flag(R),read_flag(R))
@dataclass(frozen=True)
class Fold:
    """Learned finite causal fold over an actual variable-length
    handle bundle. Default absence is parity. Arbitrary finite
    variable-length Boolean function under a declared finite input
    horizon has prefix-trie realization (not always small)."""
    start:int
    rows:tuple # (next for +, next for -, output sign)
    def __post_init__(self):
        A=tuple(tuple(r)for r in self.rows)
        if not A or type(self.start)is not int or not 0<=self.start<len(A)or any(len(r)!=3 or any(type(v)is not int or not 0<=v<len(A)for v in r[:2])or type(r[2])is not int or r[2] not in(-1,1)for r in A):raise ValueError("actual binary fold")
        object.__setattr__(self,"rows",A)
    def eval(self,A):
        s=self.start
        for x in A:s=self.rows[s][int(x==-1)]
        return self.rows[s][2]
    def wire(self):
        return u(len(self.rows))+u(self.start)+b"".join(u(a)+u(b)+bytes((int(y==-1),))for a,b,y in self.rows)
    @classmethod
    def read(cls,w):
        R=Code(w);n,s=R.uint(),R.uint();A=tuple((R.uint(),R.uint(),-1 if read_flag(R)else 1)for _ in range(n));X=cls(s,A);finish(R,X.wire());return X

@dataclass(frozen=True)
class Selector:
    namespace:int
    key:KeySpec
    previous:bool=False
    all_handles:bool=False
    fold:object=None
    def __post_init__(self):
        if type(self.namespace)is not int or self.namespace<0 or not isinstance(self.key,KeySpec)or type(self.previous)is not bool or type(self.all_handles)is not bool or self.fold is not None and not isinstance(self.fold,Fold):raise ValueError("actual typed role selector")
    def wire(self):return u(self.namespace)+self.key.wire()+bytes((self.previous,self.all_handles))+ (b"\0"if self.fold is None else b"\1"+blob(self.fold.wire()))
    @classmethod
    def read(cls,R):
        n=R.uint();k=KeySpec.read(R);p,a=read_flag(R),read_flag(R);F=Fold.read(R.blob())if read_flag(R)else None;return cls(n,k,p,a,F)
@dataclass(frozen=True)
class Call:
    op:int
    selectors:tuple
    def __post_init__(self):
        A=tuple(self.selectors)
        if type(self.op)is not int or self.op<0 or any(not isinstance(x,Selector)for x in A):raise ValueError("actual role invocation")
        object.__setattr__(self,"selectors",A)
    def wire(self):return u(self.op)+u(len(self.selectors))+b"".join(x.wire()for x in self.selectors)
    @classmethod
    def read(cls,R):return cls(R.uint(),tuple(Selector.read(R)for _ in range(R.uint())))
@dataclass(frozen=True)
class Role:
    guard:object
    pair:tuple
    strength:F=F(1)
    writer:object=None
    call:object=None
    def __post_init__(self):
        A=tuple(self.pair);a=exact(self.strength)
        if self.guard is not None and not isinstance(self.guard,Guard)or len(A)!=2 or any(type(c)is not int or not 0<=c<256 for c in A)or A[0]==A[1]or not 0<=a<=1 or self.writer is not None and not isinstance(self.writer,Writer)or self.call is not None and not isinstance(self.call,Call):
            raise ValueError("actual causal role definition")
        object.__setattr__(self,"pair",A);object.__setattr__(self,"strength",a)
    def wire(self):
        return (blob(guard_wire(self.guard))+bytes(self.pair)+u(self.strength.numerator)+u(self.strength.denominator)+
            (b"\0"if self.writer is None else b"\1"+self.writer.wire())+(b"\0"if self.call is None else b"\1"+self.call.wire()))
    @classmethod
    def read(cls,w):
        R=Code(w);g=guard_read(R.blob());p=tuple(R.raw(2));a=F(R.uint(),R.uint());D=Writer.read(R)if read_flag(R)else None;C=Call.read(R)if read_flag(R)else None
        X=cls(g,p,a,D,C);finish(R,X.wire());return X

@dataclass(frozen=True)
class Model:
    old:bytes
    roles:tuple
    ops:tuple
    def __post_init__(self):
        A,O=tuple(self.roles),tuple(self.ops)
        if not A or type(self.old)is not bytes or any(not isinstance(x,Role)for x in A)or any(not isinstance(x,Op)for x in O)or len({guard_wire(x.guard)for x in A})!=len(A):
            raise ValueError("actual role bank/unique dispatch guards")
        for R in A:
            if R.call is not None:
                C=R.call;index(C.op,len(O))
                if len(C.selectors)!=O[C.op].n:raise ValueError("actual call arity")
                for q in C.selectors:
                    index(q.namespace,len(A))
                    if A[q.namespace].writer is None:raise ValueError("actual addressable role namespace")
        object.__setattr__(self,"roles",A);object.__setattr__(self,"ops",O)
        object.__setattr__(self,"base",old_definition(self.old))
        object.__setattr__(self,"order",tuple(sorted(range(len(A)),key=lambda i:(-len(A[i].guard.pairs)if A[i].guard is not None else 0,guard_wire(A[i].guard)))))
    def wire(self):
        return b"RLC1"+blob(self.old)+u(len(self.ops))+b"".join(blob(x.wire())for x in self.ops)+u(len(self.roles))+b"".join(blob(x.wire())for x in self.roles)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"RLC1":raise ValueError("actual latent role coupling checkpoint")
        old=R.blob();O=tuple(Op.read(R.blob())for _ in range(R.uint()));A=tuple(Role.read(R.blob())for _ in range(R.uint()))
        X=cls(old,A,O);finish(R,X.wire());return X
    @property
    def payload_bytes(self):return 4+len(u(len(self.old)))+len(u(len(self.ops)))+sum(len(blob(x.wire()))for x in self.ops)+len(u(len(self.roles)))+sum(len(blob(x.wire()))for x in self.roles)
    def reader(self,resources,limits):return Online(self,resources,limits)

@dataclass(frozen=True)
class Plan:
    """Causal prebyte stage (selected role, frozen address and actual
    earlier handle bundles). No target byte/probability dependency."""
    role:int
    key:object
    args:object # None = no call or any missing argument -> fair fresh
@dataclass(frozen=True)
class Variable:
    id:int
    role:int
    bundles:object
    op:object
    folds:tuple=()
    def parents(self):return tuple(sorted(set(v for A in (self.bundles or ())for v in A)))
    def value(self,s):
        if self.op is None:return F(0)
        R=self.folds or (None,)*len(self.bundles)
        return self.op.eval(tuple(prod(s(v)for v in A)if f is None else f.eval(s(v)for v in A)for A,f in zip(self.bundles,R)))
    def monomials(self,W=None,term_cap=None):
        if self.op is None:return ()
        if any(f is not None for f in self.folds):
            # Any installed finite fold has an exact finite Walsh
            # expansion on its ACTUAL distinct argument handles.
            # It is optional; refusal leaves whole factor inference.
            P=self.parents();n=len(P)
            if type(term_cap)is not int or term_cap<1 or n>=term_cap.bit_length()or (1<<n)>term_cap:raise Refused("actual nonparity fold Fourier expansion cap")
            N=1<<n;I={v:i for i,v in enumerate(P)};A=[]
            charge(W,N*(sum(map(len,self.bundles))+len(self.op.data)+n+1),N,"actual fold Fourier expansion")
            for j in range(N):A.append(int(self.value(lambda v:-1 if j>>I[v]&1 else 1)*self.op.den))
            k=1
            while k<N:
                for i in range(0,N,2*k):
                    for j in range(i,i+k):
                        a,b=A[j],A[j+k];A[j],A[j+k]=a+b,a-b
                k*=2
            return tuple((tuple(v for i,v in enumerate(P)if j>>i&1)+(self.id,),F(c,self.op.den*N))for j,c in enumerate(A)if c)
        A=defaultdict(F)
        for I,c in self.op.terms(W):
            P=parity_set((self.id,*(v for i in I for v in self.bundles[i])));A[P]+=c
        return tuple((P,c)for P,c in sorted(A.items())if c)

class Limits:
    """Actual named resource caps; Python allocator/RSS separate.
    Refusal invalidates mutable online object until reset/replay."""
    def __init__(self,capture_bytes,keys,handles,cells,integer_bits,W=None):
        if any(type(x)is not int or x<1 for x in (capture_bytes,keys,handles,cells,integer_bits)):raise ValueError("actual finite role execution resources")
        self.capture_bytes=capture_bytes;self.keys=keys;self.handles=handles;self.cells=cells;self.bits=integer_bits;self.W=W
    def work(self,n=1,r=0,k="actual role execution"):charge(self.W,n,r,k)
    def checked(self,x):
        x=exact(x)
        if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>self.bits:raise Refused("actual role rational magnitude cap")
        return x
    def imul(self,a,b):
        if a and b and abs(a).bit_length()+abs(b).bit_length()>self.bits+1:raise Refused("actual role multiplication limb cap")
        q=a*b
        if abs(q).bit_length()>self.bits:raise Refused("actual role integer cap")
        return q
    def add(self,a,b):
        a,b=self.checked(a),self.checked(b);g=gcd(a.denominator,b.denominator)
        x,y=self.imul(a.numerator,b.denominator//g),self.imul(b.numerator,a.denominator//g)
        z=x+y
        if abs(z).bit_length()>self.bits:raise Refused("actual role addition limb cap")
        return self.checked(F(z,self.imul(a.denominator,b.denominator//g)))
    def mul(self,a,b):
        a,b=self.checked(a),self.checked(b);g=gcd(abs(a.numerator),b.denominator);h=gcd(abs(b.numerator),a.denominator)
        return self.checked(F(self.imul(a.numerator//g,b.numerator//h),self.imul(a.denominator//h,b.denominator//g)))
    def div(self,a,b):
        b=self.checked(b)
        if not b:raise ValueError("actual nonzero role normalization")
        return self.mul(a,F(b.denominator,b.numerator))
    def size(self,n):
        # Do not construct a giant 2^n before cap check.
        if n>=self.cells.bit_length()or (1<<n)>self.cells:raise Refused("actual exact role separator table cap")
        return 1<<n
    def capture(self,P,extra=0):
        b=len(P.tape)+P.previous_bytes+P.key_bytes+extra
        if b>self.capture_bytes:raise Refused("actual named role captured byte payload")
        return b
    def check_provider(self,P,extra=0):
        b=self.capture(P,extra)
        if P.key_count>self.keys or P.handle_count>self.handles:raise Refused("actual named role addresses cap")
        self.work(1,P.key_count+P.handle_count+b,"actual role live address payload")

def field_extent(x):
    return 1 if x is None else 1+len(u(x))if type(x)is int else 1+len(u(len(x)))+len(x)if type(x)is bytes else (_ for _ in ()).throw(ValueError("actual key field"))
def key_extent(k):
    return 1 if k==INVALID else 1+len(u(len(k[1])))+sum(map(field_extent,k[1]))+field_extent(k[2])

class Provider:
    """Concrete public provider using already installed MOP Guard,
    KeySpec, completed current/previous capture, latest/all handles.
    One active role per raw byte. All individual guard capture clocks
    update on their actual observed postbyte event, even if not winner.
    """
    def __init__(self,M,L):
        self.M=M;self.L=L
        self.content=tuple((r.writer is not None and r.writer.key.content)or (r.call is not None and any(q.key.content for q in r.call.selectors))for r in M.roles)
        self.prev_content=tuple((r.writer is not None and r.writer.previous and r.writer.key.content)or (r.call is not None and any(q.previous and q.key.content for q in r.call.selectors))for r in M.roles)
        self.reset()
    def reset(self):
        n=len(self.M.roles);self.start=[0]*n;self.prev=[None]*n;self.tape=bytearray();self.base=self.time=0
        self.store=[{}for _ in range(n)];self.pending=None;self.next_id=0;self.key_count=self.handle_count=self.key_bytes=self.previous_bytes=0
    def alive(self):return frozenset(v for D in self.store for A in D.values()for v in A)
    def variable(self):
        P=self.pending
        if P is None:return None
        C=self.M.roles[P.role].call;K=self.M.ops[C.op]if C is not None and P.args is not None else None
        return Variable(self.next_id,P.role,P.args,K,tuple(q.fold for q in C.selectors)if K is not None else ())
    def commit(self,V):
        P=self.pending
        if V is None:
            if P is not None:raise ValueError("actual missing role commit")
            return ()
        if P is None or V.id!=self.next_id or V.role!=P.role:raise ValueError("actual staged role identity")
        R=self.M.roles[P.role]
        dead=(V.id,)
        if R.writer is not None and P.key!=INVALID:
            D=self.store[P.role];old=D.get(P.key,());A=old if R.writer.retain_all else ()
            dk=int(P.key not in D);db=key_extent(P.key)if dk else 0;dh=len(A)+1-len(old)
            if self.key_count+dk>self.L.keys or self.handle_count+dh>self.L.handles:raise Refused("actual role address/handle append cap")
            self.L.capture(self,db);D[P.key]=A+(V.id,);self.key_count+=dk;self.key_bytes+=db;self.handle_count+=dh
            dead=()if R.writer.retain_all else old
        self.next_id+=1;self.pending=None
        self.L.check_provider(self);return dead
    def after(self,y,event):
        """Actual observed byte only. Stage the NEXT emission."""
        index(y,256)
        if self.pending is not None:raise ValueError("actual role not committed")
        self.time+=1
        if any(self.content):
            self.L.capture(self,1);self.tape.append(y)
        win=None
        for i in self.M.order:
            R=self.M.roles[i];self.L.work(1+(0 if R.guard is None else len(R.guard.pairs)),0,"actual public role guard")
            if not boundary(R.guard,event):continue
            # Placeholder content is used ONLY for content-free keys.
            # No invented spelling can be passed to a content key.
            if self.content[i]:
                j=self.start[i]-self.base;self.L.capture(self,2*(len(self.tape)-j)+(0 if win is None else key_extent(win.key)));w=bytes(memoryview(self.tape)[j:])
            else:w=b"\0"
            p=self.prev[i];v=w if self.prev_content[i]else b"\0";self.prev[i]=v;self.start[i]=self.time
            self.previous_bytes+=len(v)-(0 if p is None else len(p))
            if win is not None:continue
            W=R.writer;k=INVALID if W is None else W.key.key(p if W.previous else w,event);A=None
            if R.call is not None:
                B=[]
                for q in R.call.selectors:
                    v=q.key.key(p if q.previous else w,event);z=self.store[q.namespace].get(v,())
                    if not z:break
                    B.append(z if q.all_handles else z[-1:])
                if len(B)==len(R.call.selectors):A=tuple(B)
            win=Plan(i,k,A)
        if any(self.content):
            start=min(self.start[i]for i,x in enumerate(self.content)if x);n=start-self.base
            if n:del self.tape[:n];self.base=start
        self.pending=win;self.L.check_provider(self,0 if win is None else key_extent(win.key))

def role_sign(R,y):return (1 if y==R.pair[0]else -1 if y==R.pair[1]else 0)if R.strength else 0
def mean_interval(R,y,pa,pb):
    """Positive directed old probability endpoints for the two actual
    prebyte pair channels. Returns exact neutral posterior mean box."""
    if not role_sign(R,y):return F(0),F(0)
    a,b=map(exact,pa);c,d=map(exact,pb)
    if not 0<a<=b<=1 or not 0<c<=d<=1:raise ValueError("actual directed positive old pair")
    if y==R.pair[0]:return R.strength*min(1,c/b),R.strength*min(1,d/a)
    return -R.strength*min(1,b/c),-R.strength*min(1,a/d)
def target_query_only_box(R,y,p):
    """No counterpart query. True sharp per-use magnitude bound
    from old target probability alone and total probability one."""
    s=role_sign(R,y)
    if not s:return F(0),F(0)
    lo,hi=map(exact,p)
    if not 0<lo<=hi<=1:raise ValueError("actual positive old target endpoint")
    b=R.strength*min(1,(1-lo)/lo)
    return (F(0),b)if s>0 else (-b,F(0))

@dataclass(frozen=True)
class Component:
    vars:tuple
    p:tuple # binary assignment index bit i=minus
class Posterior:
    """Exact adaptive independent-component reference. Untouched
    components never expanded. On an active cross-component call,
    enumerate actual joint scope under declared capacity; general
    factor elimination may improve this route, no silent truncation.
    Used for exact online state and positive endpoint source partition.
    """
    def __init__(self,L):
        self.L=L;self.C={};self.owner={};self.cells=0
    def _install(self,C):
        if not C.vars:return
        k=C.vars[0]
        if k in self.C or any(v in self.owner for v in C.vars):raise AssertionError("actual disjoint component")
        if self.cells+len(C.p)>self.L.cells:raise Refused("actual retained role component cells")
        self.C[k]=C;self.cells+=len(C.p)
        for v in C.vars:self.owner[v]=k
    def _remove(self,k):
        C=self.C.pop(k);self.cells-=len(C.p)
        for v in C.vars:del self.owner[v]
        return C
    def _scope(self,V):
        if V.op is None or not V.op.kappa:return (),(),{}
        P=V.parents();K=tuple(sorted(set(self.owner[v]for v in P)));A=tuple(sorted(v for k in K for v in self.C[k].vars))
        return K,A,{v:i for i,v in enumerate(A)}
    def _iter(self,K,A,I):
        L=self.L;N=L.size(len(A));S=[(self.C[k],tuple(I[v]for v in self.C[k].vars))for k in K]
        for j in range(N):
            L.work(len(A)+len(K)+1,self.cells,"actual scoped role assignment")
            p=F(1)
            for C,T in S:
                q=sum(((j>>i)&1)<<z for z,i in enumerate(T));p=L.mul(p,C.p[q])
                if not p:break
            if p:yield j,p
    def _value(self,V,j,I):
        if V.op is None or not V.op.kappa:return F(0)
        self.L.work(sum(map(len,V.bundles))+len(V.op.data),self.cells,"actual role conditional call")
        return self.L.checked(V.value(lambda v:-1 if j>>I[v]&1 else 1))
    def mean(self,V):
        K,A,I=self._scope(V);L=self.L;z=F(0)
        for j,p in self._iter(K,A,I):z=L.add(z,L.mul(p,self._value(V,j,I)))
        return z
    def step(self,V,unary):
        """Conditional prior times actual observed unary factor:
           unary=(1+m,1-m) for exact observer, independent positive
           endpoint factors for directed full-source partition.
           Return local scaling; if zero endpoint mass, abort branch."""
        L=self.L;w=tuple(map(L.checked,unary))
        if len(w)!=2 or min(w)<0:raise ValueError("actual nonnegative unary likelihood")
        K,A,I=self._scope(V);N=L.size(len(A)+1)
        if self.cells+2*N>L.cells:raise Refused("actual transactional joined component payload")
        if V.id in self.owner or A and A[-1]>=V.id:raise AssertionError("actual new causal role id")
        B=[F(0)]*N;z=F(0);h=N//2
        for j,p in self._iter(K,A,I):
            f=self._value(V,j,I)
            for k,s in enumerate((1,-1)):
                v=L.mul(L.mul(p,L.div(L.add(1,L.mul(s,f)),2)),w[k]);B[j+k*h]=v;z=L.add(z,v)
        if not z:return F(0) # exact endpoint impossible; caller discards
        C=Component(A+(V.id,),tuple(L.div(x,z)for x in B))
        for k in K:self._remove(k)
        self._install(C);return z
    def drop(self,ids):
        """Marginalize only actually dead online handles, or actual
        final known use in complete offline source graph."""
        D=defaultdict(set)
        for v in ids:
            if v in self.owner:D[self.owner[v]].add(v)
        L=self.L
        for k,Z in D.items():
            C=self.C[k];T=tuple(i for i,v in enumerate(C.vars)if v not in Z);A=tuple(C.vars[i]for i in T)
            if not A:self._remove(k);continue
            N=L.size(len(A))
            if self.cells+2*N>L.cells:raise Refused("actual role marginal table payload")
            B=[F(0)]*N
            for j,p in enumerate(C.p):
                L.work(len(T)+1,self.cells+N,"actual role marginal")
                i=sum(((j>>v)&1)<<t for t,v in enumerate(T));B[i]=L.add(B[i],p)
            self._remove(k);self._install(Component(A,tuple(B)))

class Online:
    """Actual exact native old-law reader plus exact installed role
    posterior. Interval old observer refuses this reference route;
    directed finite source partition is a separate safe scorer.
    No approximate posterior substitution or external hidden state."""
    def __init__(self,M,resources,limits):
        self.M=M;self.L=limits
        for op in M.ops:limits.checked(F(1,op.den))
        for r in M.roles:limits.checked(r.strength)
        self.old=M.base.reader(resources)
        if not self.old.exact:
            self.old.close();raise Refused("actual exact role reference requires exact old pair probabilities")
        self.P=Provider(M,limits);self.reset()
    def reset(self):
        self.old.reset();self.P.reset();self.Q=Posterior(self.L);self.failed=False
    def check(self):
        if self.failed:raise RuntimeError("actual failed role reader, reset/replay")
    def law(self):
        self.check();A=tuple(a for a,b in self.old.weights());V=self.P.variable()
        if V is None:return A
        R=self.M.roles[V.role];a,b=R.pair;L=self.L;d=L.mul(R.strength,min(A[a],A[b]));f=self.Q.mean(V);x=L.mul(d,f)
        B=list(A);B[a]=L.add(B[a],x);B[b]=L.add(B[b],-x)
        return tuple(B)
    def greedy(self):
        A=self.law();return min(range(256),key=lambda i:(-A[i],i))
    def observe(self,y):
        self.check();index(y,256);V=self.P.variable();L=self.L;e=self.old.event(y)
        try:
            if V is None:r=F(1)
            else:
                R=self.M.roles[V.role];m=F(0)
                if role_sign(R,y):
                    a,b=R.pair;m,h=mean_interval(R,y,self.old.p(a),self.old.p(b))
                    if m!=h:raise AssertionError("actual exact old paired law")
                r=self.Q.step(V,(L.add(1,m),L.add(1,-m)))
                if r<=0:raise AssertionError("actual strict role reserve")
            a,b=self.old.observe(y)
            if a!=b:raise AssertionError("actual exact old selected law")
            self.Q.drop(self.P.commit(V));self.P.after(y,e)
            q=L.mul(a,r)
            if not 0<q<=1:raise AssertionError("actual normalized role law")
            return q
        except BaseException:self.failed=True;raise
    def close(self):self.old.close()

@dataclass(frozen=True)
class Use:
    doc:int
    pos:int # global raw position
    byte:int
    V:Variable
    sign:int

def uses(M,S,L):
    """Actual source schedule from SAME public old event port.
    S is existing ObservedSource/compact Source (raw docs,O,event).
    No target is used to choose pending role/binding/call. The role
    exists BEFORE its byte, and postbyte cursor changes only afterwards.
    """
    if getattr(S,"old_cp",None)!=M.old and getattr(getattr(S,"M",None),"wire",lambda:None)()!=M.old:
        raise ValueError("actual same old source identity")
    P=Provider(M,L);n=0
    for d,X in enumerate(S.raw):
        P.reset()
        for j,y in enumerate(X):
            L.work(1,0,"actual public source event")
            t=S.O[d]+j;V=P.variable()
            if V is not None:
                R=M.roles[V.role];yield Use(d,t,y,V,role_sign(R,y))
            P.commit(V);P.after(y,S.event(t));n+=1
    if n!=S.N:raise AssertionError("actual whole raw source traversal")

class GF2Rows:
    """Sparse exact row span. Cap uses stored incidence entries, not
    a universal RSS claim. No giant global bit shift."""
    def __init__(self,entries,W=None):
        if type(entries)is not int or entries<1:raise ValueError("actual finite incidence payload")
        self.cap=entries;self.W=W;self.rows={};self.entries=0
    def reduce(self,V):
        V=set(V);charge(self.W,len(V),self.entries+len(V),"actual parity row")
        if self.entries+len(V)>self.cap:raise Refused("actual parity row packet cap")
        while V:
            p=max(V);A=self.rows.get(p)
            if A is None:break
            if self.entries+len(V)+len(A)>self.cap:raise Refused("actual parity elimination cap")
            charge(self.W,len(V)+len(A),self.entries+len(V)+len(A),"actual parity row elimination")
            V.symmetric_difference_update(A)
        return V
    def add(self,V):
        A=self.reduce(V)
        if not A:return False
        if self.entries+len(A)>self.cap:raise Refused("actual parity row basis cap")
        self.rows[max(A)]=frozenset(A);self.entries+=len(A);return True
    def member(self,V):return not self.reduce(V)

def structural_query_support(records,entries,W=None):
    """Complete ONE document's actual Use records. All nonzero
    instantiated Walsh terms yield incidence columns, grouped by role
    factor (a legal expansion chooses at most one per factor).
    Row span over uninformative variables certifies exact omissions.
    Single monomial per factor: criterion exact for formal independent
    coefficients, not sufficient for tied actual gain.
    """
    if type(records)is not tuple:raise ValueError("actual preadmitted immutable document records")
    A=records
    if any(r.V.id!=i for i,r in enumerate(A))or any(r.doc!=A[0].doc for r in A):raise ValueError("actual complete ordered doc role records")
    incidence=[set()for _ in A];columns=nnz=0;grouped=False
    for r in A:
        T=r.V.monomials(W,max(0,entries-nnz));grouped|=len(T)>1
        for P,c in T:
            if not c or r.V.id not in P or any(not 0<=v<=r.V.id for v in P):raise AssertionError("actual causal conditional incidence")
            nnz+=len(P)
            if nnz>entries:raise Refused("actual parity incidence packet cap")
            for v in P:incidence[v].add(columns)
            columns+=1
    if nnz>=entries and columns:raise Refused("actual parity basis needs capacity beyond incidence")
    R=GF2Rows(max(1,entries-nnz),W)
    for r,V in zip(A,incidence):
        if not r.sign:R.add(V)
    Q=tuple(r for r,V in zip(A,incidence)if r.sign and not R.member(V))
    return QueryCertificate(A,Q,columns,len(R.rows),grouped)

@dataclass(frozen=True)
class QueryCertificate:
    records:tuple
    query_uses:tuple
    columns:int
    rank:int
    grouped_relaxation:bool
    @property
    def all_rate_neutral(self):return self.rank==self.columns
    @property
    def omitted(self):return frozenset(r.V.id for r in self.records if r.sign)-frozenset(r.V.id for r in self.query_uses)

def source_upper(M,records):
    """All rate / all latent posterior source bound, exact physical
    CP fee outside. Cannot prune a memory-only role by own pair count."""
    z=0
    for r in records:
        if r.sign:z+=1
    return z,8*M.payload_bytes

def fixed_partition(records,means,limits,side=0,certificate=None):
    """Complete ONE actual document, exact or independent positive
    endpoint factors from actual directed mean boxes (not endpoint
    substitution in a signed polynomial). Returns local scaling
    sequence; sum directed log ticks under existing scorer.
    Offline last-use elimination is legal ONLY in this complete graph.
    """
    if type(records)is not tuple:raise ValueError("actual preadmitted immutable document records")
    A=records
    if side not in(-1,0,1)or any(r.V.id!=i for i,r in enumerate(A))or any(r.doc!=A[0].doc for r in A):raise ValueError("actual complete ordered document")
    if certificate is not None and (not isinstance(certificate,QueryCertificate)or certificate.records!=A):raise ValueError("actual same graph query support certificate")
    omit=frozenset()if certificate is None else certificate.omitted
    if set(means)-{r.V.id for r in A}or any(r.sign and r.V.id not in means and r.V.id not in omit for r in A):raise Refused("actual non-omittable neutral mean packet missing")
    L=limits;Q=Posterior(L);last={r.V.id:r.V.id for r in A}
    for r in A:
        if r.V.op is not None and r.V.op.kappa:
            for v in r.V.parents():last[v]=r.V.id
    D=defaultdict(list)
    for v,i in last.items():D[i].append(v)
    for r in A:
        lo,hi=map(L.checked,means.get(r.V.id,(0,0)))
        if not -1<=lo<=hi<=1 or side==0 and lo!=hi or r.sign==0 and (lo or hi)or r.sign>0 and lo<0 or r.sign<0 and hi>0:raise ValueError("actual exact/directed neutral mean/sign")
        x,y=(lo,hi)if side<0 else (hi,lo)if side>0 else(lo,lo)
        z=Q.step(r.V,(L.add(1,x),L.add(1,-y)));yield z
        if not z:return # zero lower endpoint, no finite log certificate
        Q.drop(D[r.V.id])

def schedule_key(M):
    """Exact public structural equality, no coefficient/emitter
    assumptions. Fold and operation ID do not change public lookup;
    installed actual selector handle modes/keys do."""
    return tuple((guard_wire(r.guard),None if r.writer is None else r.writer.wire(),
        None if r.call is None else tuple((q.namespace,q.key.wire(),q.previous,q.all_handles)for q in r.call.selectors))for r in M.roles)
def rebind_use(r,M):
    R=M.roles[r.V.role];V=r.V;C=R.call
    K=M.ops[C.op]if C is not None and V.bundles is not None else None
    X=Variable(V.id,V.role,V.bundles,K,tuple(q.fold for q in C.selectors)if K is not None else ())
    return Use(r.doc,r.pos,r.byte,X,role_sign(R,r.byte))

def preflight_shared(models,S,L,*,records_cap,refs_cap,incidence_cap,query_cap,incumbent_upper_bits,fee_lower_bits=None,progress=None):
    """Source-only public preflight, BEFORE any counterpart old query.
    Actual supplied learned finite Model menu, no hidden labels. Share
    one causal scan for exact public schedule aliases. Count actual
    paired-target upper, test per-doc parity relevance, retain only
    actual necessary counterpart requests within caller named cap.
    Full code fee and source threshold applied to full graph, never a
    parent-only role. Any over-cap route explicitly unresolved. Fixed
    actual physical offers by default; optional fee_lower_bits must
    be independently proved for any wider coefficient/syntax menu.
    Query omission transfers only to subsets of these actual columns
    on the same invocation graph/role channels, not new terms.
    """
    A=tuple(models);I=exact(incumbent_upper_bits)
    if any(type(x)is not int or x<1 for x in(records_cap,refs_cap,incidence_cap,query_cap))or not A:
        raise ValueError("actual preflight resource/menu contract")
    floor=None if fee_lower_bits is None else tuple(fee_lower_bits)
    if floor is not None and (len(floor)!=len(A) or any(type(x)is not int or x<0 or x>8*M.payload_bytes for x,M in zip(floor,A))):raise ValueError("actual externally proven physical fee lower menu")
    G=defaultdict(list);rows=[]
    for j,M in enumerate(A):
        if not isinstance(M,Model)or (getattr(S,"old_cp",None)!=M.old and getattr(getattr(S,"M",None),"wire",lambda:None)()!=M.old):raise ValueError("actual physical model offer with SAME source old identity")
        G[schedule_key(M)].append(j);rows.append(dict(model=M,paired=0,rank_complete=True,neutral=True,queries=set(),query_complete=True,docs=0))
    # Whole-group named retained query entries (not per-model hidden cap).
    kept=0
    def lose(j):
        nonlocal kept
        R=rows[j];kept-=len(R["queries"]);R["queries"].clear();R["query_complete"]=False
    for K,J in G.items():
        ref=A[J[0]];doc=-1;packet=[];refs=0;bad=False;H=defaultdict(int)
        def finish_doc():
            nonlocal kept
            if doc<0:return
            for j in J:
                R=rows[j];M=A[j];R["docs"]+=1
                # Count support even if actual graph materialization refused.
                z=sum(n for (r,y),n in H.items()if role_sign(M.roles[r],y))
                R["paired"]+=z
                if bad:R["rank_complete"]=False;R["neutral"]=False;lose(j);continue
                if not R["rank_complete"]:continue
                try:
                    X=tuple(rebind_use(r,M)for r in packet);C=structural_query_support(X,incidence_cap,L.W)
                except (Refused,MemoryError):
                    R["rank_complete"]=False;R["neutral"]=False;lose(j);continue
                R["neutral"]&=C.all_rate_neutral
                if R["query_complete"]:
                    for r in C.query_uses:
                        role=M.roles[r.V.role];q=(r.pos,role.pair[1]if r.sign>0 else role.pair[0])
                        if q not in R["queries"]:
                            if kept>=query_cap:lose(j);break
                            R["queries"].add(q);kept+=1
                if progress is not None:progress(j,doc,R["paired"],R["rank_complete"],R["neutral"],len(R["queries"]),R["query_complete"])
        for r in uses(ref,S,L):
            if r.doc!=doc:
                finish_doc();packet=[];refs=0;bad=False;H.clear();doc=r.doc
            H[r.V.role,r.byte]+=1
            if not bad:
                n=sum(map(len,r.V.bundles or ()))
                if len(packet)>=records_cap or refs+n>refs_cap:
                    packet=[];bad=True
                else:packet.append(r);refs+=n
        finish_doc()
    out=[]
    for j,R in enumerate(rows):
        M=A[j];fee=8*M.payload_bytes;minimum=fee if floor is None else floor[j];U=R["paired"]-minimum
        # An equality to threshold is not a strict incumbent win.
        if U<=I:status="cannot_beat_required_upper_threshold"
        elif R["rank_complete"]and R["neutral"]:status="complete_source_neutral"
        elif not R["rank_complete"]or not R["query_complete"]:status="unresolved_resource"
        else:status="structural_candidate_only"
        Q=tuple(sorted(R["queries"]))if status=="structural_candidate_only"else ()
        out.append(dict(model=M,paired_upper_bits=R["paired"],physical_fee_bits=fee,paid_upper_bits=U,
            fee_lower_bits=minimum,rank_complete=R["rank_complete"],complete_source_neutral=R["rank_complete"]and R["neutral"],
            query_complete=R["query_complete"],queries=Q,status=status,nonempty_role_docs=R["docs"]))
    return tuple(out)

