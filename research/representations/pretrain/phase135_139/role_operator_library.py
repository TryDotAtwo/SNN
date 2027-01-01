"""RLL1 proper conditional role operator library: reusable local
functions, public causal dispatch, composable stochastic latent DAG.

Source-only, no data/run. Existing RLC1 remains unchanged. Current
binary role adapter realizes arbitrary finite conditional functions
on finite actual arguments; learned variable-length Scan adds
dynamic local latent gates. Direct exact code is general fallback.
"""
from dataclasses import dataclass,replace
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
from causal_native_package import u,blob,Reader as Code,finish,index,NAT,BYTES,BOOL,Q
from predictive_state_operations import Refused
from pst_memory_bridge import Guard,Transaction,Schema,Signature,Opt,option,EVENT_TYPES,event_args,ARG,WHEN
from pst_structured_memory_model import INVALID,boundary,guard_wire,guard_read,KeySpec
from role_binder_program import type_wire,type_read,value_wire,value_read
from dynamic_edit_compiler import ABSENT
from role_old_law import old_definition
from latent_role_program import (Op,Role,Writer,Selector,Fold,Provider,Posterior,Limits,Component,
    signed,unsign,read_flag,exact,role_sign,mean_interval,prod,key_extent)
from conditional_affine_support import (Arena,Hull,Basis,bits,sign,hull,safe_hull,full_hull,from_op,
    direct_support,compress,support_rows)

def mask_wire(x):
    if type(x)is not int or x<0:raise ValueError("actual nonnegative parity mask")
    A=tuple(bits(x));p=b"\0"+u(x);q=b"\1"+u(len(A))+b"".join(map(u,A));return min((p,q),key=lambda z:(len(z),z))
def mask_read(R,n):
    tag=R.raw(1)[0]
    if tag==0:x=R.uint()
    elif tag==1:
        A=tuple(R.uint()for _ in range(R.uint()))
        if A!=tuple(sorted(set(A)))or any(i>=n for i in A):raise ValueError("actual parity mask indices")
        x=sum(1<<i for i in A)
    else:raise ValueError("actual parity mask tag")
    if x.bit_length()>n:raise ValueError("actual parity mask width")
    return x

@dataclass(frozen=True)
class Function:
    n:int
    tag:int # 0 existing Op, 1 numeric ADD, 2 sign x parity-coordinate ADD
    body:object
    def __post_init__(self):
        if type(self.n)is not int or self.n<0 or type(self.tag)is not int or self.tag not in(0,1,2):raise ValueError("actual conditional function shape")
        if self.tag==0:
            if not isinstance(self.body,Op)or self.body.n!=self.n:raise ValueError("actual direct conditional function")
        elif self.tag==1:
            if type(self.body)is not int or self.body<0:raise ValueError("actual ADD root")
        else:
            a,D,r=self.body;D=tuple(D)
            if type(a)is not int or a<0 or a.bit_length()>self.n or any(type(x)is not int or x<1 or x.bit_length()>self.n for x in D)or len(Basis(D).D)!=len(D)or type(r)is not int or r<0:
                raise ValueError("actual independent parity coordinate function")
            object.__setattr__(self,"body",(a,D,r))
    def wire(self):
        if self.tag==0:return b"\0"+blob(self.body.wire())
        if self.tag==1:return b"\1"+u(self.n)+u(self.body)
        a,D,r=self.body;return b"\2"+u(self.n)+blob(mask_wire(a))+u(len(D))+b"".join(blob(mask_wire(x))for x in D)+u(r)
    @classmethod
    def read(cls,w):
        R=Code(w);t=R.raw(1)[0]
        if t==0:
            op=Op.read(R.blob());X=cls(op.n,0,op)
        elif t==1:X=cls(R.uint(),1,R.uint())
        elif t==2:
            n=R.uint()
            def m():
                Q=Code(R.blob());x=mask_read(Q,n);finish(Q,mask_wire(x));return x
            a=m();D=tuple(m()for _ in range(R.uint()));X=cls(n,2,(a,D,R.uint()))
        else:raise ValueError("actual conditional function representation")
        finish(R,X.wire());return X

class FunctionBank:
    """One actual shared numeric ADD node dictionary + direct/general
    conditional definitions. Leaves permit deterministic +/-1 for
    INTERNAL stochastic gates; final emitted gate must be strict."""
    def __init__(self,nodes,functions):
        self.nodes=tuple(tuple(r)for r in nodes);self.functions=tuple(functions)
        if not self.functions or any(not isinstance(x,Function)for x in self.functions)or len(set(self.nodes))!=len(self.nodes):raise ValueError("actual shared conditional bank")
        top=[];maxvar=[];kappa=[]
        for i,A in enumerate(self.nodes):
            if A[0]==0 and len(A)==2:
                x=exact(A[1])
                if not -1<=x<=1:raise ValueError("actual proper numeric conditional terminal")
                top.append(None);maxvar.append(-1);kappa.append(abs(x))
            elif A[0]==1 and len(A)==4:
                _,v,a,b=A
                if type(v)is not int or v<0 or any(type(j)is not int or not 0<=j<i for j in(a,b))or a==b or any(top[j]is not None and top[j]<=v for j in(a,b)):raise ValueError("actual ordered reduced ADD bank")
                top.append(v);maxvar.append(max(v,maxvar[a],maxvar[b]));kappa.append(max(kappa[a],kappa[b]))
            else:raise ValueError("actual ADD bank record")
        self.kappa=[];live=set()
        for f in self.functions:
            if f.tag==0:self.kappa.append(f.body.kappa);continue
            r=f.body if f.tag==1 else f.body[2];n=f.n if f.tag==1 else len(f.body[1]);index(r,len(self.nodes))
            if maxvar[r]>=n:raise ValueError("actual conditional function local scope")
            self.kappa.append(kappa[r]);Q=[r]
            while Q:
                j=Q.pop()
                if j in live:continue
                live.add(j);A=self.nodes[j]
                if A[0]:Q.extend(A[2:])
        if len(live)!=len(self.nodes):raise ValueError("actual no unused ADD dictionary record")
        self.kappa=tuple(self.kappa)
    def eval(self,i,A):
        f=self.functions[index(i,len(self.functions))];A=tuple(A)
        if len(A)!=f.n or any(v not in(-1,1)for v in A):raise ValueError("actual conditional argument signs")
        if f.tag==0:return f.body.eval(A)
        x=sum((v==-1)<<j for j,v in enumerate(A));scale=1
        if f.tag==2:
            a,D,r=f.body;scale=sign(a&x);x=sum(((v&x).bit_count()&1)<<j for j,v in enumerate(D))
        else:r=f.body
        while self.nodes[r][0]:
            _,v,l,h=self.nodes[r];r=h if x>>v&1 else l
        return self.nodes[r][1]*scale
    def import_root(self,A,r):
        D={}
        def go(i):
            if i in D:return D[i]
            X=self.nodes[i];z=A.leaf(X[1])if not X[0]else A.node(X[1],go(X[2]),go(X[3]));D[i]=z;return z
        return go(r)
    def support(self,i,A):
        f=self.functions[index(i,len(self.functions))]
        if f.tag==0:
            z=direct_support(f.body)
            if z is not None:return z
            try:r=from_op(A,f.body);return hull(A,r,f.n)
            except (Refused,MemoryError,RecursionError):return full_hull(f.n)
        if f.tag==1:
            try:return hull(A,self.import_root(A,f.body),f.n)
            except (Refused,MemoryError,RecursionError):return full_hull(f.n)
        a,D,r=f.body
        try:H=hull(A,self.import_root(A,r),len(D))
        except (Refused,MemoryError,RecursionError):H=full_hull(len(D))
        if H.anchor is None:return Hull(f.n,None,(),(),H.exact)
        def maprow(x):
            z=0
            for j in bits(x):z^=D[j]
            return z
        return Hull(f.n,a^maprow(H.anchor),tuple(maprow(x)for x in H.directions),(),H.exact)
    def wire(self):
        N=u(len(self.nodes))
        for X in self.nodes:
            if not X[0]:
                a=F(X[1]);N+=b"\0"+signed(a.numerator)+u(a.denominator)
            else:N+=b"\1"+b"".join(map(u,X[1:]))
        return N+u(len(self.functions))+b"".join(blob(x.wire())for x in self.functions)
    @classmethod
    def read(cls,w):
        R=Code(w);N=[]
        for _ in range(R.uint()):
            t=R.raw(1)[0]
            if t==0:N.append((0,F(unsign(R.uint()),R.uint())))
            elif t==1:N.append((1,R.uint(),R.uint(),R.uint()))
            else:raise ValueError("actual ADD node code")
        F0=tuple(Function.read(R.blob())for _ in range(R.uint()));X=cls(N,F0);finish(R,X.wire());return X

def compact_bank(A,functions):
    """Share actual reachable numeric nodes across ALL definitions;
    actual full code, not rank or node count proxy."""
    F0=tuple(functions);live=set()
    for f in F0:
        if f.tag!=0:live.update(A.validate_scope(f.body if f.tag==1 else f.body[2],f.n if f.tag==1 else len(f.body[1])))
    order=tuple(sorted(live));D={j:i for i,j in enumerate(order)};N=[]
    for j in order:
        X=A.N[j]
        if not X[0]:
            if any(i!=0 for i,v in X[1]):raise ValueError("actual numeric function completion required")
            N.append((0,F(0)if not X[1]else X[1][0][1]))
        else:N.append((1,X[1],D[X[2]],D[X[3]]))
    Q=[]
    for f in F0:
        if f.tag==0:Q.append(f)
        elif f.tag==1:Q.append(Function(f.n,1,D[f.body]))
        else:a,L,r=f.body;Q.append(Function(f.n,2,(a,L,D[r])))
    return FunctionBank(N,Q)

def select_bank(ops,A,W=None):
    """Actual same-law representation menu from observed learned
    direct functions, optional ADD/parity quotient. Full joint
    physical bank compared, not greedy per-definition rank. If
    resource cap refuses, retain direct baseline and report partial.
    """
    O=tuple(ops);base=tuple(Function(x.n,0,x)for x in O);best=FunctionBank((),base);fee=len(best.wire());menu=[]
    complete=True;visited=0
    for op,f in zip(O,base):
        D=[f]
        try:
            r=from_op(A,op);D.append(Function(op.n,1,r));H=hull(A,r,op.n)
            if H.anchor is not None and H.rank<op.n:
                z=compress(A,r,H);D.append(Function(op.n,2,(H.anchor,H.directions,z)))
        except (Refused,MemoryError,RecursionError):complete=False
        menu.append(tuple(D))
    try:
        for Q in product(*menu):
            if W is not None:W.charge(1,len(A.N),"actual shared function bank representation offer")
            B=compact_bank(A,Q);w=B.wire();visited+=1
            if (len(w),w)<(fee,best.wire()):best=B;fee=len(w)
    except (Refused,MemoryError,RecursionError):complete=False
    return best,dict(complete=complete,visited=visited,actual_bank_bytes=fee,scope="actual offered exact direct/ADD/parity representation menu")

@dataclass(frozen=True)
class Ref:
    kind:int # 0 selector aggregate, 1 earlier local, 2 literal sign
    index:int
    def __post_init__(self):
        if type(self.kind)is not int or self.kind not in(0,1,2)or type(self.index)is not int or self.index<0 or self.kind==2 and self.index>1:raise ValueError("actual typed sign reference")
    def wire(self):return bytes((self.kind,))+u(self.index)
    @classmethod
    def read(cls,R):return cls(R.raw(1)[0],R.uint())
@dataclass(frozen=True)
class New:
    op:int
    args:tuple
    def __post_init__(self):
        A=tuple(self.args)
        if type(self.op)is not int or self.op<0 or any(not isinstance(x,Ref)for x in A):raise ValueError("actual conditional gate")
        object.__setattr__(self,"args",A)
    def wire(self):return b"\0"+u(self.op)+u(len(self.args))+b"".join(x.wire()for x in self.args)
@dataclass(frozen=True)
class Scan:
    op:int
    seed:Ref
    bundle:int
    def __post_init__(self):
        if type(self.op)is not int or self.op<0 or not isinstance(self.seed,Ref)or type(self.bundle)is not int or self.bundle<0:raise ValueError("actual variable-length conditional fold")
    def wire(self):return b"\1"+u(self.op)+self.seed.wire()+u(self.bundle)
@dataclass(frozen=True)
class Program:
    nargs:int
    body:tuple
    def __post_init__(self):
        A=tuple(self.body)
        if type(self.nargs)is not int or self.nargs<0 or not A or not isinstance(A[-1],New)or any(not isinstance(x,(New,Scan))for x in A):raise ValueError("actual fresh emitted final gate")
        for i,x in enumerate(A):
            R=x.args if isinstance(x,New)else(x.seed,)
            if any(r.kind==0 and r.index>=self.nargs or r.kind==1 and r.index>=i for r in R)or isinstance(x,Scan)and x.bundle>=self.nargs:raise ValueError("actual prior local or bound argument reference")
        object.__setattr__(self,"body",A)
    def validate(self,B):
        for x in self.body:
            f=B.functions[index(x.op,len(B.functions))]
            if f.n!=(len(x.args)if isinstance(x,New)else 2):raise ValueError("actual conditional program arity")
        if B.kappa[self.body[-1].op]>=1:raise ValueError("actual positive old reserve on fresh emitted gate")
    def wire(self):return u(self.nargs)+u(len(self.body))+b"".join(x.wire()for x in self.body)
    @classmethod
    def read(cls,w):
        R=Code(w);n=R.uint();A=[]
        for _ in range(R.uint()):
            t=R.raw(1)[0];op=R.uint()
            if t==0:A.append(New(op,tuple(Ref.read(R)for _ in range(R.uint()))))
            elif t==1:A.append(Scan(op,Ref.read(R),R.uint()))
            else:raise ValueError("actual program instruction")
        X=cls(n,tuple(A));finish(R,X.wire());return X
@dataclass(frozen=True)
class Binding:
    program:int
    selectors:tuple
    def __post_init__(self):
        A=tuple(self.selectors)
        if type(self.program)is not int or self.program<0 or any(not isinstance(x,Selector)for x in A):raise ValueError("actual causal program binding")
        object.__setattr__(self,"selectors",A)
    def wire(self):return u(self.program)+u(len(self.selectors))+b"".join(x.wire()for x in self.selectors)
    @classmethod
    def read(cls,w):
        R=Code(w);X=cls(R.uint(),tuple(Selector.read(R)for _ in range(R.uint())));finish(R,X.wire());return X

def context_ops():
    S=[];P=[]
    def add(inp,out,f):
        S.append(Signature(tuple(inp),out));P.append(lambda a,p:f(*a))
    ON=option(NAT);OB=option(BYTES)
    # Total typed operations on actual public values; no linguistic
    # labels or hidden target. IDs fixed by this codec version.
    add((BYTES,),NAT,len)
    add((BYTES,NAT),BYTES,lambda w,n:w[:n])
    add((BYTES,NAT),BYTES,lambda w,n:w[-n:]if n else b"")
    add((BYTES,NAT),ON,lambda w,n:Opt(True,w[n])if n<len(w)else Opt(False))
    add((BYTES,BYTES),BYTES,lambda a,b:a+b)
    add((BYTES,BYTES),BOOL,lambda a,b:b in a)
    add((NAT,NAT),BOOL,lambda a,b:a<b)
    add((Q,Q),BOOL,lambda a,b:a<b)
    add((NAT,NAT),NAT,lambda a,b:a+b)
    add((NAT,NAT),NAT,lambda a,b:max(0,a-b))
    add((BOOL,),BOOL,lambda a:not a)
    add((BOOL,BOOL),BOOL,lambda a,b:a and b)
    add((BOOL,BOOL),BOOL,lambda a,b:a or b)
    for t in (NAT,BYTES,BOOL,Q,ON,OB):
        add((t,t),BOOL,lambda a,b:a==b)
        add((BOOL,t,t),t,lambda c,a,b:a if c else b)
        if t in(ON,OB):
            add((t,),BOOL,lambda a:a.present)
            add((t,t[1]),t[1],lambda a,b:a.value if a.present else b)
    return tuple(S),tuple(P)
CTX_S,CTX_P=context_ops()
def reads_arg(tx,k):return any(x.tag==ARG and x.args==(k,)or x.tag==WHEN and reads_arg(x.child,k)for x in tx.I)

class PureAccess:
    def __init__(self,L):self.L=L
    def charge(self,n):self.L.work(n,0,"actual public typed context instruction")
    def __call__(self,k):raise ValueError("pure public context has no implicit state read")

@dataclass(frozen=True)
class Context:
    """Actual pure causal MTX predicate. Inputs: existing EVENT_TYPES,
    current capture, previous Option capture, bounded actual prefix
    suffix, and explicit prior key handle-count probes. Learned
    constants, operations, suffix extent physically coded.
    """
    suffix:int
    atoms:tuple
    probes:tuple
    tx:Transaction
    def __post_init__(self):
        A=tuple(self.atoms);P=tuple(self.probes)
        if type(self.suffix)is not int or self.suffix<0 or any(not isinstance(x,Selector)or x.fold is not None for x in P)or not isinstance(self.tx,Transaction):raise ValueError("actual pure causal context")
        T=tuple(t for t,v in A);E=Schema(EVENT_TYPES+(BYTES,option(BYTES),BYTES)+(NAT,)*len(P),T,(),(),CTX_S)
        if any(E.check(t,v)!=v for t,v in A)or self.tx.validate(E,True)!=(BOOL,):raise ValueError("actual total typed context predicate")
        for t,v in A:type_wire(t);value_wire(t,v)
        object.__setattr__(self,"atoms",A);object.__setattr__(self,"probes",P);object.__setattr__(self,"E",E)
        object.__setattr__(self,"needs_current",reads_arg(self.tx,len(EVENT_TYPES))or any(q.key.content and not q.previous for q in P))
        object.__setattr__(self,"needs_previous",reads_arg(self.tx,len(EVENT_TYPES)+1)or any(q.key.content and q.previous for q in P))
    def eval(self,w,prev,suffix,event,store,L):
        A=[]
        for q in self.probes:
            k=q.key.key(prev if q.previous else w,event);A.append(len(store[q.namespace].get(k,())))
        used=min(len(suffix),self.suffix)
        if used>L.capture_bytes:raise Refused("actual public context temporary byte cap")
        V=event_args(event)+(w,Opt(False)if prev is None else Opt(True,prev),suffix[-self.suffix:]if self.suffix else b"")+tuple(A)
        def param(k):
            if k[0]=="atom":return self.atoms[k[1]][1]
            i=k[1]
            def apply(args,p):
                nonlocal used
                # Exact size before actual byte-producing operations.
                n=min(len(args[0]),args[1])if i in(1,2)else len(args[0])+len(args[1])if i==4 else 0
                if used+n>L.capture_bytes:raise Refused("actual context byte construction cap")
                used+=n;L.work(1+n,used,"actual typed context value construction")
                z=CTX_P[i](args,p)
                if type(z)is int and z.bit_length()>L.bits:raise Refused("actual context integer limb cap")
                if isinstance(z,F):L.checked(z)
                return z
            return apply
        (z,)=self.tx.run(self.E,V,PureAccess(L),param,ABSENT,True);return z
    def wire(self):
        return u(self.suffix)+u(len(self.atoms))+b"".join(type_wire(t)+value_wire(t,v)for t,v in self.atoms)+u(len(self.probes))+b"".join(q.wire()for q in self.probes)+blob(self.tx.wire())
    @classmethod
    def read(cls,w):
        R=Code(w);n=R.uint();A=[]
        for _ in range(R.uint()):
            t=type_read(R);A.append((t,value_read(t,R)))
        P=tuple(Selector.read(R)for _ in range(R.uint()));X=cls(n,tuple(A),P,Transaction.read(R.blob()));finish(R,X.wire());return X

def predicate_wire(p):
    if isinstance(p,Guard):return b"\0"+blob(p.wire())
    if isinstance(p,Context):return b"\1"+blob(p.wire())
    raise ValueError("actual public predicate")
def predicate_read(R):
    t=R.raw(1)[0]
    if t==0:return Guard.read(R.blob())
    if t==1:return Context.read(R.blob())
    raise ValueError("actual public predicate")
def binding_wire(b):return b"\0"if b is None else b"\1"+blob(b.wire())
def binding_read(R):return Binding.read(R.blob())if read_flag(R)else None

@dataclass(frozen=True)
class Policy:
    default:object=None
    rules:tuple=()
    def __post_init__(self):
        A=tuple(tuple(x)for x in self.rules)
        if self.default is not None and not isinstance(self.default,Binding)or any(len(x)!=2 or not isinstance(x[0],(Guard,Context))or x[1]is not None and not isinstance(x[1],Binding)for x in A):raise ValueError("actual public call policy")
        object.__setattr__(self,"rules",A)
    def bindings(self):return tuple(x for x in(self.default,*(b for p,b in self.rules))if x is not None)
    def choose(self,w,prev,suffix,e,store,L):
        for p,b in self.rules:
            L.work(1,0,"actual public conditional call dispatch")
            if p.matches(e)if isinstance(p,Guard)else p.eval(w,prev,suffix,e,store,L):return b
        return self.default
    def wire(self):return binding_wire(self.default)+u(len(self.rules))+b"".join(predicate_wire(p)+binding_wire(b)for p,b in self.rules)
    @classmethod
    def read(cls,w):
        R=Code(w);d=binding_read(R);A=tuple((predicate_read(R),binding_read(R))for _ in range(R.uint()));X=cls(d,A);finish(R,X.wire());return X


@dataclass(frozen=True)
class SuffixPolicy:
    """Actual longest-public-suffix dispatch, independent role clock.
    Terminal rule means WHOLE prefix exactly that suffix (BOS
    distinction), not any longer prefix with same tail. Shared
    binding dictionary and min actual direct/front-coded layout."""
    default:object=None
    rules:tuple=() # (nonempty causal suffix bytes, Binding|None)
    terminal_rules:tuple=() # exact entire prefix, including empty
    def __post_init__(self):
        A=tuple(sorted(self.rules,key=lambda z:z[0][::-1]));B=tuple(sorted(self.terminal_rules,key=lambda z:z[0][::-1]))
        if self.default is not None and not isinstance(self.default,Binding)or len({w for w,b in A})!=len(A)or len({w for w,b in B})!=len(B)or any(type(w)is not bytes or not w for w,b in A)or any(type(w)is not bytes or b is not None and not isinstance(b,Binding)for w,b in (*A,*B)):raise ValueError("actual suffix dispatch")
        object.__setattr__(self,"rules",A);object.__setattr__(self,"terminal_rules",B)
        object.__setattr__(self,"suffix_extent",max((0,*(len(w)for w,b in A),*(len(w)+1 for w,b in B))))
        T={}
        for flag,Z in ((0,A),(1,B)):
            for w,b in Z:
                p=T
                for c in reversed(w):p=p.setdefault(c,{})
                p[-1 if flag else None]=b
        object.__setattr__(self,"trie",T)
    def bindings(self):return tuple(x for x in(self.default,*(b for w,b in self.rules),*(b for w,b in self.terminal_rules))if x is not None)
    def choose(self,w,prev,suffix,e,store,L):
        p=self.trie;b=p[-1]if not suffix and -1 in p else self.default
        for j,c in enumerate(reversed(suffix),1):
            L.work(1,0,"actual public shared suffix trie")
            if c not in p:break
            p=p[c]
            if None in p:b=p[None]
            if j==len(suffix)and -1 in p:b=p[-1]
        return b
    def wire(self):
        E=tuple(sorted(((w[::-1],f,b)for f,A in ((0,self.rules),(1,self.terminal_rules))for w,b in A),key=lambda z:(z[0],z[1])))
        K=tuple(sorted(set(binding_wire(b)for b in(self.default,*(b for w,f,b in E)))));I={w:i for i,w in enumerate(K)}
        p=u(len(K))+b"".join(blob(w)for w in K)+u(I[binding_wire(self.default)])+u(len(E))
        t=bool(self.terminal_rules);a=bytes((2*int(t),))+p;b=bytes((2*int(t)+1,))+p;last=b""
        for r,f,z in E:
            j=0
            while j<min(len(last),len(r))and last[j]==r[j]:j+=1
            v=(bytes((f,))if t else b"")+u(I[binding_wire(z)])
            a+=blob(r)+v;b+=u(j)+blob(r[j:])+v;last=r
        return min((a,b),key=lambda x:(len(x),x))
    @classmethod
    def read(cls,w):
        R=Code(w);tag=R.raw(1)[0]
        if tag not in(0,1,2,3):raise ValueError("actual suffix policy layout")
        K=[]
        for _ in range(R.uint()):
            Q=Code(R.blob());b=binding_read(Q);finish(Q,binding_wire(b));K.append(b)
        d=K[R.uint()];A=[];B=[];last=b""
        for _ in range(R.uint()):
            if not tag&1:r=R.blob()
            else:
                j=R.uint()
                if j>len(last):raise ValueError("actual shared suffix prefix")
                r=last[:j]+R.blob()
            f=read_flag(R)if tag&2 else False;z=K[R.uint()]
            (B if f else A).append((r[::-1],z));last=r
        X=cls(d,tuple(A),tuple(B));finish(R,X.wire());return X

def policy_wire(p):
    if hasattr(p,"leaf_base_cp"):return b"\2"+p.wire()
    return (b"\0"if isinstance(p,Policy)else b"\1")+p.wire()
def policy_read(w,old=None):
    if w[:1]==b"\0":return Policy.read(w[1:])
    if w[:1]==b"\1":return SuffixPolicy.read(w[1:])
    if w[:1]==b"\2":
        if old is None:raise ValueError("actual old FNG CP required for leaf policy")
        from leaf_role_policy import LeafPolicy
        return LeafPolicy.read(w[1:],old)
    raise ValueError("actual public call policy")
def policy_check_base(P,definition):
    for p in P:
        if hasattr(p,"leaf_base_cp")and p.leaf_base_cp!=definition.base_cp:raise ValueError("actual leaf policy must bind the same old FNG CP")

class LibraryModel:
    def __init__(self,old,bank,programs,roles,policies):
        self.old=old;self.bank=bank;self.programs=tuple(programs);self.roles=tuple(roles);self.policies=tuple(policies)
        if type(old)is not bytes or not isinstance(bank,FunctionBank)or not self.roles or len(self.roles)!=len(self.policies)or len({guard_wire(r.guard)for r in self.roles})!=len(self.roles)or any(not isinstance(r,Role)or r.call is not None for r in self.roles)or any(not isinstance(p,(Policy,SuffixPolicy))for p in self.policies):raise ValueError("actual shared library role bank")
        for P in self.programs:
            if not isinstance(P,Program):raise ValueError("actual conditional program definition")
            P.validate(bank)
        def selector(q):
            index(q.namespace,len(self.roles))
            if self.roles[q.namespace].writer is None:raise ValueError("actual addressable prior role key")
        for p in self.policies:
            for b in p.bindings():
                P=self.programs[index(b.program,len(self.programs))]
                if len(b.selectors)!=P.nargs:raise ValueError("actual bound program arity")
                for q in b.selectors:selector(q)
            for c,b in p.rules:
                if isinstance(c,Context):
                    for q in c.probes:selector(q)
        self.order=tuple(sorted(range(len(self.roles)),key=lambda i:(-len(self.roles[i].guard.pairs)if self.roles[i].guard is not None else 0,guard_wire(self.roles[i].guard))))
        self.base=old_definition(old);policy_check_base(self.policies,self.base)
    def wire(self):
        return b"RLL1"+blob(self.old)+blob(self.bank.wire())+u(len(self.programs))+b"".join(blob(x.wire())for x in self.programs)+u(len(self.roles))+b"".join(blob(r.wire())+blob(policy_wire(p))for r,p in zip(self.roles,self.policies))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"RLL1":raise ValueError("actual conditional library CP")
        old=R.blob();B=FunctionBank.read(R.blob());P=tuple(Program.read(R.blob())for _ in range(R.uint()));A=[];Q=[]
        for _ in range(R.uint()):A.append(Role.read(R.blob()));Q.append(policy_read(R.blob(),old))
        X=cls(old,B,P,A,Q);finish(R,X.wire());return X
    @property
    def payload_bytes(self):
        return 4+len(u(len(self.old)))+len(blob(self.bank.wire()))+len(u(len(self.programs)))+sum(len(blob(p.wire()))for p in self.programs)+len(u(len(self.roles)))+sum(len(blob(r.wire()))+len(blob(policy_wire(p)))for r,p in zip(self.roles,self.policies))
    def reader(self,resources,limits,gate_cap,ref_cap):
        return Online(self,resources,limits,gate_cap,ref_cap)

def promote(M):
    """Exact neutral representational lift of an existing RLC1 CP.
    No new law or gain. Direct original CP remains available."""
    if not M.ops:raise Refused("empty neutral RLC bank: actual bare old fallback")
    bank=FunctionBank((),tuple(Function(x.n,0,x)for x in M.ops))
    P=[];D={};A=[];Q=[]
    for r in M.roles:
        A.append(replace(r,call=None));c=r.call;b=None
        if c is not None:
            K=(c.op,len(c.selectors))
            if K not in D:
                D[K]=len(P);P.append(Program(K[1],(New(K[0],tuple(Ref(0,i)for i in range(K[1]))),)))
            b=Binding(D[K],c.selectors)
        Q.append(Policy(b))
    return LibraryModel(M.old,bank,P,A,Q)

@dataclass(frozen=True)
class Plan:
    role:int
    key:object
    binding:object
    args:object

class LibraryProvider(Provider):
    """Same observed role clock/writer as RLC1, independent causal
    dispatch over the actual view. All possible policy reads are
    included in content/suffix resource preparation."""
    def __init__(self,M,L):
        self.M=M;self.L=L;C=[];P=[];K=0
        for r,p in zip(M.roles,M.policies):
            A=tuple(q for b in p.bindings()for q in b.selectors);B=tuple(c for c,z in p.rules if isinstance(c,Context))
            C.append((r.writer is not None and r.writer.key.content)or any(q.key.content for q in A)or any(c.needs_current or c.needs_previous for c in B))
            P.append((r.writer is not None and r.writer.previous and r.writer.key.content)or any(q.previous and q.key.content for q in A)or any(c.needs_previous for c in B))
            K=max((K,getattr(p,"suffix_extent",0),*(c.suffix for c in B)))
        self.content=tuple(C);self.prev_content=tuple(P);self.suffix_cap=K;self.reset()
    def reset(self):
        super().reset();self.suffix=b""
    def after(self,y,e):
        index(y,256)
        if self.pending is not None:raise ValueError("actual logical role not committed")
        self.time+=1
        if self.suffix_cap:
            n=min(self.suffix_cap,len(self.suffix)+1);self.L.capture(self,2*n+1)
            self.previous_bytes+=n-len(self.suffix);self.suffix=(self.suffix+bytes((y,)))[-self.suffix_cap:]
        if any(self.content):self.L.capture(self,1);self.tape.append(y)
        win=None
        for i in self.M.order:
            R=self.M.roles[i];self.L.work(1+(0 if R.guard is None else len(R.guard.pairs)),0,"actual public library role guard")
            if not boundary(R.guard,e):continue
            if self.content[i]:
                j=self.start[i]-self.base;self.L.capture(self,2*(len(self.tape)-j)+(0 if win is None else key_extent(win.key)))
                w=bytes(memoryview(self.tape)[j:])
            else:w=b"\0"
            p=self.prev[i];v=w if self.prev_content[i]else b"\0";self.prev[i]=v;self.start[i]=self.time
            self.previous_bytes+=len(v)-(0 if p is None else len(p))
            if win is not None:continue
            wr=R.writer;k=INVALID if wr is None else wr.key.key(p if wr.previous else w,e)
            b=self.M.policies[i].choose(w,p,self.suffix,e,self.store,self.L);A=None
            if b is not None:
                B=[]
                for q in b.selectors:
                    a=q.key.key(p if q.previous else w,e);z=self.store[q.namespace].get(a,())
                    if not z:break
                    B.append(z if q.all_handles else z[-1:])
                if len(B)==len(b.selectors):A=tuple(B)
            win=Plan(i,k,b,A)
        if any(self.content):
            start=min(self.start[i]for i,x in enumerate(self.content)if x);n=start-self.base
            if n:del self.tape[:n];self.base=start
        self.pending=win;self.L.check_provider(self,0 if win is None else key_extent(win.key))

@dataclass(frozen=True)
class Input:
    ids:tuple
    fold:object=None
    polarity:int=1
    def value(self,s):
        A=(s(i)for i in self.ids)
        return self.polarity*(prod(A)if self.fold is None else self.fold.eval(A))
@dataclass(frozen=True)
class ActualOp:
    bank:FunctionBank
    index:int
    @property
    def kappa(self):return self.bank.kappa[self.index]
    def eval(self,A):return self.bank.eval(self.index,A)
    @property
    def cost_proxy(self):
        f=self.bank.functions[self.index]
        return 1+f.n+(len(f.body.data)if f.tag==0 else len(self.bank.nodes))
@dataclass(frozen=True)
class GateVariable:
    id:int
    op:object
    args:tuple
    def parents(self):return tuple(sorted(set(v for a in self.args for v in a.ids)))
    @property
    def bundles(self):return tuple(a.ids for a in self.args)
    def value(self,s):
        if self.op is None:return F(0)
        return self.op.eval(tuple(a.value(s)for a in self.args))
    def generators(self,A,cache=None):
        """Certified actual factor support span. Nonlinear Fold
        uses conservative full actual parent span unless an exact
        finite composition is separately compiled; never assumes
        parity for an arbitrary fold."""
        if self.op is None or not self.op.kappa:return ()
        if any(a.fold is not None for a in self.args):
            return ((self.id,),*((v,)for v in self.parents()))
        i=self.op.index
        if cache is not None and i in cache:H=cache[i]
        else:
            H=self.op.bank.support(i,A)
            if cache is not None:cache[i]=H
        return support_rows(H,self.id,self.bundles)

@dataclass(frozen=True)
class GateUse:
    V:GateVariable
    target:bool
    drop_after:tuple

def compile_call(M,P,handles,start,L,gate_cap,ref_cap):
    """Actual fresh internal variables and final target. Ref reuse
    shares SAME latent draw. Scan iterates actual chronological
    handles, internal accumulator overwritten only after next use.
    Caps derive from caller's resource contract; refusal not absent."""
    if type(gate_cap)is not int or gate_cap<1 or type(ref_cap)is not int or ref_cap<1:raise ValueError("actual finite conditional call contract")
    if P.binding is None or P.args is None:
        yield GateUse(GateVariable(start,None,()),True,());return
    b=P.binding;T=M.programs[b.program]
    nrefs=sum(map(len,P.args))
    if nrefs>ref_cap:raise Refused("actual variable-arity source handle refs")
    L.work(nrefs,nrefs,"actual public conditional call binding")
    B=tuple(Input(tuple(handles[v]for v in a),q.fold)for q,a in zip(b.selectors,P.args))
    X=[];live=set();count=0;current=start
    def val(r):
        if r.kind==0:return B[r.index]
        if r.kind==1:return X[r.index]
        return Input((),None,-1 if r.index else 1)
    def new(op,args):
        nonlocal count,current
        count+=1
        if count>gate_cap or nrefs+sum(len(a.ids)for a in args)+len(live)>ref_cap:raise Refused("actual conditional gate/reference cap")
        L.work(1+sum(len(a.ids)for a in args),nrefs+len(live),"actual local latent gate")
        V=GateVariable(current,ActualOp(M.bank,op),tuple(args));current+=1;return V
    for j,z in enumerate(T.body):
        if isinstance(z,New):
            V=new(z.op,tuple(map(val,z.args)));target=j==len(T.body)-1
            if target:
                yield GateUse(V,True,tuple(sorted(live)));return
            live.add(V.id);X.append(Input((V.id,)));yield GateUse(V,False,())
        else:
            a=val(z.seed);old=None
            # Scan consumes individual underlying handle values,
            # not the selector's aggregate Fold.
            for h in B[z.bundle].ids:
                V=new(z.op,(a,Input((h,))));dead=()if old is None else(old,)
                if old is not None:live.remove(old)
                live.add(V.id);old=V.id;a=Input((V.id,))
                yield GateUse(V,False,dead)
            X.append(a)
    raise AssertionError("actual mandatory fresh target")

class LibraryPosterior(Posterior):
    def _value(self,V,j,I):
        if V.op is None or not V.op.kappa:return F(0)
        self.L.work(sum(len(a.ids)for a in V.args)+V.op.cost_proxy,self.cells,"actual complete conditional function")
        return self.L.checked(V.value(lambda v:-1 if j>>I[v]&1 else 1))
    def clone(self):
        X=LibraryPosterior(self.L);X.C=self.C.copy();X.owner=self.owner.copy();X.cells=self.cells
        self.L.work(len(X.owner)+len(X.C),X.cells+len(X.owner),"actual transient conditional observer clone")
        return X

@dataclass(frozen=True)
class Logical:
    id:int
    role:int

class Online:
    def __init__(self,M,resources,L,gate_cap,ref_cap):
        self.M=M;self.L=L;self.gate_cap=gate_cap;self.ref_cap=ref_cap
        self.old=M.base.reader(resources)
        if not self.old.exact:
            self.old.close();raise Refused("actual exact conditional reference needs exact old pair law")
        self.P=LibraryProvider(M,L);self.reset()
    def reset(self):
        self.old.reset();self.P.reset();self.Q=LibraryPosterior(self.L);self.handles={};self.next_latent=0;self.failed=False
    def check(self):
        if self.failed:raise RuntimeError("conditional observer invalid after refusal, reset/replay")
    def prepare(self):
        p=self.P.pending
        if p is None:return None
        Q=self.Q.clone()
        for g in compile_call(self.M,p,self.handles,self.next_latent,self.L,self.gate_cap,self.ref_cap):
            if g.target:return Q,g
            if Q.step(g.V,(F(1),F(1)))!=1:raise AssertionError("actual unobserved proper internal gate")
            Q.drop(g.drop_after)
        raise AssertionError("actual complete conditional target")
    def law(self):
        self.check();B=tuple(a for a,b in self.old.weights());p=self.P.pending
        if p is None:return B
        Q,g=self.prepare();R=self.M.roles[p.role];a,b=R.pair;L=self.L
        d=L.mul(R.strength,min(B[a],B[b]));x=L.mul(d,Q.mean(g.V));D=list(B);D[a]=L.add(D[a],x);D[b]=L.add(D[b],-x)
        return tuple(D)
    def greedy(self):
        B=self.law();return min(range(256),key=lambda i:(-B[i],i))
    def observe(self,y):
        self.check();index(y,256);p=self.P.pending;e=self.old.event(y);L=self.L
        try:
            if p is None:
                a,b=self.old.observe(y)
                if a!=b:raise AssertionError("actual exact old target")
                self.P.after(y,e);return a
            Q,g=self.prepare();R=self.M.roles[p.role];m=F(0)
            if role_sign(R,y):
                a,b=R.pair;m,h=mean_interval(R,y,self.old.p(a),self.old.p(b))
                if m!=h:raise AssertionError("actual exact old neutral pair")
            r=Q.step(g.V,(L.add(1,m),L.add(1,-m)));Q.drop(g.drop_after)
            if r<=0:raise AssertionError("actual fresh target positive reserve")
            a,b=self.old.observe(y)
            if a!=b:raise AssertionError("actual exact old target")
            j=self.P.next_id;dead=self.P.commit(Logical(j,p.role));self.handles[j]=g.V.id
            Q.drop(self.handles.pop(v)for v in dead);self.next_latent=g.V.id+1
            self.P.after(y,e);self.Q=Q;z=L.mul(a,r)
            if not 0<z<=1:raise AssertionError("actual proper conditional target")
            return z
        except BaseException:self.failed=True;raise
    def close(self):self.old.close()

@dataclass(frozen=True)
class SourceGate:
    doc:int
    pos:int
    V:GateVariable
    role:object # None unobserved internal gate
    byte:object
    sign:int
    drop_after:tuple
def source_gates(M,S,L,gate_cap,ref_cap):
    """Actual complete source logical/latent graph with no supplied
    answer segmentation. Unobserved internal unary exactly fair.
    Logical writer and latent IDs separated; same public provider."""
    if M.old!=S.old_cp:raise ValueError("actual same source old CP")
    P=LibraryProvider(M,L);events=0
    for d,Z in enumerate(S.raw):
        P.reset();handles={};n=0
        for k,y in enumerate(Z):
            t=S.O[d]+k;p=P.pending
            if p is not None:
                for g in compile_call(M,p,handles,n,L,gate_cap,ref_cap):
                    if not g.target:yield SourceGate(d,t,g.V,None,None,0,g.drop_after);continue
                    R=M.roles[p.role];j=P.next_id;dead=P.commit(Logical(j,p.role));handles[j]=g.V.id
                    drop=g.drop_after+tuple(handles.pop(v)for v in dead);n=g.V.id+1
                    yield SourceGate(d,t,g.V,p.role,y,role_sign(R,y),drop)
            P.after(y,S.event(t));events+=1;L.work(1,0,"actual complete conditional public source")
    if events!=S.N:raise AssertionError("actual complete source bytes")

def fixed_partition(gates,means,L,side=0):
    """Exact positive factor partition on complete source gate stream.
    Internal draws unobserved, actual target means independent neutral
    emission factors. Means producer must explicitly certify any
    omitted nonzero observation; missing is never implicitly zero.
    """
    if side not in(-1,0,1):raise ValueError("actual directed factor side")
    Q=None;d=-1
    for r in gates:
        if r.doc!=d:Q=LibraryPosterior(L);d=r.doc
        lo,hi=(F(0),F(0))if not r.sign else means(r)
        lo,hi=map(L.checked,(lo,hi))
        if not -1<=lo<=hi<=1 or side==0 and lo!=hi or r.sign>0 and lo<0 or r.sign<0 and hi>0:raise ValueError("actual directed conditional neutral mean")
        a,b=(lo,hi)if side<0 else(hi,lo)if side>0 else(lo,lo)
        z=Q.step(r.V,(L.add(1,a),L.add(1,-b)));yield z
        if not z:return
        Q.drop(r.drop_after)

def collapse(M):
    """Exact direct RLC1 fallback when the actual selected library
    contains only fixed one-New direct functions and identity input
    wiring. No hidden equivalence for dispatch or internal draws."""
    from latent_role_program import Model as RLC,Call
    if any(f.tag!=0 for f in M.bank.functions):return None
    A=[];O=tuple(f.body for f in M.bank.functions)
    for r,p in zip(M.roles,M.policies):
        if not isinstance(p,Policy)or p.rules:return None
        if p.default is None:A.append(r);continue
        b=p.default;T=M.programs[b.program]
        if len(T.body)!=1 or not isinstance(T.body[0],New):return None
        z=T.body[0]
        if z.args!=tuple(Ref(0,i)for i in range(T.nargs)):return None
        A.append(replace(r,call=Call(z.op,b.selectors)))
    return RLC(M.old,tuple(A),O)

