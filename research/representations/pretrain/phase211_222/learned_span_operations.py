"""Portable typed byte-span operation library, no task-specific ontology.

Finite composition of actual argument spans, learned positional selectors,
literal/concatenation, deterministic finite-state transduction, conditionals,
and shared earlier operation calls. Every invalid selector has an explicit
semantic fallback; resource refusal is NOT a different output.
Unary dispatch is the existing RMP complete-capture transform ABI.
"""
from dataclasses import dataclass
from causal_native_package import u,blob,Reader as Code,finish,index
from joint_latent_parse import Refused

def zig(x):return 2*x if x>=0 else -2*x-1
def unzig(x):return x//2 if not x&1 else -(x//2)-1
def integer(x,nonneg=True):
    if type(x)is not int or nonneg and x<0:raise ValueError("actual integer span parameter")
    return x

def mask_wire(m):
    integer(m)
    if m>=1<<256:raise ValueError("actual byte subset")
    A=tuple(i for i in range(256)if(m>>i)&1)
    a=b"\0"+u(m);b=b"\1"+u(len(A))+bytes(A)
    return min((a,b),key=lambda w:(len(w),w))
def mask_read(R):
    t=R.raw(1)[0]
    if t==0:m=R.uint()
    elif t==1:
        A=tuple(R.raw(R.uint()))
        if A!=tuple(sorted(set(A))):raise ValueError("actual byte subset canonical")
        m=sum(1<<x for x in A)
    else:raise ValueError("actual byte subset tag")
    mask_wire(m);return m

@dataclass(frozen=True)
class Position:
    kind:int # 0 from start,1 from end; 2 literal occurrence; 3 boundary of maximal byte run
    n:int=0 # offset or occurrence (zero-based)
    word:bytes=b""
    reverse:bool=False
    after:bool=False
    offset:int=0
    mask:int=0
    def __post_init__(self):
        integer(self.kind);integer(self.n);integer(self.offset,False);integer(self.mask)
        if self.kind not in(0,1,2,3)or type(self.word)is not bytes or type(self.reverse)is not bool or type(self.after)is not bool:raise ValueError("actual position selector")
        if self.kind in(0,1):
            if self.word or self.reverse or self.after or self.offset or self.mask:raise ValueError("actual fixed endpoint")
        elif self.kind==2:
            if not self.word or self.mask:raise ValueError("actual literal position")
        elif self.n or self.word or self.after or self.mask>=1<<256:raise ValueError("actual byte run position")
    @classmethod
    def start(cls,n=0):return cls(0,n)
    @classmethod
    def end(cls,n=0):return cls(1,n)
    @classmethod
    def find(cls,word,n=0,reverse=False,after=False,offset=0):return cls(2,n,word,reverse,after,offset)
    @classmethod
    def run(cls,mask,reverse=False,offset=0):return cls(3,0,b"",reverse,False,offset,mask)
    def resolve(self,w,L=None):
        n=len(w)
        def charge(k):
            if L is not None:L.charge(k)
        if self.kind==0:x=self.n
        elif self.kind==1:x=n-self.n
        elif self.kind==2:
            # Search all ordered overlapping occurrences. Charge a
            # conservative byte-comparison extent, not wall prediction.
            p=self.word;k=len(p);charge(1+max(0,n-k+1)*k)
            if self.reverse:
                q=n;i=-1
                for _ in range(self.n+1):
                    i=w.rfind(p,0,q)
                    if i<0:return None
                    q=i+k-1
            else:
                q=0;i=-1
                for _ in range(self.n+1):
                    i=w.find(p,q)
                    if i<0:return None
                    q=i+1
            x=i+(k if self.after else 0)+self.offset
        else:
            if self.reverse:
                x=n
                while x and(self.mask>>w[x-1])&1:charge(1);x-=1
            else:
                x=0
                while x<n and(self.mask>>w[x])&1:charge(1);x+=1
            x+=self.offset
        return x if 0<=x<=n else None
    def wire(self):
        if self.kind in(0,1):return bytes((self.kind,))+u(self.n)
        if self.kind==2:return bytes((2+int(self.reverse)+2*int(self.after),))+u(self.n)+blob(self.word)+u(zig(self.offset))
        return bytes((6+int(self.reverse),))+mask_wire(self.mask)+u(zig(self.offset))
    @classmethod
    def read(cls,R):
        k=R.raw(1)[0]
        if k<2:return cls(k,R.uint())
        if k<6:return cls.find_after_read(R,k)
        if k<8:return cls.run(mask_read(R),bool(k&1),unzig(R.uint()))
        raise ValueError("actual position code")
    @classmethod
    def find_after_read(cls,R,k):
        n=R.uint();w=R.blob();z=unzig(R.uint());return cls.find(w,n,bool((k-2)&1),bool((k-2)&2),z)

@dataclass(frozen=True)
class Transition:
    q:int
    emit:object=None # None exactly copy emitted current input byte, bytes literal (may empty)
    def __post_init__(self):
        integer(self.q)
        if self.emit is not None and type(self.emit)is not bytes:raise ValueError("actual finite transducer emission")
    def wire(self):return u(self.q)+(b"\0"if self.emit is None else b"\1"+blob(self.emit))
    @classmethod
    def read(cls,R):
        q=R.uint();t=R.raw(1)[0]
        if t>1:raise ValueError("actual transducer emission tag")
        return cls(q,R.blob()if t else None)
@dataclass(frozen=True)
class Row:
    default:Transition
    overrides:tuple=()
    final:bytes=b""
    def __post_init__(self):
        X=tuple(self.overrides)
        if not isinstance(self.default,Transition)or type(self.final)is not bytes or len({b for b,t in X})!=len(X)or any(type(b)is not int or not 0<=b<256 or not isinstance(t,Transition)for b,t in X):raise ValueError("actual transducer row")
        A=tuple(sorted(((b,t)for b,t in X if t!=self.default),key=lambda z:z[0]))
        object.__setattr__(self,"overrides",A)
    def wire(self):return self.default.wire()+blob(self.final)+u(len(self.overrides))+b"".join(bytes((b,))+t.wire()for b,t in self.overrides)
    @classmethod
    def read(cls,R):
        d=Transition.read(R);f=R.blob();return cls(d,tuple((R.raw(1)[0],Transition.read(R))for _ in range(R.uint())),f)

@dataclass(frozen=True)
class Machine:
    """Any finite deterministic subsequential byte transducer. Initial
    state 0, arbitrary final output. No inferred language labels."""
    rows:tuple
    def __post_init__(self):
        A=tuple(self.rows);n=len(A)
        if not n or any(not isinstance(r,Row)or r.default.q>=n or any(t.q>=n for b,t in r.overrides)for r in A):raise ValueError("actual complete transducer")
        object.__setattr__(self,"rows",A)
    @classmethod
    def byte_map(cls,overrides):
        return cls((Row(Transition(0),tuple((b,Transition(0,w))for b,w in overrides)),))
    def wire(self):return u(len(self.rows))+b"".join(r.wire()for r in self.rows)
    @classmethod
    def read(cls,R):return cls(tuple(Row.read(R)for _ in range(R.uint())))
    def apply(self,w,L=None,max_output=None):
        D=tuple(dict(r.overrides)for r in self.rows);q=0;size=0
        def emit(t,b):return bytes((b,))if t.emit is None else t.emit
        # Exact first pass output length, no guessed expansion factor.
        for b in w:
            if L is not None:L.charge()
            t=D[q].get(b,self.rows[q].default);size+=1 if t.emit is None else len(t.emit);q=t.q
        size+=len(self.rows[q].final)
        if max_output is not None and size>max_output:raise Refused("actual transducer output capacity")
        if L is not None:L.take(2*size)
        try:
            out=bytearray();q=0
            for b in w:
                if L is not None:L.charge()
                t=D[q].get(b,self.rows[q].default);out.extend(emit(t,b));q=t.q
            out.extend(self.rows[q].final);return bytes(out)
        finally:
            if L is not None:L.release(2*size)

@dataclass(frozen=True)
class Expr:
    kind:int
    args:tuple
    # 0 Arg;1 Lit;2 Slice(child,left,right,fallback-child);
    # 3 Cat;4 Machine(child);5 IfEmpty(test,yes,no);6 Call(previous,args).
    def __post_init__(self):
        A=tuple(self.args);k=self.kind;integer(k)
        ok=(k==0 and len(A)==1 and type(A[0])is int and A[0]>=0 or
            k==1 and len(A)==1 and type(A[0])is bytes or
            k==2 and len(A)==3 and isinstance(A[0],Expr)and all(isinstance(x,Position)for x in A[1:])or
            k==3 and all(isinstance(x,Expr)for x in A)or
            k==4 and len(A)==2 and isinstance(A[0],Expr)and isinstance(A[1],Machine)or
            k==5 and len(A)==3 and all(isinstance(x,Expr)for x in A)or
            k==6 and len(A)>=1 and type(A[0])is int and A[0]>=0 and all(isinstance(x,Expr)for x in A[1:]))
        if not ok:raise ValueError("actual span expression")
        object.__setattr__(self,"args",A)
    @classmethod
    def arg(cls,i=0):return cls(0,(i,))
    @classmethod
    def lit(cls,w):return cls(1,(w,))
    @classmethod
    def slice(cls,child,left,right):return cls(2,(child,left,right))
    @classmethod
    def cut(cls,left=0,right=0):return cls.slice(cls.arg(),Position.start(left),Position.end(right))
    @classmethod
    def cat(cls,*args):return cls(3,args)
    @classmethod
    def trans(cls,child,machine):return cls(4,(child,machine))
    @classmethod
    def ifempty(cls,test,yes,no):return cls(5,(test,yes,no))
    @classmethod
    def call(cls,i,*args):return cls(6,(i,*args))
    def cut_params(self):
        A=self.args
        if self.kind==2 and A[0]==Expr.arg() and A[1].kind==0 and A[2].kind==1:return A[1].n,A[2].n
        return None
    def wire(self):
        k=self.kind;A=self.args
        if k==0:return b"\0"if A[0]==0 else b"\1"+u(A[0])
        if k==1:return b"\2"+blob(A[0])
        if k==2:
            a=b"\3"+A[0].wire()+A[1].wire()+A[2].wire();q=self.cut_params()
            return min((a,b"\x08"+u(q[0])+u(q[1])),key=lambda w:(len(w),w))if q is not None else a
        if k==3:return b"\4"+u(len(A))+b"".join(x.wire()for x in A)
        if k==4:return b"\5"+A[0].wire()+A[1].wire()
        if k==5:return b"\6"+b"".join(x.wire()for x in A)
        return b"\7"+u(A[0])+u(len(A)-1)+b"".join(x.wire()for x in A[1:])
    @classmethod
    def read(cls,R):
        k=R.raw(1)[0]
        if k==0:return cls.arg()
        if k==1:return cls.arg(R.uint())
        if k==2:return cls.lit(R.blob())
        if k==3:return cls.slice(cls.read(R),Position.read(R),Position.read(R))
        if k==4:return cls.cat(*(cls.read(R)for _ in range(R.uint())))
        if k==5:return cls.trans(cls.read(R),Machine.read(R))
        if k==6:return cls.ifempty(*(cls.read(R)for _ in range(3)))
        if k==7:
            i=R.uint();return cls.call(i,*(cls.read(R)for _ in range(R.uint())))
        if k==8:return cls.cut(R.uint(),R.uint())
        raise ValueError("actual span expression code")
    def validate(self,arity,op_arities):
        k=self.kind;A=self.args
        if k==0:index(A[0],arity)
        elif k==6:
            i=index(A[0],len(op_arities))
            if len(A)-1!=op_arities[i]:raise ValueError("actual shared operation arity")
        for a in A:
            if isinstance(a,Expr):a.validate(arity,op_arities)
    def apply(self,args,bank,L=None,max_output=None):
        if L is not None:L.charge()
        k=self.kind;A=self.args
        def ev(x):return x.apply(args,bank,L,max_output)
        def check(n):
            if max_output is not None and n>max_output:raise Refused("actual span operation output capacity")
        if k==0:v=args[A[0]]
        elif k==1:v=A[0]
        elif k==2:
            w=ev(A[0]);hold=len(w)
            if L is not None:L.take(hold)
            try:
                p=A[1].resolve(w,L);q=A[2].resolve(w,L)
                if p is None or q is None or p>q:v=w # explicit total identity fallback
                else:
                    check(q-p)
                    if L is not None:L.charge(q-p+1);L.take(q-p)
                    try:v=w[p:q]
                    finally:
                        if L is not None:L.release(q-p)
            finally:
                if L is not None:L.release(hold)
        elif k in(3,6):
            W=[];held=0
            try:
                for x in(A if k==3 else A[1:]):
                    z=ev(x);n=len(z)+1
                    if L is not None:L.take(n)
                    held+=n;W.append(z)
                if k==3:
                    n=sum(map(len,W));check(n)
                    if L is not None:L.charge(n+len(W));L.take(n)
                    try:v=b"".join(W)
                    finally:
                        if L is not None:L.release(n)
                else:v=bank.apply(A[0],tuple(W),L,max_output)
            finally:
                if L is not None:L.release(held)
        elif k==4:
            w=ev(A[0]);n=len(w)
            if L is not None:L.take(n)
            try:v=A[1].apply(w,L,max_output)
            finally:
                if L is not None:L.release(n)
        else:v=ev(A[1]if not ev(A[0])else A[2])
        check(len(v));return v

@dataclass(frozen=True)
class Operation:
    arity:int
    expr:Expr
    def __post_init__(self):
        integer(self.arity)
        if not isinstance(self.expr,Expr):raise ValueError("actual shared span operation")
    def wire(self):return u(self.arity)+self.expr.wire()
    @classmethod
    def read(cls,R):return cls(R.uint(),Expr.read(R))

@dataclass(frozen=True,order=True)
class Route:
    kind:int # global, namespace, template-slot, field-template-slot
    key:tuple
    op:int
    def __post_init__(self):
        integer(self.kind);integer(self.op)
        A=tuple(self.key)
        if not 0<=self.kind<=3 or len(A)!=self.kind or any(type(x)is not int or x<0 for x in A):raise ValueError("actual span dispatch")
        object.__setattr__(self,"key",A)
    def wire(self):return bytes((self.kind,))+b"".join(map(u,self.key))+u(self.op)
    @classmethod
    def read(cls,R):
        k=R.raw(1)[0];return cls(k,tuple(R.uint()for _ in range(k)),R.uint())

class SpanBank:
    """One decoded physical library, arbitrary finite argument arity.
    Unary transform dispatch inherited global < namespace < template
    slot < field-template-slot. No per-example raw occurrence IDs."""
    def __init__(self,G,ops=(),routes=()):
        self.G=G;self.ops=tuple(ops);self.routes=tuple(sorted(routes));self.A={}
        if any(not isinstance(x,Operation)for x in self.ops)or any(not isinstance(x,Route)for x in self.routes):raise ValueError("actual span bank")
        for i,o in enumerate(self.ops):o.expr.validate(o.arity,tuple(x.arity for x in self.ops[:i]))
        N={n for t in G.templates for n in t.namespaces if n is not None}
        for r in self.routes:
            if (r.kind,r.key)in self.A or self.ops[index(r.op,len(self.ops))].arity!=1:raise ValueError("actual unique unary transform route")
            if r.kind==1 and r.key[0]not in N:raise ValueError("actual capture namespace")
            if r.kind>=2:
                t,s=r.key[-2:];index(s,len(G.templates[index(t,len(G.templates))].namespaces))
            self.A[r.kind,r.key]=r.op
    def resolve(self,j,t,s):
        T=self.G.templates[index(t,len(self.G.templates))];n=T.namespaces[index(s,len(T.namespaces))]
        for k,a in ((3,(j,t,s)),(2,(t,s)),(1,(n,)),(0,())):
            if (k,a)in self.A:return self.A[k,a]
        return None
    def apply(self,i,args,L=None,max_output=None):
        o=self.ops[index(i,len(self.ops))];A=tuple(args)
        if len(A)!=o.arity or any(type(x)is not bytes for x in A):raise ValueError("actual typed byte operation argument")
        return o.expr.apply(A,self,L,max_output)
    def transform(self,j,t,s,w,L=None,max_output=None):
        i=self.resolve(j,t,s)
        if i is None:
            if max_output is not None and len(w)>max_output:raise Refused("actual identity span output capacity")
            return w
        return self.apply(i,(w,),L,max_output)
    def bind(self,L=None,max_output=None):
        return lambda j,t,s,w:self.transform(j,t,s,w,L,max_output)
    def _wire(self):return b"STB1"+u(len(self.ops))+b"".join(o.wire()for o in self.ops)+u(len(self.routes))+b"".join(r.wire()for r in self.routes)
    def wire(self):
        if not self.ops and not self.routes:return b""
        A=[self._wire()]
        if len(self.ops)==1 and self.routes==(Route(0,(),0),)and self.ops[0].arity==1:
            A.append(b"STB0"+self.ops[0].expr.wire())
        return min(A,key=lambda w:(len(w),w))
    @classmethod
    def read(cls,w,G):
        if not w:return cls(G)
        R=Code(w);tag=R.raw(4)
        if tag==b"STB0":X=cls(G,(Operation(1,Expr.read(R)),),(Route(0,(),0),))
        elif tag==b"STB1":X=cls(G,tuple(Operation.read(R)for _ in range(R.uint())),tuple(Route.read(R)for _ in range(R.uint())))
        else:raise ValueError("actual span transform payload")
        finish(R,X.wire());return X

@dataclass(frozen=True,order=True)
class Occurrence:
    field:int
    start:int
    end:int
    def __post_init__(self):
        if any(type(x)is not int or x<0 for x in(self.field,self.start,self.end))or self.start>self.end:raise ValueError("actual source occurrence")
    def wire(self):return u(self.field)+u(self.start)+u(self.end)

def matching_occurrences(fields,w,L=None,allowed=None):
    """All compatible overlapping source occurrences, never one
    min-offset copy code as hidden semantic identity. Empty word
    supports every actual boundary. Caller supplies causal allowed
    occurrence predicate (typed source role/position if required)."""
    fields=tuple(fields)
    if type(w)is not bytes or any(type(x)is not bytes for x in fields):raise ValueError("actual raw span match")
    for f,a in enumerate(fields):
        if L is not None:L.charge(1+max(0,len(a)-len(w)+1)*max(1,len(w)))
        i=0
        while i<=len(a)-len(w):
            q=a.find(w,i)
            if q<0:break
            x=Occurrence(f,q,q+len(w))
            if allowed is None or allowed(x):yield x
            i=q+1

