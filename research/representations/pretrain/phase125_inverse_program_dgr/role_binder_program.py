"""RBP1: actual causal variable-role binder and typed operation bank.

The compact wire is decoded to the installed MOP/MTX1 typed primitives,
pure binder Transaction and arbitrary finite read-only operation
Transactions. One direct cursor observer and one complete MTX1
expansion implement the SAME causal semantics. Shared-effect XCL1
loads the same payload/engine; no proprietary alternate parser.

No source data or target labels. Fixed-trajectory training is a
separate admitted route, not a claim for all legal programs.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from causal_native_package import (u,blob,Reader as Code,finish,index,
    NAT,BYTES,BOOL,Q,LAW,Program,Definition,Node,FNG)
from predictive_state_operations import Model as PST,Refused,ticks
from pst_memory_bridge import (Guard,Gate,Transaction,Instruction,Signature,Schema,Opt,option,
    CoverEngine,CoverUnit,EffectPolicy,EVENT_TYPES,PREFIX_TYPES,event_args,event_definition,event_registry,
    ARG,ATOM,REG,APPLY,GET as TXGET,SET,PUT,WHEN)
from pst_structured_memory_model import (Body,Expr,KeySpec,Model as MOP,Builder,expand,
    CUR,PREV,GET,CAT,KEYTYPE,CURSORT,INVALID,maybe,unpack,event,boundary,
    guard_wire,guard_read,start_cursor,advance_cursor,key_validate,cursor_validate)
from dynamic_edit_compiler import ABSENT
from role_parametric_operations import Table,Call,View,equality_view

ABI=b'RBP1-v1';KIND=42;OW=option(BYTES);OC=option(CURSORT)
TYPES=(NAT,BYTES,BOOL,Q,KEYTYPE,CURSORT);SEL='RBP1.selection'

def type_wire(t):
    if t in TYPES:return bytes((TYPES.index(t),))
    if type(t)is tuple and len(t)==2 and t[0]=='option':return bytes((len(TYPES),))+type_wire(t[1])
    raise ValueError('role port must have actual finite discrete identity codec')

def type_read(R):
    i=R.raw(1)[0]
    if i<len(TYPES):return TYPES[i]
    if i==len(TYPES):return option(type_read(R))
    raise ValueError('actual installed role sort')

def _signed(x):return u(2*x if x>=0 else -2*x-1)
def _unsign(x):return x//2 if x%2==0 else -(x//2)-1
def _field(x):
    if x is None:return b'\0'
    if type(x)is int and x>=0:return b'\1'+u(x)
    if type(x)is bytes:return b'\2'+blob(x)
    raise ValueError('actual key field')
def _readfield(R):
    t=R.raw(1)[0]
    if t==0:return None
    if t==1:return R.uint()
    if t==2:return R.blob()
    raise ValueError('actual key field')

def value_wire(t,x):
    if t==NAT:return u(x)
    if t==BYTES:return blob(x)
    if t==BOOL:return bytes((int(x),))
    if t==Q:
        x=F(x);return _signed(x.numerator)+u(x.denominator)
    if t==KEYTYPE:
        key_validate(x)
        return b'\0'if x==INVALID else b'\1'+u(len(x[1]))+b''.join(map(_field,x[1]))+_field(x[2])
    if t==CURSORT:
        cursor_validate(x);return blob(x[0])+u(x[1])
    if type(t)is tuple and t[0]=='option':
        if not isinstance(x,Opt):raise ValueError('actual option')
        return b'\0'if not x.present else b'\1'+value_wire(t[1],x.value)
    raise ValueError('actual role value codec')

def value_read(t,R):
    if t==NAT:return R.uint()
    if t==BYTES:return R.blob()
    if t==BOOL:
        z=R.raw(1)[0]
        if z>1:raise ValueError('actual bool')
        return bool(z)
    if t==Q:return F(_unsign(R.uint()),R.uint())
    if t==KEYTYPE:
        z=R.raw(1)[0]
        if z==0:return INVALID
        if z!=1:raise ValueError('actual key tag')
        return key_validate((1,tuple(_readfield(R)for _ in range(R.uint())),_readfield(R)))
    if t==CURSORT:return cursor_validate((R.blob(),R.uint()))
    if type(t)is tuple and t[0]=='option':
        z=R.raw(1)[0]
        if z not in(0,1):raise ValueError('actual option tag')
        return Opt(True,value_read(t[1],R))if z else Opt(False)
    raise ValueError('actual role value codec')

def modes_valid(T,A):
    A=tuple(A)
    if len(A)!=len(T)or any(type(x)is not int or x not in(0,1)for x in A):raise ValueError('one explicit equality/exact view per actual port')
    for t in T:type_wire(t)
    return A

def bind_view(T,V,A):
    """Equality view is a tying HYPOTHESIS, not proof the executed
    byte-content operation is equivariant. Actual original values
    retained for every call. Option presence remains explicit.
    """
    A=modes_valid(T,A);V=tuple(V)
    if len(T)!=len(V):raise ValueError('actual binder output arity')
    mode=b''.join(value_wire(t,x)if a else bytes((int(x.present),))if type(t)is tuple and t[0]=='option' else b'' for t,x,a in zip(T,V,A))
    return equality_view(mode,tuple((type_wire(t),x)for t,x in zip(T,V)))

def key_types(key,T,A):
    R=Code(key);mode=R.blob();M=Code(mode);V=[]
    for t,a in zip(T,A):
        if a:
            x=value_read(t,M);V.append(value_wire(t,x))
        elif type(t)is tuple and t[0]=='option':
            z=M.raw(1)[0]
            if z not in(0,1):raise ValueError('actual option presence')
            V.append(bytes((z,)))
    finish(M,b''.join(V))
    if R.uint()!=len(T):raise ValueError('actual binder shape arity')
    classes=[]
    for t in T:
        s=R.blob();j=R.uint()
        if s!=type_wire(t)or not 1<=j<=len(classes)+1:raise ValueError('canonical typed occurrence class')
        if j==len(classes)+1:classes.append(t)
        elif classes[j-1]!=t:raise ValueError('typed identity class')
    if R.i!=len(R.z):raise ValueError('actual shape extent')
    return tuple(classes)

@dataclass(frozen=True)
class Route:
    guard:object=None
    key:object=None
    writer:object=None
    default:object=None
    trigger:object=None # optional actual typed post-byte causal predicate
    def __post_init__(self):
        if self.guard is not None and not isinstance(self.guard,Guard):raise ValueError('actual guard')
        if self.key is None:
            if self.writer is not None:raise ValueError('no writer without key')
        elif not isinstance(self.key,KeySpec)or type(self.writer)is not int or not 0<=self.writer<4:raise ValueError('actual writer route')
        if self.default is not None and (not isinstance(self.default,Expr)or self.default.uses_get and self.key is None):raise ValueError('actual default expression')
        if self.trigger is not None and not isinstance(self.trigger,Transaction):raise ValueError('actual typed causal trigger')
    @classmethod
    def from_body(cls,B,retain=True):return cls(B.guard,B.key,B.writer,B.expr if retain else None)
    def wire(self):
        z=blob(guard_wire(self.guard))+bytes((self.key is not None,))
        if self.key is not None:z+=self.key.wire()+bytes((self.writer,))
        return z+(b'\0'if self.default is None else b'\1'+blob(self.default.wire()))+(b'\0'if self.trigger is None else b'\1'+blob(self.trigger.wire()))
    @classmethod
    def read(cls,w):
        R=Code(w);g=guard_read(R.blob());k=R.raw(1)[0]
        if k not in(0,1):raise ValueError('actual writer flag')
        K=KeySpec.read(R)if k else None;j=R.raw(1)[0]if k else None;d=R.raw(1)[0]
        if d not in(0,1):raise ValueError('actual default flag')
        E=Expr.read(R.blob())if d else None;t=R.raw(1)[0]
        if t not in(0,1):raise ValueError('actual trigger flag')
        X=cls(g,K,j,E,Transaction.read(R.blob())if t else None);finish(R,X.wire());return X

@dataclass(frozen=True)
class Op:
    args:tuple
    tx:Transaction
    def __post_init__(self):
        A=tuple(self.args)
        for t in A:type_wire(t)
        if not isinstance(self.tx,Transaction):raise ValueError('actual typed operation transaction')
        object.__setattr__(self,'args',A)
    def wire(self):return u(len(self.args))+b''.join(map(type_wire,self.args))+blob(self.tx.wire())
    @classmethod
    def read(cls,w):
        R=Code(w);X=cls(tuple(type_read(R)for _ in range(R.uint())),Transaction.read(R.blob()));finish(R,X.wire());return X

# The stable installed MOP1/v1 primitives themselves are reused, not
# independently redefined. The adapter checks the exact signatures.
APP,SOME,ADV,START,HEAD,MATCH,CONCAT,KEY,VALID=range(9)
def environment(route):
    e=Expr(GET,(Expr(CUR),))if route.key is not None else Expr(CUR)
    C,init,param=expand(Body(route.guard,e,route.key,route.writer,Gate(1,1)))
    s=C.E;expect=(
       Signature((BYTES,NAT),BYTES),Signature((BYTES,),OW),Signature((OC,NAT),OC),
       Signature((OW,),OC),Signature((OC,),option(LAW)),Signature(EVENT_TYPES,BOOL),
       Signature((OW,OW),OW))
    if route.key is not None:expect+=(Signature((OW,)+EVENT_TYPES,KEYTYPE),Signature((KEYTYPE,OW),BOOL))
    if s.ops!=expect or s.atoms!=(BYTES,)or s.reg!=(BYTES,OW,KEYTYPE,OC):raise ValueError('installed MOP1 primitive version mismatch')
    D=dict(param.__self__);D[('atom',1)]=Opt(False)
    # The read-only role API is total on its declared values. The
    # original append is reserved for the ACTUAL observed byte; a
    # generic NAT -> optional byte word conversion handles all NAT.
    D[('op',START)]=lambda a,p:maybe(start_cursor(normalize_word(a[0])))
    if route.key is not None:
        f=D[('op',KEY)];D[('op',KEY)]=lambda a,p:INVALID if not unpack(a[0])else f(a,p)
    O=list(s.ops)
    def add(inp,out,f):
        n=len(O);O.append(Signature(tuple(inp),out));D[('op',n)]=f
    add((NAT,),OW,lambda a,p:Opt(True,bytes((a[0],)))if a[0]<256 else Opt(False))
    add((BOOL,),BOOL,lambda a,p:not a[0])
    add((BOOL,BOOL),BOOL,lambda a,p:a[0]and a[1])
    for t in TYPES+tuple(option(t)for t in TYPES):
        add((t,t),BOOL,lambda a,p:a[0]==a[1])
        add((BOOL,t,t),t,lambda a,p:a[1]if a[0]else a[2])
        if type(t)is tuple:add((t,),BOOL,lambda a,p:a[0].present)
    E=Schema(EVENT_TYPES,(BYTES,OW),s.reg,s.spaces,O,s.validators)
    P=Schema(PREFIX_TYPES,E.atoms,E.reg,E.spaces,E.ops,E.validators)
    return E,P,init,D

def op_schema(E,O):return Schema(EVENT_TYPES+O.args,E.atoms,E.reg,E.spaces,E.ops,E.validators)
def safe_read(tx):
    # APP has BYTES,NAT signature but only a raw-byte domain. The
    # generic role bank uses total optional byte conversion instead.
    if any(i.tag==APPLY and i.args[0]==APP or i.tag==WHEN and not safe_read(i.child)for i in tx.I):return False
    return True

def cursor_dependent(tx):
    return any(i.tag==REG and i.args==(3,)or i.tag==WHEN and cursor_dependent(i.child)for i in tx.I)
def normalize_word(x):
    if not isinstance(x,Opt):raise ValueError('actual optional word output')
    w=unpack(x)
    return w if w else None # explicit empty result unavailable, no semantic arm
def inline(B,T,args,initial=()):
    """Inline a validated read-only MTX SSA transaction, preserving
    staged access timing and guarded subblocks, no eager branch calls."""
    V=list(initial)
    for i in T.I:
        k=i.tag;a=i.args
        if k==ARG:V.append(args[a[0]])
        elif k in(ATOM,REG):V.append(B.value(k,*a))
        elif k==APPLY:V.append(B.value(APPLY,a[0],*(V[j]for j in a[1:])))
        elif k==TXGET:V.append(B.value(TXGET,a[0],V[a[1]]))
        elif k==WHEN:
            C=Builder(B.n);inline(C,i.child,args,V);B.when(V[a[0]],C)
        else:raise ValueError('actual read-only role transaction')
    return tuple(V[i]for i in T.O)

def emit_expr(B,e,cur,prev,args):
    if e is None:return B.value(ATOM,1)
    if e.tag==CUR:return cur
    if e.tag==PREV:return prev
    if e.tag==GET:
        x=emit_expr(B,e.children[0],cur,prev,args);k=B.value(APPLY,KEY,x,*args)
        return B.value(TXGET,0,k)
    x,y=(emit_expr(B,t,cur,prev,args)for t in e.children)
    return B.value(APPLY,CONCAT,x,y)

class Structure:
    """Canonical route, arbitrary typed pure binder and operation bank,
    actual role table. All bank definitions are physically paid.
    """
    def __init__(self,route,binder,modes,ops,table):
        if not isinstance(route,Route)or not isinstance(binder,Transaction)or not isinstance(table,Table):raise ValueError('actual role module')
        self.route=route;self.binder=binder;self.ops=tuple(ops);self.table=table
        W=tuple(o.wire()for o in self.ops)
        if W!=tuple(sorted(set(W))):raise ValueError('canonical sorted actual operation bank')
        self.E,self.P,self.init,self.params=environment(route)
        if route.trigger is not None and(route.trigger.validate(self.E,True)!=(BOOL,)or not safe_read(route.trigger)):raise ValueError('actual total typed trigger')
        self.types=binder.validate(self.E,True)
        if not safe_read(binder):raise ValueError('partial raw-byte append is not a generic role primitive')
        self.modes=modes_valid(self.types,modes)
        self.schemas=tuple(op_schema(self.E,o)for o in self.ops)
        for o,S in zip(self.ops,self.schemas):
            if o.tx.validate(S,True)!=(OW,)or not safe_read(o.tx):raise ValueError('actual total optional-word operation signature')
        for k,c in table.A:
            T=key_types(k,self.types,self.modes)
            if c.op>=len(self.ops)or any(i>=len(T)for i in c.refs)or tuple(T[i]for i in c.refs)!=self.ops[c.op].args:raise ValueError('actual typed representative row')
        self.fixed_trajectory=not cursor_dependent(binder)and not any(cursor_dependent(o.tx)for o in self.ops)and(route.trigger is None or not cursor_dependent(route.trigger))
    def prefix(self):
        return b'RBPB'+blob(self.route.wire())+blob(self.binder.wire())+blob(bytes(self.modes))+u(len(self.ops))+b''.join(blob(o.wire())for o in self.ops)
    def wire(self):return self.prefix()+blob(self.table.wire())
    @classmethod
    def read_from(cls,R):
        if R.raw(4)!=b'RBPB':raise ValueError('actual role payload')
        route=Route.read(R.blob());b=Transaction.read(R.blob());m=tuple(R.blob());ops=tuple(Op.read(R.blob())for _ in range(R.uint()))
        return cls(route,b,m,ops,Table.read(R.blob()))
    @classmethod
    def read(cls,w):
        R=Code(w);X=cls.read_from(R);finish(R,X.wire());return X
    def with_table(self,T):return Structure(self.route,self.binder,self.modes,self.ops,T)
    def fires(self,A,e):
        if not boundary(self.route.guard,e):return False
        if self.route.trigger is None:return True
        (z,)=self.route.trigger.run(self.E,event_args(e),A,self.params.__getitem__,ABSENT,True);return z
    def view(self,A,e):
        a=event_args(e);V=self.binder.run(self.E,a,A,self.params.__getitem__,ABSENT,True)
        return bind_view(self.types,V,self.modes)
    def call(self,c,V,A,e):
        if c.op>=len(self.ops)or any(i>=len(V.vals)for i in c.refs):raise ValueError('actual selected call')
        O=self.ops[c.op];Z=tuple(V.vals[i]for i in c.refs)
        if tuple(t for t,x in Z)!=tuple(map(type_wire,O.args)):raise ValueError('actual bound operation types')
        (r,)=O.tx.run(self.schemas[c.op],event_args(e)+tuple(x for t,x in Z),A,self.params.__getitem__,ABSENT,True)
        return normalize_word(r)
    def choices(self,V,work=None):
        Q={}
        for i,(t,x)in enumerate(V.vals):Q.setdefault(t,[]).append(i)
        n=0
        groups=[]
        for j,o in enumerate(self.ops):
            D=tuple(Q.get(type_wire(t),())for t in o.args);z=1
            for q in D:z*=len(q)
            n+=z;groups.append((j,D))
        if work is not None:work.charge(n,n,'role_actual_typed_call_menu')
        return tuple(Call(j,tuple(a))for j,D in groups for a in product(*D))
    def default_word(self,w,prev,e,D):
        if self.route.default is None:return None
        K=self.route.key
        return self.route.default.run(w,prev,lambda x:None if K is None else D.get(K.key(x,e)))
    def choose_word(self,A,e,w,prev,D):
        if not self.table.A:return self.default_word(w,prev,e,D)
        V=self.view(A,e);c=self.table.D.get(V.key)
        return self.default_word(w,prev,e,D)if c is None else self.call(c,V,A,e)
    def compact_bank(self):
        ids=tuple(sorted({c.op for k,c in self.table.A}));mp={j:i for i,j in enumerate(ids)}
        return Structure(self.route,self.binder,self.modes,tuple(self.ops[j]for j in ids),
                         Table(tuple((k,Call(mp[c.op],c.refs))for k,c in self.table.A)))

class Snapshot:
    """Exact read-only view of already staged MOP writer state.
    No whole dictionary copy per boundary. Never used after advance.
    """
    def __init__(self,w,prev,prevkey,cursor,D,work=None,records=0):
        self.reg=(w,maybe(prev),prevkey,maybe(cursor));self.D=D;self.W=work;self.records=records
    def __call__(self,k):
        if k[0]=='register':return self.reg[k[1]]
        if k[0]=='cell'and k[1]==0:return self.D.get(k[2],ABSENT)
        raise ValueError('actual local typed address')
    def charge(self,n):
        if self.W is not None:self.W.charge(n,self.records+3*len(self.D),'role_actual_typed_instruction')

def writer(route,w,prev,prevkey,e,D):
    if route.key is None:return INVALID
    k=route.key.key(w,e);a=(k,prevkey)[route.writer>>1];b=(w,prev)[route.writer&1]
    if a!=INVALID and b is not None:D[a]=b
    return k

class Model:
    def __init__(self,old_cp,structure,gate):
        if type(old_cp)is not bytes or not isinstance(structure,Structure)or not isinstance(gate,Gate)or not gate.a:raise ValueError('actual active role model')
        self.old_cp=old_cp
        from role_old_law import old_definition
        self.base=old_definition(old_cp);self.M=self.base.public
        self.S=structure;self.gate=gate
    def prefix(self):return b'RBP1'+blob(self.old_cp)+self.S.prefix()
    def wire(self):return self.prefix()+blob(self.S.table.wire())+self.gate.wire()
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'RBP1':raise ValueError('actual role model')
        old=R.blob();S=Structure.read_from(R);X=cls(old,S,Gate(R.uint(),R.uint()));finish(R,X.wire());return X
    def reader(self,resources=None):
        if self.base.kind=='pst':return Online(self)
        from role_old_law import OverlayOnline
        return OverlayOnline(self,resources)
    def graph(self):
        if self.base.kind!='pst':raise ValueError('generic old law uses actual overlay reader/XCO fallback, not a PST graph')
        D=(Definition(FNG,(self.M.base,)),event_definition(self.M),Definition(KIND,(self.S.wire()+self.gate.wire(),)))
        return Program(D,(Node(0),Node(1,(),((0,0),(0,1))),Node(2,(),((1,0),(1,1)))),(2,0),ABI)
    def compact(self):
        S=self.S.compact_bank()
        # Exact strongest bare direct MOP fallback when no override
        # is active. Silent independent writer state then unobserved.
        if not S.table.A and S.route.trigger is None:
            e=S.route.default
            if e is None:return self.old_cp
            R=S.route
            if self.base.kind!='pst':return Model(self.old_cp,S,self.gate).wire()
            return MOP(self.old_cp,Body(R.guard,e,R.key if e.uses_get else None,R.writer if e.uses_get else None,self.gate)).wire()
        return Model(self.old_cp,S,self.gate).wire()

class Online:
    def __init__(self,M):self.model=M;self.old=M.M.reader();self.reset()
    def reset(self):
        self.old.reset();self.cap=bytearray();self.prev=None;self.prevkey=INVALID;self.cursor=None;self.D={};self.failed=False
    def check(self):
        if self.failed:raise RuntimeError('reader failed; reset/replay')
    def law(self):
        self.check();P=self.old.law()+(F(0),)
        if self.cursor is None:return P
        a=self.model.gate.rate;y=self.cursor[0][self.cursor[1]]
        return tuple((1-a)*p+a*int(i==y)for i,p in enumerate(P))
    def greedy(self):
        L=self.law();return min(range(256),key=lambda i:(-L[i],i))
    def observe(self,y):
        self.check();index(y,256);M=self.model;S=M.S
        e=event(M.M,self.old.s,self.old.B.leaf(self.old.h),y);C=self.cursor
        try:
            p=self.old.observe(y)
            if C is not None:
                a=M.gate.rate;p=(1-a)*p+a*int(y==C[0][C[1]])
            self.cursor=advance_cursor(C,y);self.cap.append(y)
            if boundary(S.route.guard,e):
                w=bytes(self.cap)
                if S.route.trigger is not None and not S.fires(Snapshot(w,self.prev,self.prevkey,self.cursor,self.D),e):return p
                k=writer(S.route,w,self.prev,self.prevkey,e,self.D)
                A=Snapshot(w,self.prev,self.prevkey,self.cursor,self.D)
                self.cursor=start_cursor(S.choose_word(A,e,w,self.prev,self.D))
                self.prev=w;self.prevkey=k;self.cap.clear()
            return p
        except BaseException:self.failed=True;raise

def _sel_validate(x):
    if type(x)is not tuple or len(x)!=2 or type(x[0])is not int or x[0]<0 or type(x[1])is not tuple or any(type(v)is not int or v<0 for v in x[1]):raise ValueError('actual role selection')
    return x

def compile_engine(S,gate):
    """Actual typed MTX1 expansion, INCLUDING arbitrary role bank
    branch selection. State reads stay explicit, not hidden inside
    a pure callable. Exactly one selected branch or default executes.
    """
    E0,P0=S.E,S.P;D=dict(S.params);O=list(E0.ops);V=dict(E0.validators);V[SEL]=_sel_validate
    def op(args,out,f):
        j=len(O);O.append(Signature(tuple(args),out));D[('op',j)]=f;return j
    D[('model','role_table')]=S.table;D[('model','role_modes')]=S.modes
    def choose(a,p):
        A=p(('model','role_modes'));T=p(('model','role_table'))
        v=bind_view(S.types,a,A);c=T.D.get(v.key)
        if c is None:return len(S.ops),()
        # Recover first original port index of each canonical class.
        L={}
        for i,(t,x)in enumerate(zip(S.types,a)):L.setdefault((type_wire(t),x),i)
        z=tuple(L[v.vals[i]]for i in c.refs)
        return c.op,z
    ch=op(S.types,SEL,choose)
    def predicate(j):return op((SEL,),BOOL,lambda a,p:a[0][0]==j)
    def argument(i,t):
        def pick(a,p):
            j=a[0][1][i]
            if S.types[j]!=t:raise ValueError('actual selected formal argument')
            return a[1+j]
        return op((SEL,)+S.types,t,pick)
    E=Schema(EVENT_TYPES,E0.atoms,E0.reg,E0.spaces,O,V)
    # O gets additions during compilation; rebuild schema at end.
    A=Builder();args=tuple(A.value(ARG,i)for i in range(len(EVENT_TYPES)))
    x=A.value(REG,0);w=A.value(APPLY,APP,x,args[3]);A.effect(SET,0,w)
    c=A.value(REG,3);c=A.value(APPLY,ADV,c,args[3]);A.effect(SET,3,c)
    g=A.value(APPLY,MATCH,*args);G=Builder(A.n)
    if S.route.trigger is None:B=G;pred0=None
    else:
        (pred0,)=inline(G,S.route.trigger,args);B=Builder(G.n)
    w=B.value(REG,0);cur=B.value(APPLY,SOME,w);prev=B.value(REG,1);R=S.route
    if R.key is not None:
        k=B.value(APPLY,KEY,cur,*args);k0=B.value(REG,2)
        K=(k,k0)[R.writer>>1];value=(cur,prev)[R.writer&1];v=B.value(APPLY,VALID,K,value)
        C=Builder(B.n);C.effect(PUT,0,K,value);B.when(v,C)
    if not S.table.A:
        z=emit_expr(B,R.default,cur,prev,args);z=B.value(APPLY,START,z);B.effect(SET,3,z)
    else:
        vals=inline(B,S.binder,args);sel=B.value(APPLY,ch,*vals)
        z=B.value(APPLY,predicate(len(S.ops)),sel);C=Builder(B.n)
        w0=emit_expr(C,R.default,cur,prev,args);w0=C.value(APPLY,START,w0);C.effect(SET,3,w0);B.when(z,C)
        for j,o in enumerate(S.ops):
            pred=B.value(APPLY,predicate(j),sel);C=Builder(B.n)
            av=tuple(C.value(APPLY,argument(i,t),sel,*vals)for i,t in enumerate(o.args))
            (w0,)=inline(C,o.tx,args+av)
            w0=C.value(APPLY,START,w0);C.effect(SET,3,w0);B.when(pred,C)
    B.effect(SET,1,cur)
    if R.key is not None:B.effect(SET,2,k)
    emp=B.value(ATOM,0);B.effect(SET,0,emp)
    if pred0 is not None:G.when(pred0,B)
    A.when(g,G)
    T=A.tx()
    Q0=Builder();q=Q0.value(REG,3);q=Q0.value(APPLY,HEAD,q);H=Q0.tx((q,))
    E=Schema(EVENT_TYPES,E0.atoms,E0.reg,E0.spaces,O,V);P=Schema(PREFIX_TYPES,E0.atoms,E0.reg,E0.spaces,O,V)
    T.validate(E);H.validate(P,True)
    D.update({('bridge','gate'):gate,('bridge','readout'):H,('bridge','policy'):EffectPolicy(1),('effect',1):T})
    return CoverEngine(P,E,ABSENT),S.init,D

class SharedAccess:
    """Pure full-state fallback, same absence identity as XCL1.
    Native direct observer is available when no cross-route alias."""
    def __init__(self,s):self.D=dict(s)
    def __call__(self,k):return self.D.get(k,ABSENT)
    def set(self,k,v):self.D[k]=v
    def delete(self,k):self.D.pop(k,None)
    def charge(self,n):pass
    def finish(self):return frozenset(self.D.items())

class TypedRole(CoverUnit):
    def __init__(self,p,l):
        if len(p)!=1 or l!='default':raise ValueError('actual typed role payload')
        R=Code(p[0]);S=Structure.read_from(R);g=Gate(R.uint(),R.uint())
        finish(R,S.wire()+g.wire());C,I,D=compile_engine(S,g)
        super().__init__(C,I,SharedAccess,D.__getitem__)

def open_reader(cp,resources=None):
    if cp.startswith((b'DGR1',b'DPR1')):
        from role_old_law import old_definition,BareOnline
        return BareOnline(old_definition(cp),resources)
    if cp.startswith(b'RBP1'):return Model.read(cp).reader(resources)
    if cp.startswith(b'XCO1'):
        from role_old_law import CrossOverlay
        return CrossOverlay.read(cp).reader(resources)
    if cp.startswith(b'NCP1'):
        P=Program.read(cp)
        if P.abi==ABI:
            D,V=event_registry();D[KIND]=TypedRole
            return P.compile(D,validators=V,abi=ABI).reader()
    from pst_structured_memory_model import open_reader as old
    return old(cp)

def xcl_loader(payload):
    """Install alongside the existing MOP module loader; XCL applies
    one shared proper normalization and actual bound serial effects.
    No fixed-trajectory profile claim for this composition.
    """
    from cross_route_memory import Module,mop_module
    if not payload.startswith(b'RBPB'):return mop_module(payload)
    S=Structure.read(payload);C,I,D=compile_engine(S,Gate(1,1))
    return Module(payload,C,tuple(sorted(I(),key=lambda z:z[0])),D)

def score(cp,S,W,bits):
    """Independent full causal source replay. Arbitrary role-dependent
    local cursor reads use this exact fallback, not frozen role profiles.
    """
    R=open_reader(cp);lo=hi=0;C={}
    for d,raw in enumerate(S.raw):
        R.reset()
        for i,y in enumerate(raw):
            W.charge(1,S.fixed+len(C),'role_decoded_full_replay')
            p=R.observe(y);q=S.p(d,i);k=p,q
            z=C.get(k)
            if z is None:z=ticks(p/q,bits);C[k]=z
            lo+=z[0];hi+=z[1]
    return lo,hi

def subexpressions(roots):
    """Actual existing MOP AST operands/subtrees, no target labels."""
    D={}
    def visit(x):
        if x.wire()in D:return
        D[x.wire()]=x
        for a in x.children:visit(a)
    for x in roots:visit(x)
    return tuple(D[k]for k in sorted(D,key=lambda k:(len(k),k)))

def expr_operation(e):
    """Generalize every leaf occurrence to a formal optional-word
    argument. Repeated call refs allow any same-object alias; no
    separate hard-coded CUR/PREV argument mask. Actual MTX1 body.
    """
    B=Builder();args={};types=[]
    def arg(i):
        if i not in args:args[i]=B.value(ARG,i)
        return args[i]
    def rec(x):
        if x.tag in(CUR,PREV):
            j=len(types);types.append(OW);return B.value(ARG,len(EVENT_TYPES)+j)
        if x.tag==GET:
            a=rec(x.children[0]);k=B.value(APPLY,KEY,a,*(arg(i)for i in range(len(EVENT_TYPES))));return B.value(TXGET,0,k)
        a,b=tuple(rec(t)for t in x.children);return B.value(APPLY,CONCAT,a,b)
    r=rec(e);return Op(tuple(types),B.tx((r,)))

def operation_bank(roots,route,extra=(),allow_off=True):
    """Actual available operation skeletons. Bellman inverse-source
    proposals can add arbitrary legal typed Op definitions.
    """
    A={}
    for e in subexpressions(roots):
        if e.uses_get and route.key is None:continue
        o=expr_operation(e);A[o.wire()]=o
    for o in extra:
        if not isinstance(o,Op):raise ValueError('actual typed operation proposal')
        A[o.wire()]=o
    if allow_off:
        B=Builder();r=B.value(ATOM,1);o=Op((),B.tx((r,)));A[o.wire()]=o
    return tuple(A[k]for k in sorted(A))

@dataclass(frozen=True)
class Port:
    # Existing actual MOP word expression, or public EVENT field.
    expr:object=None
    field:object=None
    def __post_init__(self):
        if (self.expr is None)==(self.field is None):raise ValueError('one actual causal operand')
        if self.expr is not None and not isinstance(self.expr,Expr):raise ValueError('actual expression port')
        if self.field is not None:index(self.field,len(EVENT_TYPES))
    def wire(self):return b'\0'+self.expr.wire()if self.expr is not None else b'\1'+u(self.field)
    @property
    def sort(self):return OW if self.expr is not None else EVENT_TYPES[self.field]

def operand_pool(roots,route,fields=None,extra=()):
    """Derive actual legal operand views from available expression
    subtrees and actual public event ABI. Caller finite field offer
    can exclude no-proof alternatives only as unresolved. No fixed
    semantic answer field.
    """
    A={}
    for e in subexpressions(roots):
        if e.uses_get and route.key is None:continue
        x=Port(expr=e);A[x.wire()]=x
    for i in range(len(EVENT_TYPES))if fields is None else fields:
        x=Port(field=i);A[x.wire()]=x
    for x in extra:A[x.wire()]=x
    return tuple(A[k]for k in sorted(A,key=lambda k:(len(k),k)))

def binder_from_ports(ports):
    """One actual pure typed transaction, shared identical subtree
    evaluation within the same staged snapshot only."""
    B=Builder();A={};X={};cur=prev=None
    def arg(i):
        if i not in A:A[i]=B.value(ARG,i)
        return A[i]
    def expr(e):
        nonlocal cur,prev
        k=e.wire()
        if k in X:return X[k]
        if e.tag==CUR:
            if cur is None:cur=B.value(APPLY,SOME,B.value(REG,0))
            r=cur
        elif e.tag==PREV:
            if prev is None:prev=B.value(REG,1)
            r=prev
        elif e.tag==GET:
            a=expr(e.children[0]);j=B.value(APPLY,KEY,a,*(arg(i)for i in range(len(EVENT_TYPES))));r=B.value(TXGET,0,j)
        else:
            a,b=tuple(expr(t)for t in e.children);r=B.value(APPLY,CONCAT,a,b)
        X[k]=r;return r
    return B.tx(tuple(expr(p.expr)if p.expr is not None else arg(p.field)for p in ports))
