"""Arbitrary finite typed carrier operation adapter for BRC1.

Same broad neutral transport, public causal provider/dispatch and
program New/Scan ABI as the binary exact symbolic bank. Full finite
categorical factors and exact component reference are the fallback;
no independence split of observed multi-bit carriers.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from functools import reduce
from itertools import product
from collections import defaultdict
from causal_native_package import u,blob,Reader as Code,finish,index
from predictive_state_operations import Refused
from pst_structured_memory_model import guard_wire
from role_old_law import old_definition
import role_operator_library as RLL
from broad_role_transport import Channel,BroadRole,BroadBinary

def row_tickets(A):
    A=tuple(A)
    if not A or any(type(x)is not int or x<0 for x in A)or not any(A):raise ValueError("actual nonnegative proper finite categorical row")
    g=reduce(gcd,A);return tuple(x//g for x in A)
def extent(D,cap=None):
    n=1
    for d in D:
        if type(d)is not int or d<1:raise ValueError("actual carrier dimension")
        if cap is not None and n>cap//d:raise Refused("actual finite categorical assignment cap")
        n*=d
    return n
def tuple_index(A,D):
    j=0
    for x,d in zip(A,D):index(x,d);j=j*d+x
    return j
def row_wire(A):
    B=tuple((i,x)for i,x in enumerate(A)if x)
    p=b"\0"+b"".join(map(u,A));q=b"\1"+u(len(B))+b"".join(u(i)+u(x)for i,x in B)
    return min((p,q),key=lambda w:(len(w),w))
def row_read(R,K):
    t=R.raw(1)[0]
    if t==0:A=tuple(R.uint()for _ in range(K))
    elif t==1:
        B=tuple((R.uint(),R.uint())for _ in range(R.uint()))
        if B!=tuple(sorted(set(B)))or len({i for i,x in B})!=len(B)or any(i>=K or not x for i,x in B):raise ValueError("actual sparse categorical row")
        D=dict(B);A=tuple(D.get(i,0)for i in range(K))
    else:raise ValueError("actual categorical row layout")
    return A

@dataclass(frozen=True)
class Operation:
    """Arbitrary finite typed conditional probabilities. Rows share
    actual primitive ticket dictionaries where code becomes smaller."""
    inputs:tuple
    output:int
    rows:tuple
    def __post_init__(self):
        D=tuple(self.inputs);A=tuple(row_tickets(x)for x in self.rows)
        if type(self.output)is not int or self.output<1 or len(A)!=extent(D)or any(len(x)!=self.output for x in A):raise ValueError("actual typed conditional table")
        object.__setattr__(self,"inputs",D);object.__setattr__(self,"rows",A)
    @property
    def positive(self):return all(min(r)>0 for r in self.rows)
    def row(self,A,L):
        A=tuple(A)
        if len(A)!=len(self.inputs):raise ValueError("actual operation input count")
        r=self.rows[tuple_index(A,self.inputs)];L.work(len(A)+len(r),len(r),"actual categorical table row")
        s=sum(r);return tuple(L.checked(F(x,s))for x in r)
    def wire(self):
        p=u(len(self.inputs))+b"".join(map(u,self.inputs))+u(self.output);A=tuple(row_wire(r)for r in self.rows)
        D=tuple(sorted(set(A)));I={r:i for i,r in enumerate(D)}
        a=b"\0"+p+b"".join(A);b=b"\1"+p+u(len(D))+b"".join(D)+b"".join(u(I[r])for r in A)
        return min((a,b),key=lambda w:(len(w),w))
    @classmethod
    def read(cls,w):
        R=Code(w);t=R.raw(1)[0];D=tuple(R.uint()for _ in range(R.uint()));K=R.uint();N=extent(D)
        if t==0:A=tuple(row_read(R,K)for _ in range(N))
        elif t==1:
            V=tuple(row_read(R,K)for _ in range(R.uint()));A=tuple(V[index(R.uint(),len(V))]for _ in range(N))
        else:raise ValueError("actual categorical operation codec")
        X=cls(D,K,A);finish(R,X.wire());return X

def type_program(T,ops,selectors,channels,roles,target):
    """Actual every-binding type check. Variable-length Scan may
    consume any typed chronological sequence. A K>2 all-handle
    bundle must use Scan; no arbitrary lossy aggregation."""
    if len(selectors)!=T.nargs:raise ValueError("actual categorical program arity")
    B=tuple((channels[roles[q.namespace].channel].K,q.all_handles,q.fold)for q in selectors);X=[]
    if any(f is not None and d!=2 for d,a,f in B):raise ValueError("actual binary Fold on binary selected carrier")
    def typ(r):
        if r.kind==1:return X[r.index]
        if r.kind==2:return 2
        d,a,f=B[r.index]
        if a and d!=2:raise ValueError("actual full categorical bundle is a Scan input")
        return d
    for z in T.body:
        A=ops[index(z.op,len(ops))]
        if isinstance(z,RLL.New):
            if tuple(map(typ,z.args))!=A.inputs:raise ValueError("actual categorical new gate type")
        elif A.inputs!=(typ(z.seed),B[z.bundle][0])or A.output!=A.inputs[0]:raise ValueError("actual categorical scan state/element type")
        X.append(A.output)
    if X[-1]!=target or not ops[T.body[-1].op].positive:raise ValueError("actual strictly positive emitted categorical prior")

class BroadCategorical:
    def __init__(self,old,channels,ops,programs,roles,policies,mode=0):
        self.old=old;self.channels=tuple(channels);self.ops=tuple(ops);self.programs=tuple(programs);self.roles=tuple(roles);self.policies=tuple(policies);self.mode=mode
        if type(old)is not bytes or type(mode)is not int or mode not in(0,1,2)or not self.channels or any(not isinstance(c,Channel)for c in self.channels)or any(not isinstance(x,Operation)for x in self.ops)or any(not isinstance(x,RLL.Program)for x in self.programs)or not self.roles or len(self.roles)!=len(self.policies)or any(not isinstance(x,BroadRole)for x in self.roles)or len({guard_wire(x.guard)for x in self.roles})!=len(self.roles)or any(not isinstance(x,(RLL.Policy,RLL.SuffixPolicy))for x in self.policies):raise ValueError("actual categorical role/operation bank")
        for r in self.roles:index(r.channel,len(self.channels))
        def selector(q):
            index(q.namespace,len(self.roles))
            if self.roles[q.namespace].writer is None:raise ValueError("actual previous role namespace")
        for r,p in zip(self.roles,self.policies):
            for b in p.bindings():
                for q in b.selectors:selector(q)
                type_program(self.programs[index(b.program,len(self.programs))],self.ops,b.selectors,self.channels,self.roles,self.channels[r.channel].K)
            for c,b in p.rules:
                if isinstance(c,RLL.Context):
                    for q in c.probes:selector(q)
        self.order=tuple(sorted(range(len(self.roles)),key=lambda i:(-len(self.roles[i].guard.pairs)if self.roles[i].guard is not None else 0,guard_wire(self.roles[i].guard))))
        self.base=old_definition(old);RLL.policy_check_base(self.policies,self.base)
    def wire(self):
        return b"BRC1"+blob(self.old)+bytes((4+self.mode,))+u(len(self.channels))+b"".join(blob(c.wire())for c in self.channels)+u(len(self.ops))+b"".join(blob(x.wire())for x in self.ops)+u(len(self.programs))+b"".join(blob(x.wire())for x in self.programs)+u(len(self.roles))+b"".join(blob(r.wire())+blob(RLL.policy_wire(p))for r,p in zip(self.roles,self.policies))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"BRC1":raise ValueError("actual broad categorical CP")
        O=R.blob();m=R.raw(1)[0]-4;C=tuple(Channel.read(R.blob())for _ in range(R.uint()));A=tuple(Operation.read(R.blob())for _ in range(R.uint()));P=tuple(RLL.Program.read(R.blob())for _ in range(R.uint()));B=[];Q=[]
        for _ in range(R.uint()):B.append(BroadRole.read(R.blob()));Q.append(RLL.policy_read(R.blob(),O))
        X=cls(O,C,A,P,B,Q,m);finish(R,X.wire());return X
    def with_mode(self,m):return BroadCategorical(self.old,self.channels,self.ops,self.programs,self.roles,self.policies,m)
    def reader(self,resources,limits,gate_cap,ref_cap):return Online(self,resources,limits,gate_cap,ref_cap)

def read(w):
    R=Code(w)
    if R.raw(4)!=b"BRC1":raise ValueError("actual broad role CP")
    R.blob();m=R.raw(1)[0]
    return BroadBinary.read(w)if m<4 else BroadCategorical.read(w)

@dataclass(frozen=True)
class Input:
    ids:tuple
    dim:int
    fold:object=None
    literal:object=None
    def value(self,s):
        if self.literal is not None:return self.literal
        if self.dim==2:
            A=(1-2*s(v)for v in self.ids)
            if self.fold is not None:z=self.fold.eval(A)
            else:
                z=1
                for x in A:z*=x
            return (1-z)//2
        if len(self.ids)!=1:raise AssertionError("actual categorical bundle aggregation not selected")
        return s(self.ids[0])

@dataclass(frozen=True)
class Variable:
    id:int
    dim:int
    op:object
    args:tuple=()
    prior:tuple=()
    def parents(self):return tuple(sorted(set(v for a in self.args for v in a.ids)))
    def law(self,s,L):
        if self.op is None:return tuple(map(L.checked,self.prior))
        L.work(sum(len(a.ids)for a in self.args),0,"actual typed role arguments")
        return self.op.row(tuple(a.value(s)for a in self.args),L)

def compile_call(M,P,H,start,L,gate_cap,ref_cap):
    C=M.channels[M.roles[P.role].channel]
    if type(gate_cap)is not int or gate_cap<1 or type(ref_cap)is not int or ref_cap<1:raise ValueError("actual finite conditional execution contract")
    if P.binding is None or P.args is None:
        yield RLL.GateUse(Variable(start,C.K,None,prior=C.prior),True,());return
    b=P.binding;T=M.programs[b.program];nrefs=sum(map(len,P.args))
    if nrefs>ref_cap:raise Refused("actual categorical argument references")
    B=tuple(Input(tuple(H[v]for v in a),M.channels[M.roles[q.namespace].channel].K,q.fold)for q,a in zip(b.selectors,P.args));X=[];live=set();count=0;current=start
    def val(r):
        if r.kind==0:return B[r.index]
        if r.kind==1:return X[r.index]
        return Input((),2,literal=r.index)
    def new(op,args):
        nonlocal count,current
        count+=1
        if count>gate_cap or nrefs+sum(len(a.ids)for a in args)+len(live)>ref_cap:raise Refused("actual variable arity categorical gate/ref cap")
        L.work(1+sum(len(a.ids)for a in args),nrefs+len(live),"actual categorical invocation")
        A=M.ops[op];V=Variable(current,A.output,A,tuple(args));current+=1;return V
    for j,z in enumerate(T.body):
        if isinstance(z,RLL.New):
            V=new(z.op,tuple(map(val,z.args)));target=j==len(T.body)-1
            if target:yield RLL.GateUse(V,True,tuple(sorted(live)));return
            live.add(V.id);X.append(Input((V.id,),V.dim));yield RLL.GateUse(V,False,())
        else:
            a=val(z.seed);old=None
            for h in B[z.bundle].ids:
                V=new(z.op,(a,Input((h,),B[z.bundle].dim)));dead=()if old is None else(old,)
                if old is not None:live.remove(old)
                live.add(V.id);old=V.id;a=Input((V.id,),V.dim);yield RLL.GateUse(V,False,dead)
            X.append(a)
    raise AssertionError("actual complete categorical fresh target")

@dataclass(frozen=True)
class Component:
    ids:tuple
    dims:tuple
    weights:tuple

class Posterior:
    """Exact adaptive independent-component generic finite law.
    Arbitrary finite K as one correlated categorical variable.
    Direct product only for actual touched components; refusal not
    factorized approximation. Named cells not hard RSS."""
    def __init__(self,L):self.L=L;self.C={};self.owner={};self.cells=0
    def clone(self):
        Q=Posterior(self.L);Q.C=self.C.copy();Q.owner=self.owner.copy();Q.cells=self.cells
        self.L.work(len(Q.C)+len(Q.owner),Q.cells+len(Q.owner),"actual categorical state clone");return Q
    def install(self,C):
        if not C.ids:return
        if any(v in self.owner for v in C.ids)or self.cells+len(C.weights)>self.L.cells:raise Refused("actual stored categorical component")
        k=C.ids[0];self.C[k]=C;self.cells+=len(C.weights)
        for v in C.ids:self.owner[v]=k
    def remove(self,k):
        C=self.C.pop(k);self.cells-=len(C.weights)
        for v in C.ids:del self.owner[v]
    def scope(self,V):
        K=tuple(sorted(set(self.owner[v]for v in V.parents())));D={v:d for k in K for v,d in zip(self.C[k].ids,self.C[k].dims)};A=tuple(sorted(D));return K,A,tuple(D[v]for v in A),{v:i for i,v in enumerate(A)}
    def assignments(self,K,A,D,I):
        L=self.L;extent(D,L.cells)
        C=tuple((self.C[k],tuple(I[v]for v in self.C[k].ids))for k in K)
        for x in product(*(range(d)for d in D)):
            L.work(len(A)+len(K)+1,self.cells,"actual categorical joint assignment")
            p=F(1)
            for W,T in C:
                q=tuple_index((x[i]for i in T),W.dims);p=L.mul(p,W.weights[q])
                if not p:break
            yield x,p
    def predict(self,V):
        K,A,D,I=self.scope(V);L=self.L
        if V.dim>L.cells:raise Refused("actual categorical prediction width")
        Z=[F(0)]*V.dim
        for x,p in self.assignments(K,A,D,I):
            if not p:continue
            for j,q in enumerate(V.law(lambda v:x[I[v]],L)):Z[j]=L.add(Z[j],L.mul(p,q))
        return tuple(Z)
    def step(self,V,unary):
        K,A,D,I=self.scope(V);L=self.L;N=extent(D+(V.dim,),L.cells)
        if V.id in self.owner or A and A[-1]>=V.id:raise AssertionError("actual causal fresh categorical identity")
        if self.cells+2*N>L.cells:raise Refused("actual transactional categorical component")
        w=tuple(map(L.checked,unary))
        if len(w)!=V.dim or min(w)<0:raise ValueError("actual positive categorical unary")
        B=[F(0)]*N;z=F(0)
        for k,(x,p)in enumerate(self.assignments(K,A,D,I)):
            if not p:continue
            for j,q in enumerate(V.law(lambda v:x[I[v]],L)):
                v=L.mul(L.mul(p,q),w[j]);B[k*V.dim+j]=v;z=L.add(z,v)
        if not z:return z
        C=Component(A+(V.id,),D+(V.dim,),tuple(L.div(v,z)for v in B))
        for k in K:self.remove(k)
        self.install(C);return z
    def drop(self,ids):
        D=defaultdict(set)
        for v in ids:
            if v in self.owner:D[self.owner[v]].add(v)
        L=self.L
        for k,Z in D.items():
            C=self.C[k];T=tuple(i for i,v in enumerate(C.ids)if v not in Z);A=tuple(C.ids[i]for i in T);E=tuple(C.dims[i]for i in T)
            if not A:self.remove(k);continue
            N=extent(E,L.cells)
            if self.cells+2*N>L.cells:raise Refused("actual categorical marginal width")
            B=[F(0)]*N
            for x,p in zip(product(*(range(d)for d in C.dims)),C.weights):
                L.work(len(T)+1,self.cells+N,"actual categorical marginal")
                j=tuple_index((x[i]for i in T),E);B[j]=L.add(B[j],p)
            self.remove(k);self.install(Component(A,E,tuple(B)))

def neutral_control_unary(C,w,mode,L):
    if mode==1:return w
    z=max(range(C.K),key=lambda i:(L.mul(C.prior[i],w[i]),-i))
    return tuple(L.div(1,C.prior[i])if i==z else F(0)for i in range(C.K))

class Online(RLL.Online):
    def reset(self):
        self.old.reset();self.P.reset();self.Q=Posterior(self.L);self.handles={};self.next_latent=0;self.failed=False
    def prepare(self):
        p=self.P.pending
        if p is None:return None
        Q=self.Q.clone()
        for g in compile_call(self.M,p,self.handles,self.next_latent,self.L,self.gate_cap,self.ref_cap):
            if g.target:return Q,g
            if Q.step(g.V,(F(1),)*g.V.dim)!=1:raise AssertionError("actual proper unobserved categorical gate")
            Q.drop(g.drop_after)
        raise AssertionError("actual complete categorical target")
    def law(self):
        self.check();B=tuple(a for a,b in self.old.weights());p=self.P.pending
        if p is None:return B
        Q,g=self.prepare();C=self.M.channels[self.M.roles[p.role].channel]
        return C.decode_row(B,Q.predict(g.V),self.L)
    def observe(self,y):
        self.check();index(y,256);p=self.P.pending;e=self.old.event(y);L=self.L
        try:
            if p is None:
                a,b=self.old.observe(y)
                if a!=b:raise AssertionError("actual exact old target")
                self.P.after(y,e);return a
            Q,g=self.prepare();C=self.M.channels[self.M.roles[p.role].channel];B=tuple(a for a,b in self.old.weights());w=C.exact_unary(B,y,L)
            r=Q.step(g.V,w);Q.drop(g.drop_after)
            if r<=0:raise AssertionError("actual positive categorical emitted reserve")
            if self.M.mode:
                Q=self.Q.clone();w=neutral_control_unary(C,w,self.M.mode,L)
                if Q.step(Variable(g.V.id,C.K,None,prior=C.prior),w)!=1:raise AssertionError("actual neutral categorical control")
            a,b=self.old.observe(y)
            if a!=b:raise AssertionError("actual exact old target")
            j=self.P.next_id;dead=self.P.commit(RLL.Logical(j,p.role));self.handles[j]=g.V.id
            Q.drop(self.handles.pop(v)for v in dead);self.next_latent=g.V.id+1
            self.P.after(y,e);self.Q=Q;z=L.mul(a,r)
            if not 0<z<=1:raise AssertionError("actual proper categorical target")
            return z
        except BaseException:self.failed=True;raise

def source_gates(M,S,L,gate_cap,ref_cap):
    if M.old!=S.old_cp:raise ValueError("actual same categorical source old")
    P=RLL.LibraryProvider(M,L);events=0
    for d,Z in enumerate(S.raw):
        P.reset();H={};n=0
        for k,y in enumerate(Z):
            t=S.O[d]+k;p=P.pending
            if p is not None:
                for g in compile_call(M,p,H,n,L,gate_cap,ref_cap):
                    if not g.target:yield RLL.SourceGate(d,t,g.V,None,None,0,g.drop_after);continue
                    j=P.next_id;dead=P.commit(RLL.Logical(j,p.role));H[j]=g.V.id;drop=g.drop_after+tuple(H.pop(v)for v in dead);n=g.V.id+1
                    yield RLL.SourceGate(d,t,g.V,p.role,y,1,drop)
            P.after(y,S.event(t));events+=1;L.work(1,0,"actual complete categorical source")
    if events!=S.N:raise AssertionError("actual complete categorical source bytes")

def source_partition(M,gates,unary,L,side=0):
    if side not in(-1,0,1)or M.mode and side:raise Refused("actual detached directed source needs explicit own certified interval")
    n=-1;Q=None;A=None
    for r in gates:
        if r.doc!=n:n=r.doc;Q=Posterior(L);A=Q
        if r.role is None:
            if M.mode and A is Q:A=Q.clone()
            if A.step(r.V,(F(1),)*r.V.dim)!=1:raise AssertionError("actual proper internal gate")
            A.drop(r.drop_after);continue
        C=M.channels[M.roles[r.role].channel];I=tuple(tuple(map(L.checked,x))for x in unary(r,C))
        if len(I)!=C.K or any(not 0<=a<=b<=L.div(1,p)or side==0 and a!=b for (a,b),p in zip(I,C.prior)):raise ValueError("actual directed categorical emission unary")
        w=tuple(a if side<=0 else b for a,b in I)
        if M.mode and A is Q:A=Q.clone()
        z=A.step(r.V,w);yield z
        if not z:return
        if M.mode:
            w=neutral_control_unary(C,w,M.mode,L)
            if Q.step(Variable(r.V.id,C.K,None,prior=C.prior),w)!=1:raise AssertionError("actual neutral categorical control")
            Q.drop(r.drop_after);A=Q
        else:A.drop(r.drop_after)

