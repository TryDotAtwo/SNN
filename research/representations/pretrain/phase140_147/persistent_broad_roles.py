"""BPM1 exact persistent broad role transactions.

Typed shared addressed namespaces, prebyte snapshot reads, proper
New/Scan program with designated emission and post-emission gates,
and atomic writes of internal outputs or exact old handle aliases.
Uses current BRC channel and RLL causal policy/operand codecs.
No corpus or generated fixture.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from causal_native_package import u,blob,Reader as Code,finish,index
from predictive_state_operations import Refused
from pst_memory_bridge import Guard
from pst_structured_memory_model import INVALID,boundary,guard_wire,guard_read,KeySpec
from latent_role_program import read_flag,key_extent
from role_old_law import old_definition
from broad_role_transport import Channel
from broad_categorical_roles import Operation,Variable,Input,Posterior,Component,extent,tuple_index,neutral_control_unary,row_tickets
import role_operator_library as RLL
import causal_temporal_selectors as Temporal

@dataclass(frozen=True)
class BinaryOperation:
    bank:object
    i:int
    @property
    def inputs(self):return (2,)*self.bank.functions[self.i].n
    @property
    def output(self):return 2
    @property
    def positive(self):return self.bank.kappa[self.i]<1
    def row(self,A,L):
        if len(A)!=len(self.inputs):raise ValueError("actual binary operation arity")
        f=L.checked(self.bank.eval(self.i,tuple(1-2*x for x in A)))
        L.work(len(A)+1,2,"actual persistent binary operation")
        return L.div(L.add(1,f),2),L.div(L.add(1,-f),2)

class Bank:
    def __init__(self,ops):
        if isinstance(ops,RLL.FunctionBank):self.binary=ops;self.ops=tuple(BinaryOperation(ops,i)for i in range(len(ops.functions)))
        else:
            self.binary=None;self.ops=tuple(ops)
            if any(not isinstance(x,Operation)for x in self.ops):raise ValueError("actual persistent categorical bank")
    def wire(self):
        if self.binary is not None:return b"\0"+blob(self.binary.wire())
        return b"\1"+u(len(self.ops))+b"".join(blob(x.wire())for x in self.ops)
    @classmethod
    def read(cls,w):
        R=Code(w);t=R.raw(1)[0]
        if t==0:X=cls(RLL.FunctionBank.read(R.blob()))
        elif t==1:X=cls(tuple(Operation.read(R.blob())for _ in range(R.uint())))
        else:raise ValueError("actual persistent operation bank layout")
        finish(R,X.wire());return X

@dataclass(frozen=True)
class Program:
    nargs:int
    emit:int
    body:tuple
    def __post_init__(self):
        A=tuple(self.body)
        if type(self.nargs)is not int or self.nargs<0 or type(self.emit)is not int or not 0<=self.emit<len(A)or not isinstance(A[self.emit],RLL.New)or any(not isinstance(x,(RLL.New,RLL.Scan))for x in A):raise ValueError("actual designated fresh emitted gate")
        for i,x in enumerate(A):
            R=x.args if isinstance(x,RLL.New)else(x.seed,)
            if any(r.kind==0 and r.index>=self.nargs or r.kind==1 and r.index>=i for r in R)or isinstance(x,RLL.Scan)and x.bundle>=self.nargs:raise ValueError("actual typed prior local reference")
        object.__setattr__(self,"body",A)
    def wire(self):return u(self.nargs)+u(self.emit)+u(len(self.body))+b"".join(x.wire()for x in self.body)
    @classmethod
    def read(cls,w):
        R=Code(w);n,j=R.uint(),R.uint();A=[]
        for _ in range(R.uint()):
            t=R.raw(1)[0];op=R.uint()
            if t==0:A.append(RLL.New(op,tuple(RLL.Ref.read(R)for _ in range(R.uint()))))
            elif t==1:A.append(RLL.Scan(op,RLL.Ref.read(R),R.uint()))
            else:raise ValueError("actual persistent program instruction")
        X=cls(n,j,tuple(A));finish(R,X.wire());return X

@dataclass(frozen=True)
class Write:
    namespace:int
    key:KeySpec
    previous:bool
    append:bool
    kind:int # 0 actual entire selector bundle (alias); 1 local result; 2 target
    ref:int=0
    def __post_init__(self):
        if type(self.namespace)is not int or self.namespace<0 or not isinstance(self.key,KeySpec)or type(self.previous)is not bool or type(self.append)is not bool or type(self.kind)is not int or self.kind not in(0,1,2)or type(self.ref)is not int or self.ref<0 or self.kind==2 and self.ref:raise ValueError("actual typed persistent write")
    def wire(self):return u(self.namespace)+self.key.wire()+bytes((self.previous,self.append,self.kind))+u(self.ref)
    @classmethod
    def read(cls,R):return cls(R.uint(),KeySpec.read(R),read_flag(R),read_flag(R),R.raw(1)[0],R.uint())

@dataclass(frozen=True)
class Instance:
    program:int
    writes:tuple=()
    always:tuple=() # selected instance target writes even if read missing
    seeds:tuple=() # optional per-selector actual finite stochastic seed
    missing:tuple=() # only missing-unseeded invocation target writes
    filters:tuple=() # optional aligned actual address-write age predicates
    def __post_init__(self):
        A=tuple(self.writes);B=tuple(self.always);D=tuple(self.missing);T=tuple(Temporal.normalize(f)for f in self.filters);S=tuple(None if x is None else row_tickets(x)for x in self.seeds)
        if type(self.program)is not int or self.program<0 or any(not isinstance(x,Write)for x in A)or any(not isinstance(x,Write)or x.kind!=2 for x in B+D):raise ValueError("actual shared program effect instance")
        object.__setattr__(self,"writes",A);object.__setattr__(self,"always",B);object.__setattr__(self,"seeds",S if any(x is not None for x in S)else());object.__setattr__(self,"missing",D);object.__setattr__(self,"filters",T if any(f is not None for f in T)else())
    def wire(self):
        return u(self.program)+u(len(self.writes))+b"".join(x.wire()for x in self.writes)+u(len(self.always))+b"".join(x.wire()for x in self.always)+u(len(self.seeds))+b"".join(b"\0"if s is None else b"\1"+u(len(s))+b"".join(map(u,s))for s in self.seeds)+u(len(self.missing))+b"".join(x.wire()for x in self.missing)+u(len(self.filters))+b"".join(Temporal.wire(f)for f in self.filters)
    @classmethod
    def read(cls,w):
        R=Code(w);p=R.uint();A=tuple(Write.read(R)for _ in range(R.uint()));B=tuple(Write.read(R)for _ in range(R.uint()));S=tuple(tuple(R.uint()for _ in range(R.uint()))if read_flag(R)else None for _ in range(R.uint()));D=tuple(Write.read(R)for _ in range(R.uint()));T=tuple(Temporal.read(R)for _ in range(R.uint()));X=cls(p,A,B,S,D,T);finish(R,X.wire());return X

@dataclass(frozen=True)
class Role:
    guard:object
    channel:int
    fallback:tuple=() # unconditional target writes, incl missing active call
    def __post_init__(self):
        A=tuple(self.fallback)
        if self.guard is not None and not isinstance(self.guard,Guard)or type(self.channel)is not int or self.channel<0 or any(not isinstance(x,Write)or x.kind!=2 for x in A):raise ValueError("actual neutral persistent role")
        object.__setattr__(self,"fallback",A)
    def wire(self):return blob(guard_wire(self.guard))+u(self.channel)+u(len(self.fallback))+b"".join(x.wire()for x in self.fallback)
    @classmethod
    def read(cls,w):
        R=Code(w);g=guard_read(R.blob());c=R.uint();X=cls(g,c,tuple(Write.read(R)for _ in range(R.uint())));finish(R,X.wire());return X

def check_type(T,ops,selectors,types,target):
    if len(selectors)!=T.nargs:raise ValueError("actual persistent bound arity")
    B=tuple((types[index(q.namespace,len(types))],q.all_handles,q.fold)for q in selectors);X=[]
    if any(f is not None and d!=2 for d,a,f in B):raise ValueError("actual binary Fold on binary carrier")
    def typ(r):
        if r.kind==1:return X[r.index]
        if r.kind==2:return 2
        d,a,f=B[r.index]
        if a and d!=2:raise ValueError("actual categorical all-bundle must use Scan")
        return d
    for j,z in enumerate(T.body):
        A=ops[index(z.op,len(ops))]
        if isinstance(z,RLL.New):
            if tuple(map(typ,z.args))!=A.inputs:raise ValueError("actual persistent new typed gate")
        elif A.inputs!=(typ(z.seed),B[z.bundle][0])or A.output!=A.inputs[0]:raise ValueError("actual persistent scan typed state")
        if j==T.emit and (A.output!=target or not A.positive):raise ValueError("actual strict emitted carrier reserve")
        X.append(A.output)
    return tuple(d for d,a,f in B),tuple(X)

class Model:
    def __init__(self,old,channels,types,bank,programs,instances,roles,policies,mode=0):
        self.old=old;self.channels=tuple(channels);self.types=tuple(types);self.bank=bank;self.programs=tuple(programs);self.instances=tuple(instances);self.roles=tuple(roles);self.policies=tuple(policies);self.mode=mode
        if type(old)is not bytes or type(mode)is not int or mode not in(0,1,2)or not self.channels or any(not isinstance(c,Channel)for c in self.channels)or any(type(d)is not int or d<1 for d in self.types)or not isinstance(bank,Bank)or any(not isinstance(x,Program)for x in self.programs)or any(not isinstance(x,Instance)for x in self.instances)or not self.roles or len(self.roles)!=len(self.policies)or any(not isinstance(x,Role)for x in self.roles)or len({guard_wire(x.guard)for x in self.roles})!=len(self.roles)or any(not isinstance(x,(RLL.Policy,RLL.SuffixPolicy))for x in self.policies):raise ValueError("actual complete persistent model")
        def wr(w,k):
            if self.types[index(w.namespace,len(self.types))]!=k:raise ValueError("actual typed persistent namespace write")
        for I in self.instances:index(I.program,len(self.programs))
        for R,P in zip(self.roles,self.policies):
            k=self.channels[index(R.channel,len(self.channels))].K
            for w in R.fallback:wr(w,k)
            for b in P.bindings():
                I=self.instances[index(b.program,len(self.instances))];T=self.programs[I.program]
                B,X=check_type(T,bank.ops,b.selectors,self.types,k)
                if I.seeds and (len(I.seeds)!=len(B)or any(s is not None and len(s)!=d for s,d in zip(I.seeds,B))):raise ValueError("actual typed missing-selector seed")
                if I.filters and len(I.filters)!=len(B):raise ValueError("actual aligned temporal selector predicates")
                for w in I.always+I.missing:wr(w,k)
                for w in I.writes:
                    wr(w,k if w.kind==2 else B[index(w.ref,len(B))]if w.kind==0 else X[index(w.ref,len(X))])
            for c,b in P.rules:
                if isinstance(c,RLL.Context):
                    for q in c.probes:index(q.namespace,len(self.types))
        self.order=tuple(sorted(range(len(self.roles)),key=lambda i:(-len(self.roles[i].guard.pairs)if self.roles[i].guard is not None else 0,guard_wire(self.roles[i].guard))))
        self.base=old_definition(old);RLL.policy_check_base(self.policies,self.base)
    def wire(self):
        return b"BPM1"+blob(self.old)+bytes((self.mode,))+u(len(self.channels))+b"".join(blob(c.wire())for c in self.channels)+u(len(self.types))+b"".join(map(u,self.types))+blob(self.bank.wire())+u(len(self.programs))+b"".join(blob(x.wire())for x in self.programs)+u(len(self.instances))+b"".join(blob(x.wire())for x in self.instances)+u(len(self.roles))+b"".join(blob(r.wire())+blob(RLL.policy_wire(p))for r,p in zip(self.roles,self.policies))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"BPM1":raise ValueError("actual persistent broad checkpoint")
        old=R.blob();m=R.raw(1)[0];C=tuple(Channel.read(R.blob())for _ in range(R.uint()));D=tuple(R.uint()for _ in range(R.uint()));B=Bank.read(R.blob());P=tuple(Program.read(R.blob())for _ in range(R.uint()));I=tuple(Instance.read(R.blob())for _ in range(R.uint()));A=[];Q=[]
        for _ in range(R.uint()):A.append(Role.read(R.blob()));Q.append(RLL.policy_read(R.blob(),old))
        X=cls(old,C,D,B,P,I,A,Q,m);finish(R,X.wire());return X
    def with_mode(self,m):return Model(self.old,self.channels,self.types,self.bank,self.programs,self.instances,self.roles,self.policies,m)
    def reader(self,resources,limits,gate_cap,ref_cap):return Online(self,resources,limits,gate_cap,ref_cap)
    @classmethod
    def promote(cls,M):
        """Exact lift BRC1 with ordinary target-role writes only;
        no new semantics or performance. Explicit persistent bank
        can subsequently extend operations/address state."""
        bank=Bank(M.bank if hasattr(M,"bank")else M.ops)
        D=tuple(M.channels[r.channel].K for r in M.roles);P=tuple(Program(p.nargs,len(p.body)-1,p.body)for p in M.programs);I=tuple(Instance(i)for i in range(len(P)));A=[]
        for i,r in enumerate(M.roles):
            w=r.writer;A.append(Role(r.guard,r.channel,()if w is None else(Write(i,w.key,w.previous,w.retain_all,2),)))
        return cls(M.old,M.channels,D,bank,P,I,A,M.policies,M.mode)

@dataclass(frozen=True)
class Plan:
    role:int
    binding:object
    args:object
    writes:tuple # staged valid/invalid concrete public key effect targets

class Provider:
    """Pure observed public capture/dispatch; no latent value reads.
    Store contains actual latent IDs, shared across namespaces.
    Independent role clocks; one active emitter at each raw byte.
    """
    def __init__(self,M,L,ref_cap=None):
        self.M=M;self.L=L;self.ref_cap=L.handles if ref_cap is None else ref_cap;C=[];P=[];K=0
        if type(self.ref_cap)is not int or self.ref_cap<1:raise ValueError("actual public binding reference cap")
        stamped=[False]*len(M.types);events=[False]*len(M.types);safe=[True]*len(M.types);delay=[1]*len(M.types)
        for r,p in zip(M.roles,M.policies):
            A=tuple(q for b in p.bindings()for q in b.selectors);B=tuple(c for c,z in p.rules if isinstance(c,RLL.Context));V=tuple(w for b in p.bindings()for w in M.instances[b.program].writes+M.instances[b.program].always+M.instances[b.program].missing)+r.fallback
            C.append(any(q.key.content for q in A)or any(w.key.content for w in V)or any(c.needs_current or c.needs_previous for c in B))
            P.append(any(q.previous and q.key.content for q in A)or any(w.previous and w.key.content for w in V)or any(c.needs_previous for c in B))
            K=max((K,getattr(p,"suffix_extent",0),*(c.suffix for c in B)))
            for c in B:
                for q in c.probes:safe[q.namespace]=False # exact count observer
            for b in p.bindings():
                I=M.instances[b.program];T=I.filters or(None,)*len(b.selectors)
                for q,f in zip(b.selectors,T):
                    j=q.namespace
                    if f is not None:stamped[j]=True
                    if isinstance(f,Temporal.PositionTest):events[j]|=f.events;safe[j]=False
                    if q.all_handles:safe[j]=False
                    if isinstance(f,Temporal.Age):delay[j]=max(delay[j],f.lo)
        self.stamped=tuple(stamped);self.has_stamp=any(stamped);self.events=tuple(events);self.delay=tuple(a if b and c else None for a,b,c in zip(delay,stamped,safe))
        self.content=tuple(C);self.prev_content=tuple(P);self.suffix_cap=K;self.reset()
    def reset(self):
        n=len(self.M.roles);self.start=[0]*n;self.prev=[None]*n;self.tape=bytearray();self.base=self.time=0;self.suffix=b""
        self.store=[{}for _ in self.M.types];self.refs=Counter();self.pending=None;self.key_count=self.handle_count=self.key_bytes=self.previous_bytes=0
    def after(self,y,e):
        index(y,256)
        if self.pending is not None:raise AssertionError("actual pending persistent commit")
        self.time+=1
        if self.has_stamp and self.time.bit_length()>self.L.bits:raise Refused("actual temporal position limb cap")
        if self.suffix_cap:
            n=min(self.suffix_cap,len(self.suffix)+1);self.L.capture(self,2*n+1)
            self.previous_bytes+=n-len(self.suffix);self.suffix=(self.suffix+bytes((y,)))[-self.suffix_cap:]
        if any(self.content):self.L.capture(self,1);self.tape.append(y)
        win=None;keybytes=0
        for i in self.M.order:
            R=self.M.roles[i];self.L.work(1+(0 if R.guard is None else len(R.guard.pairs)),0,"actual persistent public guard")
            if not boundary(R.guard,e):continue
            if self.content[i]:
                j=self.start[i]-self.base;self.L.capture(self,2*(len(self.tape)-j)+keybytes);w=bytes(memoryview(self.tape)[j:])
            else:w=b"\0"
            p=self.prev[i];v=w if self.prev_content[i]else b"\0";self.prev[i]=v;self.start[i]=self.time
            self.previous_bytes+=len(v)-(0 if p is None else len(p))
            if win is not None:continue
            b=self.M.policies[i].choose(w,p,self.suffix,e,self.store,self.L);A=None;I=None
            if b is not None:
                I=self.M.instances[b.program];B=[];refs=0
                for j,q in enumerate(b.selectors):
                    a=q.key.key(p if q.previous else w,e);z=self.store[q.namespace].get(a,());f=I.filters[j]if I.filters else None
                    z=Temporal.select(z,f,q.all_handles,self.time,e,self.L,self.ref_cap-refs)
                    if not z:
                        if not I.seeds or I.seeds[j] is None:break
                        B.append(None);refs+=1
                    else:B.append(z);refs+=len(z)
                    if refs>self.ref_cap:raise Refused("actual complete staged argument refs")
                if len(B)==len(b.selectors):A=tuple(B)
            V=R.fallback+(()if I is None else I.always+(I.writes if A is not None else I.missing))
            W=[]
            for f in V:
                k=f.key.key(p if f.previous else w,e);keybytes+=key_extent(k);self.L.capture(self,keybytes);W.append((f,k))
            win=Plan(i,b,A,tuple(W))
        if any(self.content):
            start=min(self.start[i]for i,x in enumerate(self.content)if x);n=start-self.base
            if n:del self.tape[:n];self.base=start
        self.pending=win;self.L.check_provider(self,keybytes)
    def commit(self,R,ref_cap,event):
        P=self.pending
        if P is None:raise AssertionError("actual persistent commit stage")
        # All reads and effects' actual keys captured prebyte. Ordered
        # writes update a private patch; same-address overwrite exact.
        L=self.L;D={};orig={};transient=0;stamp_extra=0;key_extra=sum(key_extent(v)for z,v in P.writes)
        for f,k in P.writes:
            if k==INVALID:continue
            A=(R.target,)if f.kind==2 else R.args[f.ref]if f.kind==0 else(R.locals[f.ref],)
            a=(f.namespace,k)
            first=a not in orig
            if first:orig[a]=self.store[f.namespace].get(k,());D[a]=orig[a]
            old=D[a];n=len(A)+(len(old)if f.append else 0)
            if n>ref_cap or transient+n>ref_cap:raise Refused("actual staged persistent address references")
            # Conservative new tuple payload, including simultaneous
            # old/new staged tuples during replacement.
            transient+=n-(0 if first else len(old))
            if self.stamped[f.namespace]:
                # New address stamp even when A aliases older latent IDs.
                E,size=Temporal.stamp_shape(self.time,event,self.events[f.namespace],L);stamp_extra+=len(A)*size
                L.capture(self,stamp_extra+key_extra)
                new=tuple(Temporal.Stamp(i,self.time,E,size)for i in A)
            else:new=A
            D[a]=(old if f.append else())+new
        delta=Counter();dk=db=dh=dm=0
        for (n,k),a in tuple(D.items()):
            # Actual latest-only interval namespace can discard only
            # provably shadowed history; general full-history fallback.
            cut=Temporal.prune_index(a,self.delay[n],self.time+1,L)
            if cut:
                if transient+len(a)-cut>ref_cap:raise Refused("actual timestamp retention tuple scratch")
                transient-=cut;a=a[cut:];D[(n,k)]=a
            old=orig[(n,k)];delta.subtract(map(Temporal.identity,old));delta.update(map(Temporal.identity,a));dh+=len(a)-len(old)
            if self.stamped[n]:dm+=sum(Temporal.payload(x)for x in a)-sum(Temporal.payload(x)for x in old)
            if not old:dk+=1;db+=key_extent(k)
        if self.key_count+dk>L.keys or self.handle_count+dh>L.handles:raise Refused("actual persistent retained address cap")
        L.capture(self,max(db+max(0,dm),stamp_extra)+key_extra);L.work(sum(len(x)for x in orig.values())+sum(len(x)for x in D.values()),self.handle_count+transient,"actual persistent atomic alias writes")
        dead=set()
        for v,c in delta.items():
            n=self.refs[v]+c
            if n<0:raise AssertionError("actual shared latent reference count")
            if n:self.refs[v]=n
            else:self.refs.pop(v,None);dead.add(v)
        for (n,k),a in D.items():self.store[n][k]=a
        self.key_count+=dk;self.key_bytes+=db;self.handle_count+=dh;self.previous_bytes+=dm;self.pending=None
        dead.update(v for v in R.live if not self.refs[v]);L.check_provider(self)
        return tuple(sorted(dead))

@dataclass(frozen=True)
class Result:
    target:int
    locals:tuple
    live:tuple
    next_id:int
    args:tuple=()

def compile_call(M,P,start,L,gate_cap,ref_cap):
    C=M.channels[M.roles[P.role].channel]
    if type(gate_cap)is not int or gate_cap<1 or type(ref_cap)is not int or ref_cap<1:raise ValueError("actual persistent execution contract")
    if P.binding is None or P.args is None:
        yield RLL.GateUse(Variable(start,C.K,None,prior=C.prior),True,());return Result(start,(),(start,),start+1)
    b=P.binding;I=M.instances[b.program];T=M.programs[I.program];nrefs=sum(1 if a is None else len(a)for a in P.args)
    if nrefs>ref_cap:raise Refused("actual persistent binding reference payload")
    X=[];ids=[];live=set();count=0;current=start;target=None;A=[]
    for j,(q,a)in enumerate(zip(b.selectors,P.args)):
        d=M.types[q.namespace]
        if a is None:
            if nrefs+len(live)+1>ref_cap or count+1>gate_cap:raise Refused("actual missing seed gate/reference cap")
            w=I.seeds[j];t=sum(w);V=Variable(current,d,None,prior=tuple(L.checked(F(x,t))for x in w));current+=1;count+=1;live.add(V.id);a=(V.id,)
            L.work(d+1,nrefs+len(live),"actual missing selector seed")
            yield RLL.GateUse(V,False,())
        A.append(Input(a,d,q.fold))
    B=tuple(A)
    def val(r):
        if r.kind==0:return B[r.index]
        if r.kind==1:return X[r.index]
        return Input((),2,literal=r.index)
    def new(op,args):
        nonlocal count,current
        count+=1
        if count>gate_cap or nrefs+sum(len(a.ids)for a in args)+len(live)>ref_cap:raise Refused("actual persistent variable-arity gate/reference cap")
        L.work(1+sum(len(a.ids)for a in args),nrefs+len(live),"actual persistent invocation")
        A=M.bank.ops[op];V=Variable(current,A.output,A,tuple(args));current+=1;return V
    for j,z in enumerate(T.body):
        if isinstance(z,RLL.New):
            V=new(z.op,tuple(map(val,z.args)));t=j==T.emit;live.add(V.id);X.append(Input((V.id,),V.dim));ids.append(V.id)
            if t:target=V.id
            yield RLL.GateUse(V,t,())
        else:
            a=val(z.seed);old=None
            for h in B[z.bundle].ids:
                V=new(z.op,(a,Input((h,),B[z.bundle].dim)));dead=()if old is None else(old,)
                if old is not None:live.remove(old)
                live.add(V.id);old=V.id;a=Input((V.id,),V.dim);yield RLL.GateUse(V,False,dead)
            if old is None:raise AssertionError("actual nonempty bound scan bundle")
            X.append(a);ids.append(old)
    if target is None:raise AssertionError("actual designated persistent target")
    return Result(target,tuple(ids),tuple(sorted(live)),current,tuple(a.ids for a in B))

class Online:
    def __init__(self,M,resources,L,gate_cap,ref_cap):
        self.M=M;self.L=L;self.gate_cap=gate_cap;self.ref_cap=ref_cap;self.old=M.base.reader(resources)
        if not self.old.exact:self.old.close();raise Refused("actual exact persistent reference needs exact old law")
        self.P=Provider(M,L,ref_cap);self.reset()
    def reset(self):
        self.old.reset();self.P.reset();self.Q=Posterior(self.L);self.next_id=0;self.failed=False
    def check(self):
        if self.failed:raise RuntimeError("persistent observer invalid after refusal, reset/replay")
    def law(self):
        self.check();B=tuple(a for a,b in self.old.weights());p=self.P.pending
        if p is None:return B
        Q=self.Q.clone();C=self.M.channels[self.M.roles[p.role].channel]
        for g in compile_call(self.M,p,self.next_id,self.L,self.gate_cap,self.ref_cap):
            if g.target:return C.decode_row(B,Q.predict(g.V),self.L)
            if Q.step(g.V,(F(1),)*g.V.dim)!=1:raise AssertionError("actual proper pretarget latent gate")
            Q.drop(g.drop_after)
        raise AssertionError("actual persistent emission")
    def greedy(self):
        B=self.law();return min(range(256),key=lambda y:(-B[y],y))
    def observe(self,y):
        self.check();index(y,256);p=self.P.pending;e=self.old.event(y);L=self.L
        try:
            if p is None:
                a,b=self.old.observe(y)
                if a!=b:raise AssertionError("actual exact old target")
                self.P.after(y,e);return a
            Q=self.Q.clone();C=self.M.channels[self.M.roles[p.role].channel];B=tuple(a for a,b in self.old.weights());w=C.exact_unary(B,y,L);it=compile_call(self.M,p,self.next_id,L,self.gate_cap,self.ref_cap);r=None
            while True:
                try:g=next(it)
                except StopIteration as ex:R=ex.value;break
                if g.target:
                    if self.M.mode:
                        A=Q.clone();r=A.step(g.V,w);v=neutral_control_unary(C,w,self.M.mode,L)
                        if Q.step(Variable(g.V.id,C.K,None,prior=C.prior),v)!=1:raise AssertionError("actual detached persistent emission")
                    else:r=Q.step(g.V,w)
                    if r<=0:raise AssertionError("actual positive persistent emitted reserve")
                elif Q.step(g.V,(F(1),)*g.V.dim)!=1:raise AssertionError("actual proper persistent internal gate")
                Q.drop(g.drop_after)
            if r is None:raise AssertionError("actual persistent emitted byte")
            a,b=self.old.observe(y)
            if a!=b:raise AssertionError("actual exact old target")
            Q.drop(self.P.commit(R,self.ref_cap,e));self.next_id=R.next_id;self.P.after(y,e);self.Q=Q;z=L.mul(a,r)
            if not 0<z<=1:raise AssertionError("actual persistent proper target")
            return z
        except BaseException:self.failed=True;raise
    def close(self):self.old.close()

@dataclass(frozen=True)
class Source:
    doc:int
    pos:int
    gate:object
    role:object
    byte:object
    drop:tuple
    program:object=None # physically selected emitted program ID, absent fallback

def source_gates(M,S,L,gate_cap,ref_cap):
    """Complete actual public schedule before any neutral/candidate
    inference; a gate=None row is a pure atomic lifetime event."""
    if M.old!=S.old_cp:raise ValueError("actual same old persistent source")
    P=Provider(M,L,ref_cap);events=0
    for d,Z in enumerate(S.raw):
        P.reset();n=0
        for k,y in enumerate(Z):
            t=S.O[d]+k;p=P.pending;e=S.event(t)
            if p is not None:
                it=compile_call(M,p,n,L,gate_cap,ref_cap)
                while True:
                    try:g=next(it)
                    except StopIteration as ex:R=ex.value;break
                    yield Source(d,t,g.V,p.role if g.target else None,y if g.target else None,g.drop_after,M.instances[p.binding.program].program if g.target and p.binding is not None and p.args is not None else None)
                yield Source(d,t,None,None,None,P.commit(R,ref_cap,e));n=R.next_id
            P.after(y,e);events+=1;L.work(1,0,"actual complete persistent source")
    if events!=S.N:raise AssertionError("actual full persistent raw schedule")

def source_partition(M,gates,unary,L,side=0):
    if side not in(-1,0,1)or M.mode and side:raise Refused("actual detached directed persistent needs its own certified interval")
    d=-1;Q=None
    for r in gates:
        if r.doc!=d:d=r.doc;Q=Posterior(L)
        if r.gate is None:Q.drop(r.drop);continue
        V=r.gate
        if r.role is None:
            if Q.step(V,(F(1),)*V.dim)!=1:raise AssertionError("actual proper persistent internal")
        else:
            C=M.channels[M.roles[r.role].channel];I=tuple(tuple(map(L.checked,x))for x in unary(r,C))
            if len(I)!=C.K or any(not 0<=a<=b<=L.div(1,p)or side==0 and a!=b for (a,b),p in zip(I,C.prior)):raise ValueError("actual directed persistent broad emission")
            w=tuple(a if side<=0 else b for a,b in I)
            if M.mode:
                A=Q.clone();z=A.step(V,w);v=neutral_control_unary(C,w,M.mode,L)
                if Q.step(Variable(V.id,C.K,None,prior=C.prior),v)!=1:raise AssertionError("actual detached persistent target")
            else:z=Q.step(V,w)
            yield z
            if not z:return
        Q.drop(r.drop)

