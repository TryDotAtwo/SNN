"""BPX1: typed conditional program overlay on the ACTUAL old causal
provider's public timestamp ports. Old ROP checkpoint contains its
address/age/mask policy ONCE; no duplicate leaf or key dictionary.

Each eligible observed target is one latent role; every external
timestamp reference aliases the SAME draw across all old keys/calls.
Arbitrary shared New/Scan program and explicit missing seed; internal
transient gates exact. General persistent internal writes remain BPM1.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from array import array
from causal_native_package import u,blob,Reader as Code,finish,index
from predictive_state_operations import Refused
from latent_role_program import read_flag,Op
from broad_categorical_roles import Posterior,Variable,neutral_control_unary,row_tickets
from persistent_broad_roles import Bank,Program,Instance,Plan,Role,Source,compile_call,check_type,source_partition
from role_old_law import old_definition
import role_operator_library as RLL

LATEST=0;PREVIOUS=1;RETAINED=2

@dataclass(frozen=True)
class Port:
    port:int # actual selected latest, immediate previous, retained eligible list
    all_handles:bool=False
    fold:object=None
    def __post_init__(self):
        if type(self.port)is not int or self.port not in(LATEST,PREVIOUS,RETAINED)or type(self.all_handles)is not bool or self.fold is not None and not isinstance(self.fold,RLL.Fold):raise ValueError("actual old causal provider port")
    @property
    def namespace(self):return 0 # shared actual emitted role carrier
    def wire(self):return bytes((self.port,self.all_handles))+(b"\0"if self.fold is None else b"\1"+blob(self.fold.wire()))
    @classmethod
    def read(cls,R):return cls(R.raw(1)[0],read_flag(R),RLL.Fold.read(R.blob())if read_flag(R)else None)

@dataclass(frozen=True)
class Call:
    program:int
    selectors:tuple
    seeds:tuple=()
    def __post_init__(self):
        A=tuple(self.selectors);S=tuple(None if x is None else row_tickets(x)for x in self.seeds)
        if type(self.program)is not int or self.program<0 or any(not isinstance(x,Port)for x in A)or S and len(S)!=len(A):raise ValueError("actual bound external program")
        object.__setattr__(self,"selectors",A);object.__setattr__(self,"seeds",S if any(x is not None for x in S)else())
    def wire(self):
        return u(self.program)+u(len(self.selectors))+b"".join(x.wire()for x in self.selectors)+u(len(self.seeds))+b"".join(b"\0"if x is None else b"\1"+u(len(x))+b"".join(map(u,x))for x in self.seeds)
    @classmethod
    def read(cls,w):
        R=Code(w);p=R.uint();A=tuple(Port.read(R)for _ in range(R.uint()));S=tuple(tuple(R.uint()for _ in range(R.uint()))if read_flag(R)else None for _ in range(R.uint()));X=cls(p,A,S);finish(R,X.wire());return X

class Model:
    def __init__(self,old,bank,programs,calls,default=None,dispatch=(),key_mode=0,mode=0):
        self.old=old;self.bank=bank;self.programs=tuple(programs);self.calls=tuple(calls);self.default=default;self.dispatch=tuple(sorted(dispatch));self.key_mode=key_mode;self.mode=mode
        D=old_definition(old)
        if D.kind!="rop"or D.model.wire()!=old:raise ValueError("actual installed old ROP public provider")
        self.base=D;self.provider=D.model;C=D.model.channel;self.channels=(C,);self.types=(C.K,);self.roles=(Role(None,0),)
        if not isinstance(bank,Bank)or any(not isinstance(p,Program)for p in self.programs)or any(not isinstance(c,Call)for c in self.calls)or type(key_mode)is not int or key_mode not in(0,1)or type(mode)is not int or mode not in(0,1,2)or len({k for k,i in self.dispatch})!=len(self.dispatch):raise ValueError("actual typed external role model")
        def callid(i):
            if i is not None:index(i,len(self.calls))
        callid(default)
        for k,i in self.dispatch:
            if type(k)is not bytes or not k:raise ValueError("actual public provider prefix")
            callid(i)
        self._dispatch=dict(self.dispatch);self.instances=tuple(Instance(c.program,seeds=c.seeds)for c in self.calls)
        for c in self.calls:
            check_type(self.programs[index(c.program,len(self.programs))],bank.ops,c.selectors,self.types,C.K)
            if any(x is not None and len(x)!=C.K for x in c.seeds):raise ValueError("actual missing external carrier seed type")
        self.previous=any(q.port==PREVIOUS for c in self.calls for q in c.selectors);self.all_port=any(q.port==RETAINED for c in self.calls for q in c.selectors)
    def choose(self,recipe,prev):
        x=u(recipe);y=bytes((prev,));k=x+y if self.key_mode==0 else y+x
        for i in range(len(k),0,-1):
            if k[:i]in self._dispatch:return self._dispatch[k[:i]]
        return self.default
    def wire(self):
        def c(i):return u(0 if i is None else i+1)
        return b"BPX1"+blob(self.old)+bytes((self.mode,self.key_mode))+blob(self.bank.wire())+u(len(self.programs))+b"".join(blob(p.wire())for p in self.programs)+u(len(self.calls))+b"".join(blob(x.wire())for x in self.calls)+c(self.default)+u(len(self.dispatch))+b"".join(blob(k)+c(i)for k,i in self.dispatch)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"BPX1":raise ValueError("actual external provider checkpoint")
        old=R.blob();m,k=R.raw(1)[0],R.raw(1)[0];B=Bank.read(R.blob());P=tuple(Program.read(R.blob())for _ in range(R.uint()));C=tuple(Call.read(R.blob())for _ in range(R.uint()))
        def q():
            x=R.uint();return x-1 if x else None
        d=q();A=tuple((R.blob(),q())for _ in range(R.uint()));X=cls(old,B,P,C,d,A,k,m);finish(R,X.wire());return X
    @classmethod
    def simple(cls,old,op,mode=0):
        """Actual shared one-port operation offer (not a fixed
        operation family; arbitrary Op table/sparse)."""
        if not isinstance(op,Op)or op.n!=1:raise ValueError("actual one external argument operation")
        B=Bank(RLL.FunctionBank((),(RLL.Function(1,0,op),)));P=Program(1,0,(RLL.New(0,(RLL.Ref(0,0),)),))
        return cls(old,B,(P,),(Call(0,(Port(LATEST),)),),0,mode=mode)
    def with_mode(self,m):return Model(self.old,self.bank,self.programs,self.calls,self.default,self.dispatch,self.key_mode,m)
    def reader(self,resources,L,gate_cap,ref_cap):return Online(self,resources,L,gate_cap,ref_cap)

@dataclass(frozen=True)
class Frame:
    t:int
    recipe:int
    prev:int # 0/1 observed public group, 2 none
    ports:tuple # (selected latest timestamps, previous, retained eligible)
    born:bool

def frame_online(M,control,L):
    R=M.provider;t=control.depth;leaf=R.base.leaf(control.history);a=R.R[leaf]if t>=R.warmup else None;rid=R.ids[leaf]if a is not None else 0;prev=2 if control.prev is None else control.prev
    A=()
    if a is not None:
        key=R.addresses[leaf];Q=control.memory[key];Z=[]
        for p,g in Q if M.all_port else reversed(Q):
            age=t-p;L.work(1,0,"actual old provider eligible timestamp")
            if age>=a.lo:
                if a.hi is None or age<=a.hi:
                    if len(Z)>=L.handles:raise Refused("actual eligible external role references")
                    Z.append(p)
                if not M.all_port:break
        A=tuple(Z)
    p=(t-1,)if M.previous and t-1>=R.write_start else()
    return Frame(t,rid,prev,(A[-1:],p,A),t>=R.write_start)

class SharedProvider:
    """Observe the ONE actual old ROP reader's public memory delta.
    No separate address table or guessed retention. Only actually
    touched old ancestor queues inspected. Previous role retention
    is explicit consumer port and separately counted.
    """
    def __init__(self,M,control,L):
        if control.M is not M.provider and control.M.wire()!=M.old:raise ValueError("actual same old provider instance")
        self.M=M;self.control=control;self.L=L;self.refs=Counter();self.previous=None
    def reset(self):self.refs.clear();self.previous=None
    def frame(self):return frame_online(self.M,self.control,self.L)
    def before(self):
        c=self.control;M=self.M.provider;t=c.depth;A={};refs=0
        if t>=M.write_start:
            k=M.base.leaf(c.history)
            while True:
                if k in c.memory:
                    Q=c.memory[k];refs+=len(Q)
                    if refs>self.L.handles:raise Refused("actual old provider delta snapshot references")
                    self.L.work(len(Q)+1,refs,"actual touched old provider queue");A[k]=tuple(x for x,g in Q)
                if not k:break
                k=M.base.parent[k]
        return t,A
    def after(self,snapshot):
        t,A=snapshot;c=self.control;M=self.M
        if c.depth!=t+1:raise ValueError("actual single old observer commit")
        D=Counter()
        for k,Q in A.items():
            R=tuple(x for x,g in c.memory[k]);D.subtract(Q);D.update(R)
        if M.previous:
            if self.previous is not None:D[self.previous]-=1
            self.previous=t if t>=M.provider.write_start else None
            if self.previous is not None:D[t]+=1
        dead=[]
        for p,n in D.items():
            z=self.refs[p]+n
            if z<0:raise AssertionError("actual old timestamp reference count")
            if z:self.refs[p]=z
            else:self.refs.pop(p,None);dead.append(p)
        if len(self.refs)>self.L.handles:raise Refused("actual retained external role timestamps")
        return bool(self.refs[t]),tuple(p for p in sorted(dead)if p!=t)

class Handles:
    def __init__(self,L):self.L=L;self.H={}
    def plan(self,M,f,ref_cap):
        i=M.choose(f.recipe,f.prev);b=None;A=None;refs=0
        if i is not None:
            c=M.calls[i];Q=[]
            for j,q in enumerate(c.selectors):
                z=f.ports[q.port]
                z=z if q.all_handles else z[-1:]
                if not z:
                    if not c.seeds or c.seeds[j]is None:break
                    Q.append(None);refs+=1
                else:
                    if refs+len(z)>ref_cap:raise Refused("actual staged external argument refs")
                    if any(p not in self.H for p in z):raise ValueError("actual old provider requested unretained role")
                    Q.append(tuple(self.H[p]for p in z));refs+=len(z)
                if refs>ref_cap:raise Refused("actual staged external seed refs")
            if len(Q)==len(c.selectors):
                 # compile_call consumes .selectors; external ports
                # have actual namespace=0 and Fold semantics.
                b=Bound(i,c.selectors);A=tuple(Q)
        return Plan(0,b,A,())
    def commit(self,t,R,keep,dead):
        D=[]
        for p in dead:
            if p not in self.H:raise ValueError("actual removed prior latent timestamp")
            D.append(self.H.pop(p))
        if keep:
            if t in self.H:raise ValueError("actual fresh external role timestamp")
            if len(self.H)>=self.L.handles:raise Refused("actual retained external handle cap")
            self.H[t]=R.target
        D.extend(v for v in R.live if not keep or v!=R.target)
        return tuple(sorted(set(D)))

@dataclass(frozen=True)
class Bound:
    program:int # external Call/Instance ID, not local Program ID
    selectors:tuple

class Online:
    def __init__(self,M,resources,L,gate_cap,ref_cap):
        self.M=M;self.L=L;self.gate_cap=gate_cap;self.ref_cap=ref_cap;self.old=M.base.reader(resources)
        if not self.old.exact:self.old.close();raise Refused("actual exact external reference needs exact old law")
        try:self.P=SharedProvider(M,self.old.control,L);self.reset()
        except BaseException:self.old.close();raise
    def reset(self):self.old.reset();self.P.reset();self.H=Handles(self.L);self.Q=Posterior(self.L);self.next_id=0;self.failed=False
    def check(self):
        if self.failed:raise RuntimeError("actual external observer invalid, reset/replay")
    def law(self):
        self.check();B=tuple(a for a,b in self.old.weights());f=self.P.frame()
        if not f.born:return B
        Q=self.Q.clone();L=self.L;p=self.H.plan(self.M,f,self.ref_cap)
        for g in compile_call(self.M,p,self.next_id,L,self.gate_cap,self.ref_cap):
            if g.target:return self.M.channels[0].decode_row(B,Q.predict(g.V),L)
            if Q.step(g.V,(F(1),)*g.V.dim)!=1:raise AssertionError("actual proper external pretarget gate")
            Q.drop(g.drop_after)
        raise AssertionError("actual external emitted gate")
    def observe(self,y):
        self.check();index(y,256);L=self.L;f=self.P.frame();s=self.P.before()
        try:
            if not f.born:
                a,b=self.old.observe(y);keep,dead=self.P.after(s)
                if a!=b or keep or dead:raise AssertionError("actual old provider prebirth")
                return a
            p=self.H.plan(self.M,f,self.ref_cap);C=self.M.channels[0];B=tuple(a for a,b in self.old.weights());w=C.exact_unary(B,y,L);Q=self.Q.clone();it=compile_call(self.M,p,self.next_id,L,self.gate_cap,self.ref_cap);r=None
            while True:
                try:g=next(it)
                except StopIteration as ex:R=ex.value;break
                if g.target:
                    if self.M.mode:
                        A=Q.clone();r=A.step(g.V,w);v=neutral_control_unary(C,w,self.M.mode,L)
                        if Q.step(Variable(g.V.id,C.K,None,prior=C.prior),v)!=1:raise AssertionError("actual detached external target")
                    else:r=Q.step(g.V,w)
                    if r<=0:raise AssertionError("actual positive external reserve")
                elif Q.step(g.V,(F(1),)*g.V.dim)!=1:raise AssertionError("actual proper external internal gate")
                Q.drop(g.drop_after)
            if r is None:raise AssertionError("actual external target")
            a,b=self.old.observe(y);keep,dead=self.P.after(s)
            if a!=b:raise AssertionError("actual exact old target")
            Q.drop(self.H.commit(f.t,R,keep,dead));self.Q=Q;self.next_id=R.next_id;z=L.mul(a,r)
            if not 0<z<=1:raise AssertionError("actual proper external byte law")
            return z
        except BaseException:self.failed=True;raise
    def greedy(self):
        B=self.law();return min(range(256),key=lambda i:(-B[i],i))
    def close(self):self.old.close()

def source_gates(M,S,packet,L,gate_cap,ref_cap,physical=None):
    """Exact closed FIT graph using the ALREADY verified selected
    old provider parent packet. No new old observer/addr replay.
    Offline future last-use only for factor lifetime, not prediction.
    RETAINED list requests need corresponding actual complete port
    packet or direct old provider replay; no fabricated history.
    """
    if M.old!=S.old_cp or M.all_port:raise Refused("actual selected-parent packet scope or retained-list request")
    raw=getattr(S.tape,"raw",None);O=tuple(S.O);N=S.N
    if callable(getattr(packet,"require_complete",None)):packet.require_complete()
    if callable(getattr(packet,"bind",None)):packet.bind(M.old,raw,O)
    if packet.cp!=M.old or packet.raw is not raw or tuple(packet.O)!=O or len(packet.remote)!=N:raise ValueError("actual immutable same source parent packet")
    inactive=packet.inactive;missing=packet.missing;R=M.provider;Z=packet.remote
    if N>=1<<32 or array("I").itemsize!=4:raise Refused("actual uint32 offline last-use geometry")
    if physical is not None:physical.admit(4*N)
    if N>L.cells:raise Refused("actual explicit offline last-use named cap")
    last=array("I",[0])*N
    # One exact prepass over actual selected timestamp identities;
    # future used only to drop after last use in this fixed source.
    for d,(a,b)in enumerate(zip(O,O[1:])):
        for t in range(a,b):
            p=int(Z[t]);L.work(1,N,"actual parent last-use")
            if p not in(inactive,missing):
                if not a+R.write_start<=p<t:raise ValueError("actual earlier same-doc selected timestamp")
                last[p]=t
            if M.previous and t-1>=a+R.write_start:last[t-1]=t
    for d,(a,b)in enumerate(zip(O,O[1:])):
        H=Handles(L);next_id=0
        for t in range(a,b):
            i=t-a;p=int(Z[t]);leaf,y=S.tape.docs[d][i];recipe=R.ids[leaf]if i>=R.warmup else 0
            if (p==inactive)!=(recipe==0):raise ValueError("actual old recipe packet activation")
            if p not in(inactive,missing):
                q=R.R[leaf];age=t-p
                if age<q.lo or q.hi is not None and age>q.hi:raise ValueError("actual old source age relation")
            if i<R.write_start:continue
            prev=2 if not i else (R.mask>>S.raw[d][i-1])&1;A=()if p in(inactive,missing)else(p,);B=(t-1,)if M.previous and t-1>=a+R.write_start else()
            f=Frame(t,recipe,prev,(A,B,()),True);P=H.plan(M,f,ref_cap);it=compile_call(M,P,next_id,L,gate_cap,ref_cap)
            while True:
                try:g=next(it)
                except StopIteration as ex:Q=ex.value;break
                yield Source(d,t,g.V,0 if g.target else None,y if g.target else None,g.drop_after,M.calls[P.binding.program].program if g.target and P.binding is not None else None)
            dead=tuple(x for x in sorted(set(A+B))if last[x]==t)
            yield Source(d,t,None,None,None,H.commit(t,Q,last[t]>t,dead));next_id=Q.next_id
        if H.H:raise AssertionError("actual closed source last-use coverage")

