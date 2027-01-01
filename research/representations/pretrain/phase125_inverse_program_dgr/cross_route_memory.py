"""XCL1: actual typed deterministic shared-state controller composition.

Reuse installed MTX1 CoverEngine modules (MOP1 body default) and the
fixed old PST public trajectory. Explicit typed register/namespace
bindings may alias across arbitrary routes; pre-byte proper readouts
all see the common prestate; post-byte effects execute in actual
serialized order, staged read-after-write, commit once. Silent effect
modules have ticket zero but still execute. No implicit independence,
no hand-coded semantic parser, and no latent sampled state.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from functools import reduce
from math import gcd
from itertools import chain
from types import MappingProxyType
from causal_native_package import u,blob,Reader as Code,finish,index,Law,NAT,BYTES,BOOL,Q,LAW
from pst_memory_bridge import CoverEngine,Gate,Prefix,Schema
from predictive_state_operations import Model as PST,ticks,Refused
from pst_structured_memory_model import Body,expand,event
from dynamic_edit_compiler import ABSENT,Menu
from causal_state_patch import State,StateAccess,PatchKernel,Bank,Run
from causal_transition_delta import Monoid
from causal_segment_compiler import Grammar
from pst_causal_adapter import Bridge
from event_effect_patch_adapter import Start,Use,LOG,CandidateScore

SCHEDULE=('cross','schedule');RESERVE=('cross','reserve')
def _inst(i,k):return ('cross','instance',i,k)
def _def(p,k):return ('cross','definition',p,k)
def _param(p,k):return ('cross','parameter',p,k)

def reusable_docs(docs):
    D=tuple(docs)
    if any(iter(x)is x for x in D):raise ValueError('immutable reusable per-document actual Use view required')
    return D

class Module:
    """Trusted installed canonical payload loader yields actual typed
    engine, ordered actual reset assignments, immutable local parameter
    map. No callable or unknown semantics loaded from arbitrary CP bytes.
    Custom semantic sorts share only if registry type/validator tokens
    prove exact identical canonical equality semantics."""
    def __init__(self,payload,engine,initial,params):
        if type(payload)is not bytes or type(engine)is not CoverEngine or not engine.continuous:raise ValueError('actual continuous typed module')
        if engine.ABSENT is not ABSENT:raise ValueError('same exact shared absence sentinel')
        self.payload=payload;self.engine=engine;self.initial=tuple(initial);self.params=MappingProxyType(dict(params));self.schema=engine.E
        for k,v in self.initial:hash(k);hash(v)
        for k,v in self.params.items():hash(k);hash(v)

def mop_payload(B):return b'MOPB'+Body(B.guard,B.expr,B.key,B.writer,Gate(1,1)).structural()

def mop_module(payload):
    if not payload.startswith(b'MOPB'):raise ValueError('unknown installed typed module ABI')
    B=Body.read(payload[4:]+Gate(1,1).wire())
    if mop_payload(B)!=payload:raise ValueError('actual canonical MOP module payload')
    C,init,param=expand(B)
    # Existing MOP typed expansion used a local absence token. Rebuild
    # only its CoverEngine wrapper, no change to actual MTX1 code/ops.
    E=CoverEngine(C.P,C.E,ABSENT,C.continuous)
    D=getattr(param,'__self__',None)
    if not isinstance(D,dict):raise ValueError('actual installed MOP immutable parameter map ABI')
    return Module(payload,E,tuple(sorted(init(),key=lambda x:x[0])),D)

class Registry:
    """Exact payload identity memo, optional caller-provided installed
    module loader. Different payloads are NOT merged just because an
    observed output agrees. Cache cost accounted separately by caller."""
    def __init__(self,loader=mop_module):self.loader=loader;self.D={}
    def decode(self,p):
        if type(p)is not bytes:raise ValueError('actual module payload')
        z=self.D.get(p)
        if z is None:
            z=self.loader(p)
            if not isinstance(z,Module)or z.payload!=p:raise ValueError('actual canonical registered module')
            self.D[p]=z
        return z

def sort_token(S,t):
    if t in (NAT,BYTES,BOOL,Q,LAW):return ('builtin',t)
    if type(t)is tuple and len(t)==2 and t[0]=='option':return ('option',sort_token(S,t[1]))
    if t not in S.validators:raise ValueError('installed canonical custom sort required')
    z=S.validators[t];hash(z);return ('custom',t,z)

@dataclass(frozen=True)
class Binding:
    regs:tuple;spaces:tuple
    def __post_init__(self):
        R=tuple(self.regs);S=tuple(self.spaces)
        if any(type(i)is not int or i<0 for i in R+S):raise ValueError('actual typed opaque binding ID')
        object.__setattr__(self,'regs',R);object.__setattr__(self,'spaces',S)

@dataclass(frozen=True)
class Instance:
    payload:bytes;binding:Binding;ticket:int
    def __post_init__(self):
        if type(self.payload)is not bytes or not isinstance(self.binding,Binding)or type(self.ticket)is not int or self.ticket<0:raise ValueError('actual cross-route instance')

class Model:
    def __init__(self,old_cp,instances,base_ticket=1,registry=None):
        if type(old_cp)is not bytes or type(base_ticket)is not int or base_ticket<1:raise ValueError('actual old CP/positive base ticket')
        self.old_cp=old_cp;self.M=PST.read(old_cp);self.registry=registry or Registry()
        if self.M.wire()!=old_cp:raise ValueError('canonical actual old PST')
        A=tuple(instances);R={};S={};RT={};ST={};B=[]
        # Register and namespace IDs are opaque, accessible only via
        # local indices. First-use global renaming is exact; route
        # ORDER is never reordered (serial shared-state semantics).
        for a in A:
            if not isinstance(a,Instance):raise ValueError('actual instance')
            m=self.registry.decode(a.payload);X=m.schema;k=a.binding
            if len(k.regs)!=len(X.reg)or len(k.spaces)!=len(X.spaces):raise ValueError('actual binding arity')
            def bind(ids,types,D,T):
                out=[]
                for i,t in zip(ids,types):
                    if i in T and T[i]!=t:raise ValueError('incompatible cross-route typed alias')
                    T[i]=t;out.append(D.setdefault(i,len(D)))
                return tuple(out)
            x=bind(k.regs,tuple(sort_token(X,t)for t in X.reg),R,RT)
            y=bind(k.spaces,tuple(tuple(sort_token(X,t)for t in z)for z in X.spaces),S,ST)
            B.append(Instance(a.payload,Binding(x,y),a.ticket))
        g=reduce(gcd,(x.ticket for x in B),base_ticket);self.b=base_ticket//g;self.I=tuple(Instance(x.payload,x.binding,x.ticket//g)for x in B)
        self.payloads=tuple(sorted({x.payload for x in self.I}));self._parameters=None
    def wire(self):
        if not self.I:return self.old_cp
        D={p:i for i,p in enumerate(self.payloads)};z=b'XCL1'+blob(self.old_cp)+u(self.b)+u(len(self.payloads))+b''.join(map(blob,self.payloads))+u(len(self.I))
        for x in self.I:
            a=x.binding;z+=u(D[x.payload])+u(x.ticket)+u(len(a.regs))+b''.join(map(u,a.regs))+u(len(a.spaces))+b''.join(map(u,a.spaces))
        return z
    @classmethod
    def read(cls,w,registry=None):
        if not w.startswith(b'XCL1'):return cls(w,(),1,registry)
        R=Code(w);R.raw(4);old=R.blob();b=R.uint();D=tuple(R.blob()for _ in range(R.uint()));A=[]
        for _ in range(R.uint()):
            j=R.uint();index(j,len(D));v=R.uint();x=tuple(R.uint()for _ in range(R.uint()));y=tuple(R.uint()for _ in range(R.uint()));A.append(Instance(D[j],Binding(x,y),v))
        X=cls(old,A,b,registry);finish(R,X.wire());return X
    def parameters(self):
        if self._parameters is not None:return self._parameters
        D={SCHEDULE:tuple(range(len(self.I))),RESERVE:self.b}
        for i,a in enumerate(self.I):
            D[_inst(i,'payload')]=a.payload;D[_inst(i,'binding')]=a.binding;D[_inst(i,'ticket')]=a.ticket
        for p in self.payloads:
            m=self.registry.decode(p);D[_def(p,'module')]=m;D.update({_param(p,k):v for k,v in m.params.items()})
        self._parameters=MappingProxyType(D);return self._parameters
    def alias_components(self):
        """All-history static disjoint-state sufficient partition.
        Namespace overlap conservatively joins even if specific keys
        never collide. Actual source trace cert can be much sharper.
        This assumes no module access to another route's state outside
        explicit bound access; outer immutable parameter reads are okay.
        """
        p=list(range(len(self.I)));D={}
        def find(i):
            while p[i]!=i:p[i]=p[p[i]];i=p[i]
            return i
        def union(a,b):
            a=find(a);b=find(b)
            if a!=b:p[max(a,b)]=min(a,b)
        for i,x in enumerate(self.I):
            for k in tuple(('register',a)for a in x.binding.regs)+tuple(('cell',a)for a in x.binding.spaces):
                if k in D:union(i,D[k])
                else:D[k]=i
        C=defaultdict(list)
        for i in range(len(p)):C[find(i)].append(i)
        return tuple(tuple(x)for x in C.values())
    def dead_components(self):
        """Structural proposal: zero-output disconnected state groups.
        Safe law removal ONLY when retained module parameter access
        does not observe deleted instance/ticket/schedule identities.
        Explicit outer-reference-capable modules require actual trace
        check or complete all-history no-outer-read proof. MOP default
        installed grammar has no such access. No no-match deletion on
        shared state. Actual code is separately repriced.
        """
        return tuple(C for C in self.alias_components()if not any(self.I[i].ticket for i in C))
    def mop_control(self):
        """Strong actual same-law comparator if all default MOP routes
        have distinct local register/space slots AND no cross-route
        state aliases. MOP payload has no outer parameter port reads.
        Duplicate identical structures may sum odds as one head; zero
        route effects are invisible here only. Otherwise no control
        claimed, even if a source matches by chance."""
        from mop_operation_library import pack
        if any(len(set(x.binding.regs))!=len(x.binding.regs)or len(set(x.binding.spaces))!=len(x.binding.spaces)for x in self.I)or any(len(q)>1 for q in self.alias_components()):return None
        if any(not x.payload.startswith(b'MOPB')for x in self.I)or self.registry.loader is not mop_module:return None
        D={};R={}
        for x in self.I:
            if not x.ticket:continue
            B=Body.read(x.payload[4:]+Gate(1,1).wire());k=B.structural();D[k]=B;R[k]=R.get(k,F(0))+F(x.ticket,self.b)
        return pack(self.old_cp,tuple((D[k],r)for k,r in R.items()))
    def reader(self):return Online(self)

class Bound:
    """Actual existing MTX1 local register/space access mapped to one
    explicit global typed state. Arbitrary dynamic key equality and
    read-after-write are preserved. All reads/writes go through A.
    Whole local snapshot uses tracked whole global snapshot fallback.
    """
    def __init__(self,A,m,binding,read_only=False):self.A=A;self.S=m.schema;self.B=binding;self.ro=read_only
    def key(self,k):
        if type(k)is not tuple or not k:raise ValueError('actual local typed state address')
        if k[0]=='register' and len(k)==2:
            i=k[1];index(i,len(self.B.regs));return ('register',self.B.regs[i]),self.S.reg[i]
        if k[0]=='cell' and len(k)==3:
            i=k[1];index(i,len(self.B.spaces));a,b=self.S.spaces[i];key=self.S.check(a,k[2]);hash(key);return ('cell',self.B.spaces[i],key),b
        raise ValueError('actual local register/key namespace address')
    def __call__(self,k):
        q,t=self.key(k);x=self.A(q);return x if x is ABSENT else self.S.check(t,x)
    def set(self,k,v):
        if self.ro:raise ValueError('pure pre-byte readout cannot write')
        q,t=self.key(k);x=self.S.check(t,v);hash(x);self.A.set(q,x)
    def delete(self,k):
        if self.ro:raise ValueError('pure pre-byte readout cannot delete')
        q,t=self.key(k);self.A.delete(q)
    def charge(self,n):self.A.charge(n)
    def snapshot(self):
        z=self.A.snapshot();D={};R=defaultdict(list);S=defaultdict(list)
        for i,j in enumerate(self.B.regs):R[j].append(i)
        for i,j in enumerate(self.B.spaces):S[j].append(i)
        for k,v in z.items:
            if k[0]=='register':
                for i in R.get(k[1],()):D[('register',i)]=v
            elif k[0]=='cell':
                for i in S.get(k[1],()):D[('cell',i,k[2])]=v
        return State(D)

def local(A,param,i,read_only=False):
    p=param(_inst(i,'payload'));b=param(_inst(i,'binding'));m=param(_def(p,'module'))
    if not isinstance(m,Module)or m.payload!=p or not isinstance(b,Binding):raise ValueError('actual decoded typed instance')
    def get(k):
        # Explicit installed outer gate port, not hidden state access.
        # A module may read it; gate-independent profile must deny it.
        if k==('outer','reserve'):return param(RESERVE)
        if k==('outer','self_ticket'):return param(_inst(i,'ticket'))
        if type(k)is tuple and len(k)==3 and k[:2]==('outer','ticket'):return param(_inst(k[2],'ticket'))
        return param(_param(p,k))
    return m,Bound(A,m,b,read_only),get

def start_one(A,param,i):
    m,B,get=local(A,param,i)
    for k,v in m.initial:
        if v is ABSENT:B.delete(k)
        else:B.set(k,v)

def read_one(A,param,i,prefix,base):
    m,B,get=local(A,param,i,True);return m.engine.native_offer(B,get,prefix,base)

def effect_one(A,param,i,e):
    m,B,get=local(A,param,i);m.engine.advance(B,get,e)

def start_all(A,param):
    for i in param(SCHEDULE):start_one(A,param,i)

def heads(A,param,prefix,base):
    b=param(RESERVE)
    if type(b)is not int or b<1:raise ValueError('actual common positive reserve')
    H=[]
    for i in param(SCHEDULE):
        a=param(_inst(i,'ticket'))
        if type(a)is not int or a<0:raise ValueError('actual native ticket')
        if not a:continue # effects still active after byte
        Q0=read_one(A,param,i,prefix,base)
        if Q0 is not None:H.append((a,Q0))
    return b,tuple(H),b+sum(a for a,q in H)

def target(A,param,prefix,base,y):
    b,H,z=heads(A,param,prefix,base);return (b*base.prob(y)+sum((a*q.prob(y)for a,q in H),F(0)))/z

def advance_all(A,param,e):
    for i in param(SCHEDULE):effect_one(A,param,i,e)

class Mutable:
    """Streamed general fallback: actual ordered writes stage in sparse
    overlay, commit once. Source guard compiler uses StateAccess instead.
    Failure does not silently turn into absent or partially commit."""
    def __init__(self,D,meter=None,records=None):self.D=D;self.P={};self.W=meter;self.records=records
    def charge(self,n):
        if self.W is not None:self.W.charge(n,(self.records or 0)+len(self.D)+len(self.P),'cross_route_direct')
    def __call__(self,k):self.charge(1);return self.P[k]if k in self.P else self.D.get(k,ABSENT)
    def set(self,k,v):self.charge(1);hash(k);hash(v);self.P[k]=v
    def delete(self,k):self.set(k,ABSENT)
    def snapshot(self):
        self.charge(len(self.D)+len(self.P));X=dict(self.D)
        for k,v in self.P.items():
            if v is ABSENT:X.pop(k,None)
            else:X[k]=v
        return State(X)
    def commit(self):
        self.charge(len(self.P))
        for k,v in self.P.items():
            if v is ABSENT:self.D.pop(k,None)
            else:self.D[k]=v
        self.P.clear()

class Online:
    def __init__(self,M):self.model=M;self.old=M.M.reader();self.P=M.parameters();self.reset()
    def get(self,k):return self.P.get(k,ABSENT)
    def reset(self):
        self.old.reset();self.D={};self.failed=True;A=Mutable(self.D);start_all(A,self.get);A.commit();self.failed=False
    def ready(self):
        if self.failed:raise RuntimeError('reader invalid after refused advance; reset/replay')
        old=self.old;l=old.B.leaf(old.h);s=old.s;R=old.M.rows[s];p=Law(lambda c:R.prob(old.B.probability(l,c),c)if c<256 else F(0),positive=True)
        return Prefix(l,s,None),p
    def law(self):
        P,B=self.ready();A=Mutable(self.D);b,H,z=heads(A,self.get,P,B)
        return tuple((b*B.prob(y)+sum((a*q.prob(y)for a,q in H),F(0)))/z for y in range(257))
    def greedy(self):
        L=self.law();return min(range(256),key=lambda i:(-L[i],i))
    def observe(self,y):
        index(y,256);P,B=self.ready();A=Mutable(self.D);q=target(A,self.get,P,B,y);e=event(self.model.M,P.state,P.leaf,y)
        try:
            p=self.old.observe(y)
            if p!=B.prob(y):raise AssertionError('same actual causal old law')
            advance_all(A,self.get,e);A.commit();return q
        except BaseException:self.failed=True;raise


def kernel(bits):
    def step(use,A,param):
        if isinstance(use,Start):start_all(A,param);return (0,0)
        q=target(A,param,use.prefix,use.base,use.event.byte)
        if not 0<q<=1:raise ValueError('actual proper positive coupled law')
        advance_all(A,param,use.event);return ticks(q/use.old_target,bits)
    return PatchKernel(step,LOG)

def score_menu(docs,actual_cps,old_cp,registry,bits,work,route='direct',cache_records=0,external_records=0,quoted_costs=None,quoted_memory=None):
    """Actual registered canonical whole programs on fixed old Use
    stream. Exact shared state interference, source target full score,
    actual physical code. Optional existing guarded patch compiler
    (all topology/parameter/absence dependencies instrumented).
    Direct streaming avoids O(N) certificates when not justified.
    """
    docs=reusable_docs(docs)
    K=kernel(bits)
    if route=='direct':
        for cp in actual_cps:
            X=Model.read(cp,registry)
            if X.old_cp!=old_cp:raise ValueError('same actual old source projection')
            P=X.parameters();lo=hi=n=0;rec=external_records+len(P)+len(cp)
            def g(k):work.charge(1,rec,'cross_route_parameter');return P.get(k,ABSENT)
            for D in docs:
                X0={};A=Mutable(X0,work,rec);start_all(A,g);A.commit()
                for use in D:
                    A=Mutable(X0,work,rec);work.charge(1,rec+len(X0),'cross_route_actual_event')
                    q=target(A,g,use.prefix,use.base,use.event.byte);advance_all(A,g,use.event);A.commit();a,b=ticks(q/use.old_target,bits);lo+=a;hi+=b;n+=1
            f=8*(len(cp)-len(old_cp))*(1<<bits)
            yield CandidateScore(cp,(lo,hi),f,(lo-f,hi-f),'streamed coupled typed replay',n,0)
        return
    C=tuple(actual_cps)
    if not C:return
    X=tuple(Model.read(cp,registry)for cp in C)
    if any(m.old_cp!=old_cp for m in X):raise ValueError('same actual old source projection')
    P=tuple(m.parameters()for m in X);base=P[0];D=[]
    for A in P:D.append({k:A.get(k,ABSENT)for k in set(base)|set(A)if A.get(k,ABSENT)!=base.get(k,ABSENT)})
    M=Menu(base,D);W=Bridge(work,external_records+sum(len(a)for a in P)+sum(map(len,C)))
    G=Grammar.from_docs((chain((Start(),),D0)for D0 in docs),W,external_records=M.records)
    R=Run(Bank(G,K,cache_records),M,(State(),)*len(G.roots),W)
    for i,cp in enumerate(C):
        z=R.score(i,route,quoted_costs,quoted_memory);lo,hi=z.weight;f=8*(len(cp)-len(old_cp))*(1<<bits)
        yield CandidateScore(cp,(lo,hi),f,(lo-f,hi-f),z.route,z.steps,z.skipped)
