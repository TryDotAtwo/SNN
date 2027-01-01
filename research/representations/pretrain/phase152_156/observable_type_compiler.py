"""Actual typed carrier inference and exact robust quotient compiler.

No new checkpoint format. Types inferred from actual BPM shared
operator ports, direct/local references, alias writes and emissions.
Generic deterministic/stochastic finite kernels supported. Full
carrier fallback on uncertified variable-arity aggregate or refused
refinement. Runtime may use quotient tables or class-indicator
boundary functions of the lifetime-aware moment compiler.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from predictive_state_operations import Refused
from causal_observable_moments import Budget,size,tuples,idx,total,Gate,compile as compile_moments
import role_operator_library as RLL

def canonical(sig):
    D={};A=[]
    for z in sig:
        if z not in D:D[z]=len(D)
        A.append(D[z])
    return tuple(A)
def split(P,signature):
    if len(P)!=len(signature):raise ValueError("actual partition signature extent")
    return canonical(zip(P,signature))

@dataclass(frozen=True)
class Partition:
    labels:tuple
    @property
    def fine(self):return len(self.labels)
    @property
    def K(self):return len(self.labels)if isinstance(self.labels,range)else max(self.labels)+1
    @property
    def groups(self):
        A=[[]for _ in range(self.K)]
        for i,z in enumerate(self.labels):A[z].append(i)
        return tuple(map(tuple,A))
    @property
    def reps(self):return range(self.fine)if self.identity else tuple(A[0]for A in self.groups)
    @property
    def identity(self):return self.K==self.fine
    def functions(self):
        # None requests full coordinate basis without preallocation.
        # Otherwise actual class indicators on ORIGINAL carrier.
        if self.identity:return None
        return ((F(1),)*self.fine,)+tuple(tuple(F(int(z==c))for z in self.labels)for c in range(self.K-1))
    def mass(self,row,L):
        if len(row)!=self.fine:raise ValueError("actual quotient row extent")
        if self.identity:return tuple(row)
        A=[F(0)]*self.K
        for z,x in zip(self.labels,row):A[z]=L.add(A[z],x)
        return tuple(A)
    def neutral_unary(self,prior,w,L):
        """Exact common quotient emitter after certified joint
        density/lumpability. Caller supplies actual neutral prior and
        actual old likelihood vector; no arbitrary representation fit."""
        if len(prior)!=self.fine or len(w)!=self.fine or min(prior)<=0 or total(prior,L)!=1:raise ValueError("actual positive carrier prior")
        a=self.mass(prior,L);b=self.mass(tuple(L.mul(x,y)for x,y in zip(prior,w)),L)
        return tuple(L.div(y,x)for x,y in zip(a,b))
    def migrate(self,new):
        """Same ORIGINAL carrier. Exact pushforward iff old class
        refines new; never hallucinate discarded within-class state."""
        if self.fine!=new.fine:raise ValueError("actual same carrier domain")
        A=[None]*self.K
        for a,b in zip(self.labels,new.labels):
            if A[a] is not None and A[a]!=b:return None
            A[a]=b
        return tuple(A)

@dataclass(frozen=True)
class Type:
    dim:int
    full:bool=False
    observers:tuple=()
    def __post_init__(self):
        if type(self.dim)is not int or self.dim<1 or type(self.full)is not bool or any(len(x)!=self.dim for x in self.observers):raise ValueError("actual finite observable type")

@dataclass(frozen=True)
class Kernel:
    id:object
    inputs:tuple
    output:object
    row:object
    priors:tuple=() # each actual shared neutral emitted reference
    def __post_init__(self):
        if not callable(self.row):raise ValueError("actual pure finite kernel")

@dataclass(frozen=True)
class Quotient:
    partitions:dict
    kernels:dict
    tables:dict
    complete:bool
    reason:object
    cells:int
    peak:int
    rounds:int
    token:object=None
    def row(self,key,A,L):
        K=self.kernels[key];I=tuple(self.partitions[t]for t in K.inputs);O=self.partitions[K.output]
        if len(A)!=len(I)or any(type(x)is not int or not 0<=x<P.K for x,P in zip(A,I)):raise ValueError("actual typed quotient argument tuple")
        x=tuple(P.reps[c]for c,P in zip(A,I));T=self.tables.get(key);r=T.row(x)if T is not None else K.row(x,L)
        return O.mass(r,L)
    def conditional_prior(self,t,prior,L):return self.partitions[t].mass(prior,L)
    def unary(self,t,prior,w,L):return self.partitions[t].neutral_unary(prior,w,L)

def refine(types,kernels,L,compile_cells,token=None):
    """Finite forced density/transition partition. Each actual
    emitted prior row must satisfy common-channel density condition
    on arbitrary old group masses (robust quantile contract).
    All input tuples legal; restricted reachable domains may compress
    more. Resource refusal returns IDENTITY, never unstable quotient."""
    T=dict(types);K=tuple(kernels)
    if any(not isinstance(x,Type)for x in T.values())or any(not isinstance(a,Kernel)or a.output not in T or any(t not in T for t in a.inputs)for a in K)or len({a.id for a in K})!=len(K):raise ValueError("actual complete typed kernel bank")
    for a in K:
        d=T[a.output].dim
        for p in a.priors:
            if len(p)!=d or min(p)<=0 or total(p,L)!=1:raise ValueError("actual emitted shared neutral prior")
    H={a.id:a for a in K};B=Budget(L,compile_cells);A={};rounds=0
    try:
        B.save(sum(x.dim for x in T.values()));P={t:range(x.dim)if x.full else(0,)*x.dim for t,x in T.items()}
        for t,x in T.items():
            for f in x.observers:
                if x.full:break
                P[t]=split(P[t],tuple(map(L.checked,f)));L.work(x.dim,B.live,"actual direct observable class split")
        for a in K:
            D=tuple(T[t].dim for t in a.inputs);d=T[a.output].dim;A[a.id]=B.table(D,d,a.row)
            # All actual conditional emitted rows, every declared
            # neutral prior: within-class density must be equal.
            for p in a.priors:
                for r in A[a.id].rows:
                    if isinstance(P[a.output],range)or len(set(P[a.output]))==d:break
                    P[a.output]=split(P[a.output],tuple(L.div(x,y)for x,y in zip(r,p)));L.work(d,B.live,"actual emitted density class split")
        changed=True
        while changed:
            rounds+=1;changed=False
            for a in K:
                table=A[a.id];D=table.dims;out=a.output
                for j,t in enumerate(a.inputs):
                    if isinstance(P[t],range)or len(set(P[t]))==T[t].dim:continue
                    other=D[:j]+D[j+1:]
                    for x in tuples(other):
                        O=Partition(P[out]);d=T[t].dim;B.admit(d*O.K+d)
                        S=tuple(O.mass(table.row(x[:j]+(z,)+x[j:]),L)for z in range(d))
                        R=split(P[t],S);L.work(d*table.output,B.live+d*O.K,"actual stochastic argument partition refinement")
                        if R!=P[t]:P[t]=R;changed=True
                        if len(set(P[t]))==d:break
        return Quotient({t:Partition(p)for t,p in P.items()},H,A,True,None,B.live,B.peak,rounds,token)
    except (Refused,MemoryError)as e:
        return Quotient({t:Partition(range(x.dim))for t,x in T.items()},H,{},False,type(e).__name__+": "+str(e),0,B.peak,rounds,token)

class DSU:
    def __init__(self,dims):self.dims=dims;self.p={x:x for x in dims}
    def find(self,x):
        while self.p[x]!=x:self.p[x]=self.p[self.p[x]];x=self.p[x]
        return x
    def merge(self,a,b):
        x,y=self.find(a),self.find(b)
        if self.dims[x]!=self.dims[y]:raise ValueError("actual incompatible typed semantic carrier")
        if x!=y:
            if x>y:x,y=y,x
            self.p[y]=x

@dataclass(frozen=True)
class Inferred:
    types:dict
    ports:dict
    kernels:tuple
    object_ops:dict
    actual_model:object
    def role(self,i):return self.ports[("role",i)]
    def namespace(self,i):return self.ports[("ns",i)]
    def output(self,i):return self.ports[("out",i)]
    def gate_type(self,r):
        V=r.gate
        if V is None:return None
        if r.role is not None:return self.role(r.role)
        if V.op is None:return None # seed type unknown to generic source row; full safe
        i=self.object_ops.get(id(V.op))
        return None if i is None else self.output(i)

def infer_bpm(M):
    """Actual shared operator port constraints, not "equal width
    implies equal type". Direct values/aliases unify carrier ports.
    General variable-arity Scan is typed recursively. Aggregate
    parity/Fold references conservatively keep full fine carrier
    unless separately compiled exact finite bundle quotient.
    """
    D={};ops=M.bank.ops
    for i,d in enumerate(M.types):D[("ns",i)]=d
    for i,r in enumerate(M.roles):D[("role",i)]=M.channels[r.channel].K
    for i,a in enumerate(ops):
        D[("out",i)]=a.output
        for j,d in enumerate(a.inputs):D[("in",i,j)]=d
    U=DSU(D);F0=set();P=defaultdict(set);used=set()
    # Same actual operation object duplicated across bank IDs: keep
    # common port type so opaque gate.op reference is unambiguous.
    O={}
    for i,a in enumerate(ops):
        p=O.get(id(a))
        if p is not None:
            U.merge(("out",i),("out",p))
            for j in range(len(a.inputs)):U.merge(("in",i,j),("in",p,j))
        else:O[id(a)]=i
    for i,(r,p)in enumerate(zip(M.roles,M.policies)):
        rt=("role",i);prior=M.channels[r.channel].prior
        for w in r.fallback:U.merge(rt,("ns",w.namespace))
        for b in p.bindings():
            I=M.instances[b.program];T=M.programs[I.program];S=b.selectors;X=[]
            def bind(ref,target):
                if ref.kind==2:return # literal maps via actual port class
                if ref.kind==1:U.merge(X[ref.index],target);return
                q=S[ref.index];n=("ns",q.namespace)
                if q.all_handles or q.fold is not None:
                    F0.update((n,target)) # actual aggregate, not identity
                else:U.merge(n,target)
            for j,z in enumerate(T.body):
                a=z.op;used.add(a);out=("out",a)
                if isinstance(z,RLL.New):
                    for k,v in enumerate(z.args):bind(v,("in",a,k))
                else:
                    bind(z.seed,("in",a,0));U.merge(("in",a,0),out);U.merge(("ns",S[z.bundle].namespace),("in",a,1))
                X.append(out)
                if j==T.emit:U.merge(out,rt);P[a].add(prior)
            for w in I.always+I.missing+I.writes:
                t=rt if w.kind==2 else X[w.ref]if w.kind==1 else("ns",S[w.ref].namespace)
                U.merge(t,("ns",w.namespace))
    port={x:U.find(x)for x in D};full={port[x]for x in F0};types={t:Type(D[t],t in full)for t in sorted(set(port.values()))}
    # If same operation object has multiple IDs, include all actual
    # used kernel constraints on the common ports. Unused code ports
    # do not make new current-language obligations.
    K=[]
    for i in sorted(used):
        a=ops[i]
        K.append(Kernel(i,tuple(port[("in",i,j)]for j in range(len(a.inputs))),port[("out",i)],lambda x,L,a=a:a.row(x,L),tuple(sorted(P[i]))))
    return Inferred(types,port,tuple(K),O,M)

def compile_bpm_quotient(M,L,compile_cells):
    I=infer_bpm(M);return I,refine(I.types,I.kernels,L,compile_cells,token=I)

def bpm_fragment(M,records,initial_dims,terminal_ids,unary_contract,L,compile_cells,*,inferred=None,quotient=None,initial_types=None,token=None):
    """Actual finite BPM causal graph adapter, FULL correlated mode.
    records complete one finite source doc/transaction; no offline
    last-use used for unknown future boundary. terminal_ids must
    include every genuinely future live variable. For a certified
    fixed model quotient, boundary class functions suffice; unknown
    type/full variant falls back to full coordinate state.
    """
    if M.mode:raise Refused("actual detached/hard BPM has different update law")
    if (inferred is None)!=(quotient is None)or inferred is not None and (inferred.actual_model is not M or quotient.token is not inferred):raise ValueError("actual same typed model representation certificate")
    D=dict(initial_dims);live=set(D);types0=dict(initial_types or());G=[];doc=None
    for r in records:
        if doc is None:doc=r.doc
        elif doc!=r.doc:raise ValueError("actual one reset fragment")
        V=r.gate
        if V is not None:
            P=tuple(V.parents());I={v:i for i,v in enumerate(P)}
            if V.id in D or any(v not in live for v in P):raise ValueError("actual causal source live parent")
            D[V.id]=V.dim;live.add(V.id)
            if inferred is not None:types0[V.id]=inferred.gate_type(r)
            w=((F(1),)*V.dim,)if r.role is None else unary_contract(r,M.channels[M.roles[r.role].channel])
            # Alias bundles/folds evaluated by actual Variable.law;
            # no expansion into independent copied role IDs.
            G.append(Gate(V.id,V.dim,P,lambda x,L,V=V,I=I:V.law(lambda v:x[I[v]],L),w))
        for v in r.drop:live.discard(v)
    E={}
    for v in sorted(live)if terminal_ids is None else terminal_ids:
        if v not in live:raise ValueError("actual future live boundary ID")
        t=types0.get(v);P=None if quotient is None or t is None else quotient.partitions[t]
        if P is not None and P.fine!=D[v]:raise ValueError("actual boundary typed carrier")
        E[v]=None if P is None else P.functions()
    return compile_moments(initial_dims,G,E,L,compile_cells,token)

