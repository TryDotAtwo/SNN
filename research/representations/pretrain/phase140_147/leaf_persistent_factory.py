"""Source-side compiler from ACTUAL selected old-FNG scopes, typed
persistent address and operation fragments to one canonical BPM1.

No source selection or corpus in this file. Caller offers learned
context IDs/argument bindings/operation rows; general typed BPM1
remains exact fallback for non-laminar public key policies.
"""
from dataclasses import dataclass,replace
from fractions import Fraction as F
from causal_native_package import index
from predictive_state_operations import Refused
from pst_structured_memory_model import KeySpec
from leaf_role_policy import LeafPolicy,base_bank,Tree
from broad_role_transport import Channel
from broad_categorical_roles import Operation,row_tickets
from persistent_broad_roles import Bank,Program,Instance,Role,Write,Model
from latent_role_program import Op,Selector
import role_operator_library as RLL
import causal_temporal_selectors as Temporal

@dataclass(frozen=True)
class Address:
    dim:int
    seed:object=None # explicit reset prior on absent selector, or None
    def __post_init__(self):
        if type(self.dim)is not int or self.dim<1:raise ValueError("actual address carrier width")
        if self.seed is not None:
            a=row_tickets(self.seed)
            if len(a)!=self.dim:raise ValueError("actual address seed type")
            object.__setattr__(self,"seed",a)

@dataclass(frozen=True)
class Arg:
    address:int
    all_handles:bool=False
    fold:object=None
    identity:int=0 # distinct explicit missing draws if desired
    temporal:object=None # actual address-write position selector
    def __post_init__(self):
        if type(self.address)is not int or self.address<0 or type(self.all_handles)is not bool or type(self.identity)is not int or self.identity<0:raise ValueError("actual address argument")
        object.__setattr__(self,"temporal",Temporal.normalize(self.temporal))

# A writer's external input None denotes SAME emitted target latent ID.
# All other inputs are actual earlier address arguments.
@dataclass(frozen=True)
class Emitter:
    scope:int
    program:Program
    args:tuple
    exact:bool=False # actual longest leaf stratum, not descendants
    def __post_init__(self):
        a=tuple(self.args)
        if type(self.scope)is not int or self.scope<0 or type(self.exact)is not bool or not isinstance(self.program,Program)or len(a)!=self.program.nargs or any(not isinstance(x,Arg)for x in a):raise ValueError("actual scoped emitted fragment")
        object.__setattr__(self,"args",a)

@dataclass(frozen=True)
class Writer:
    scope:int
    address:int
    append:bool
    args:tuple
    body:tuple
    result:RLL.Ref
    on_missing_target:bool=False
    exact:bool=False # actual longest leaf stratum only
    def __post_init__(self):
        a=tuple(self.args);b=tuple(self.body)
        if type(self.scope)is not int or self.scope<0 or type(self.address)is not int or self.address<0 or type(self.append)is not bool or type(self.on_missing_target)is not bool or type(self.exact)is not bool or any(x is not None and not isinstance(x,Arg)for x in a)or any(not isinstance(x,(RLL.New,RLL.Scan))for x in b)or not isinstance(self.result,RLL.Ref)or self.result.kind==2:raise ValueError("actual source writer fragment")
        def check(r,i):
            if r.kind==0:index(r.index,len(a))
            if r.kind==1:index(r.index,i)
        for i,z in enumerate(b):
            for r in z.args if isinstance(z,RLL.New)else(z.seed,):check(r,i)
            if isinstance(z,RLL.Scan):
                if a[index(z.bundle,len(a))]is None:raise ValueError("actual Scan must consume a causal address bundle")
        check(self.result,len(b))
        object.__setattr__(self,"args",a);object.__setattr__(self,"body",b)

def compile_model(old,base,channel,addresses,bank,emitters,writers,mode=0,*,records,W=None):
    """Exact composition for finite OFFERED source context/fragment
    inventory. Every old tree leaf inherits deepest subtree emitter
    unless exact leaf override, plus applicable ancestor/exact writers.
    Exact leaf scopes add actual child boundary corrections to the
    same physical LeafPolicy, not silently inherited by descendants.
    All reads are snapshot,
    all writes post-target serial in supplied writer order.
    """
    if not isinstance(channel,Channel)or not isinstance(bank,Bank)or type(records)is not int or records<1:raise ValueError("actual persistent factory contract")
    A=tuple(addresses);E=tuple(emitters);Z=tuple(writers);B=base_bank(base);T=Tree.of(B)
    if any(not isinstance(x,Address)for x in A)or any(not isinstance(x,Emitter)for x in E)or any(not isinstance(x,Writer)for x in Z)or len({(x.scope,x.exact)for x in E})!=len(E):raise ValueError("actual offered source fragments")
    def charge(n,r,k):
        if r>records:raise Refused("actual persistent factory record cap")
        if W is not None:W.charge(n,r,k)
    root=B.ids.get(b"",0);scopes={0,root}
    for x in (*E,*Z):
        index(x.scope,T.n)
        if x.exact and x.scope==0 and root:raise ValueError("virtual uniform leaf unreachable with actual empty dictionary suffix")
        if x.scope not in scopes and len(scopes)>=records:raise Refused("actual lexical scope records")
        scopes.add(x.scope)
        if x.exact:
            for c in T.C[x.scope]:
                if c not in scopes and len(scopes)>=records:raise Refused("actual exact-leaf boundary correction records")
                scopes.add(c) # descendants restore actual subtree law
        for a in x.args:
            if a is not None:index(a.address,len(A))
        if isinstance(x,Writer):index(x.address,len(A))
    R=tuple(sorted(scopes));ES={e.scope:i for i,e in enumerate(E)if not e.exact};EX={e.scope:i for i,e in enumerate(E)if e.exact};ZS={};ZX={}
    for i,w in enumerate(Z):(ZX if w.exact else ZS).setdefault(w.scope,[]).append(i)
    # Cache the actual scoped decomposition; no expansion over raw
    # leaves or history. Every changed recipe only at offered node.
    carry={};recipe_cache={};programs=[];instances=[];pids={};iids={};rows=[]
    O=list(bank.binary.functions if bank.binary is not None else bank.ops)
    neutral=None;K=channel.K;key=KeySpec(False,())
    def neutral_op():
        nonlocal neutral
        if neutral is not None:return neutral
        if bank.binary is None:x=Operation((),K,(channel.tickets,))
        else:
            if channel.tickets!=(1,1):raise ValueError("actual fair binary compressed bank channel")
            x=RLL.Function(0,0,Op.table(0,(F(0),)))
        w=x.wire();neutral=next((i for i,z in enumerate(O)if z.wire()==w),len(O))
        if neutral==len(O):O.append(x)
        return neutral
    def materialize(e,ids):
        if e is None and not ids:return None
        D=(e,ids)
        if D in recipe_cache:return recipe_cache[D]
        args=[];S=[];F0=[];I={};body=[];writes=[];always=[];missing=[];emit=None
        def bind(a):
            if a is None:
                if emit is None:raise ValueError("actual writer target available only after emission")
                return RLL.Ref(1,emit)
            p=(a.address,a.all_handles,None if a.fold is None else a.fold.wire(),a.identity,Temporal.wire(a.temporal))
            if p not in I:
                i=len(args);I[p]=i;args.append(Selector(a.address,key,False,a.all_handles,a.fold));S.append(A[a.address].seed);F0.append(a.temporal)
            return RLL.Ref(0,I[p])
        def fragment(X,refs):
            start=len(body)
            def remap(r):
                if r.kind==0:return refs[r.index]
                if r.kind==1:return RLL.Ref(1,start+r.index)
                return r
            for z in X:
                if isinstance(z,RLL.New):body.append(RLL.New(z.op,tuple(map(remap,z.args))))
                else:
                    b=refs[z.bundle]
                    if b.kind!=0:raise ValueError("actual Scan consumes a bound prior address bundle")
                    body.append(RLL.Scan(z.op,remap(z.seed),b.index))
            return start,remap
        if e is None:emit=0;body.append(RLL.New(neutral_op(),()))
        else:
            a=E[e];start,_=fragment(a.program.body,tuple(map(bind,a.args)));emit=start+a.program.emit
        for i in ids:
            w=Z[i]
            start,remap=fragment(w.body,tuple(map(bind,w.args)));r=remap(w.result)
            kind=0 if r.kind==0 else 2 if r.index==emit else 1
            v=Write(w.address,key,False,w.append,kind,0 if kind==2 else r.index)
            # Direct target write without any internal/read dependency
            # can safely initialize even when any other read is missing.
            writes.append(v)
            if kind==2 and not w.body:missing.append(v)
            elif w.on_missing_target:missing.append(Write(w.address,key,False,w.append,2))
        charge(len(args)+len(body)+len(writes)+len(always)+len(missing),len(programs)+len(instances)+len(recipe_cache)+len(args)+len(body)+len(writes)+len(always)+len(missing),"actual composed scoped typed recipe")
        P=Program(len(args),emit,tuple(body));w=P.wire();j=pids.get(w)
        if j is None:j=len(programs);pids[w]=j;programs.append(P)
        J=Instance(j,tuple(writes),tuple(always),tuple(S),tuple(missing),tuple(F0));w=J.wire();k=iids.get(w)
        if k is None:k=len(instances);iids[w]=k;instances.append(J)
        b=RLL.Binding(k,tuple(args));recipe_cache[D]=b;return b
    default=None;carry_records=0
    for c in R:
        if c:
            p=T.P[c]
            while p not in carry:p=T.P[p]
            e,ids=carry[p]
        else:e=None;ids=()
        e=ES.get(c,e);nids=len(ids)+len(ZS.get(c,()));charge(1,carry_records+nids+1,"actual prospective carried scoped recipe")
        ids=tuple(sorted((*ids,*ZS.get(c,()))));carry[c]=(e,ids);carry_records+=nids+1
        b=materialize(EX.get(c,e),tuple(sorted((*ids,*ZX.get(c,())))))
        if c==root:default=b
        elif c and B.contexts[c-1]:rows.append((c,b))
        charge(1,carry_records+len(recipe_cache)+len(programs)+len(instances)+len(rows),"actual old lexical scope inheritance")
    bank=Bank(RLL.FunctionBank(bank.binary.nodes,tuple(O))if bank.binary is not None else tuple(O))
    p=LeafPolicy(B,default,rows)
    M=Model(old,(channel,),tuple(x.dim for x in A),bank,tuple(programs),tuple(instances),(Role(None,0),),(p,),mode)
    # Model validates actual original old base binding/types at all
    # possible source and unobserved histories. Whole physical fee.
    return M

