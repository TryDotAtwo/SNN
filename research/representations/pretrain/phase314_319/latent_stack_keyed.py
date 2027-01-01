"""Public raw key nesting for causal typed latent stack operations.

Learned actual public Feature tuple determines dynamic call boundary.
An absent live key may push one typed child; a recurring live key may
reduce an arbitrary suffix of descendants back to the latest matching
ancestor, then optional local operation. Reducer bank shared across
actual typed arities. No predetermined bracket symbols or task ontology.
Raw key values remain public private-context payload, not CP literals;
no source occurrence/time ID in portable operation. Exact LSP1 latent
chain law and actual strongest old causal reader unchanged.

Optional complete wrapper LKP1; no change to already staged LSP1.
"""
from dataclasses import dataclass
from collections import Counter
from causal_native_package import u,blob,Reader as Code,finish,index
from raw_graph_language import Clock,STOP
from latent_rule_provenance import Arena
from joint_latent_parse import Arithmetic,Refused
import latent_stack_language as LSP
import latent_stack_old as OLD
import latent_stack_effect_circuit as FX

@dataclass(frozen=True)
class Route:
    namespace:int
    refs:tuple # actual prebyte Feature IDs, -1 actual just-observed symbol
    symbol:object=None # actual observed byte/STOP guard, None wildcard
    tests:tuple=() # actual public feature equality literal/missing tests
    def __post_init__(self):
        if type(self.namespace)is not int or self.namespace<0 or type(self.refs)is not tuple or not self.refs or any(type(i)is not int or i< -1 for i in self.refs)or self.symbol is not None and(type(self.symbol)is not int or not 0<=self.symbol<=STOP):raise ValueError("actual typed public dynamic key")
        if type(self.tests)is not tuple or tuple(sorted(i for i,w in self.tests))!=tuple(i for i,w in self.tests)or len({i for i,w in self.tests})!=len(self.tests)or any(type(i)is not int or i<0 or w is not None and type(w)is not bytes for i,w in self.tests):raise ValueError("actual public causal route guard")
    def check(self,M):
        for i in self.refs:
            if i>=0:index(i,len(M.features))
        for i,w in self.tests:index(i,len(M.features))
    def key(self,V,y,L):
        L.charge(1+len(self.refs)+len(self.tests))
        if self.symbol is not None and self.symbol!=y or any(V[i]!=w for i,w in self.tests):return None
        A=tuple(u(y)if i<0 else V[i]for i in self.refs)
        return None if any(w is None for w in A)else (self.namespace,A)
    def wire(self):
        return u(self.namespace)+u(len(self.refs))+b"".join(u(i+1)for i in self.refs)+u(0 if self.symbol is None else self.symbol+1)+u(len(self.tests))+b"".join(u(i)+bytes((int(w is not None),))+(blob(w)if w is not None else b"")for i,w in self.tests)
    @classmethod
    def read(cls,R):
        n=R.uint();A=tuple(R.uint()-1 for _ in range(R.uint()));y=R.uint();T=[]
        for _ in range(R.uint()):
            i,b=R.uint(),R.raw(1)[0]
            if b>1:raise ValueError("actual missing key guard tag")
            T.append((i,R.blob()if b else None))
        return cls(n,A,y-1 if y else None,tuple(T))

@dataclass(frozen=True)
class Policy:
    routes:tuple # actual ordered first available
    pushes:tuple # (actual parent type, actual op ID mode1)
    reducers:tuple # (actual >=2 typed input tuple, actual op ID mode0)
    locals:tuple # (actual top type, actual unary mode0 op)
    def __post_init__(self):
        if not self.routes or any(not isinstance(r,Route)for r in self.routes):raise ValueError("actual learned key route bank")
        for Q in (self.pushes,self.locals):
            if type(Q)is not tuple or tuple(sorted(Q))!=Q or len({t for t,i in Q})!=len(Q)or any(type(t)is not int or t<0 or type(i)is not int or i<0 for t,i in Q):raise ValueError("actual typed keyed operation bank")
        if type(self.reducers)is not tuple or tuple(sorted(self.reducers))!=self.reducers or len({t for t,i in self.reducers})!=len(self.reducers)or any(type(t)is not tuple or len(t)<2 or any(type(x)is not int or x<0 for x in t)or type(i)is not int or i<0 for t,i in self.reducers):raise ValueError("actual typed variable arity reducer bank")
    def check(self,M):
        for r in self.routes:r.check(M)
        for Q,mode in ((self.pushes,1),(self.locals,0)):
            for t,i in Q:
                o=M.ops[index(i,len(M.ops))]
                if o.mode!=mode or o.inputs!=(t,):raise ValueError("actual typed local/push relation")
        for t,i in self.reducers:
            o=M.ops[index(i,len(M.ops))]
            if o.mode or o.inputs!=t:raise ValueError("actual typed suffix reducer")
    def wire(self):
        return u(len(self.routes))+b"".join(r.wire()for r in self.routes)+u(len(self.pushes))+b"".join(u(t)+u(i)for t,i in self.pushes)+u(len(self.reducers))+b"".join(u(len(t))+b"".join(map(u,t))+u(i)for t,i in self.reducers)+u(len(self.locals))+b"".join(u(t)+u(i)for t,i in self.locals)
    @classmethod
    def read(cls,R):
        A=tuple(Route.read(R)for _ in range(R.uint()));P=tuple((R.uint(),R.uint())for _ in range(R.uint()));Q=tuple((tuple(R.uint()for _ in range(R.uint())),R.uint())for _ in range(R.uint()));V=tuple((R.uint(),R.uint())for _ in range(R.uint()));return cls(A,P,Q,V)

class Model:
    """Complete actual nested wrapper. Bank and typed operations paid
    once in base LSP1. Public dynamic key policy encoded, no extra
    per-frame literals or learned answer labels."""
    def __init__(self,base,policy):
        if not isinstance(base,LSP.Model)or not isinstance(policy,Policy):raise ValueError("actual typed latent key model")
        policy.check(base);self.base=base;self.policy=policy
    def __getattr__(self,name):return getattr(self.base,name)
    def structural(self):return self.base.structural(),self.policy
    def wire(self):return b"LKP1"+blob(self.base.wire())+self.policy.wire()
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"LKP1":raise ValueError("actual public key stack CP")
        M=cls(LSP.Model.read(R.blob()),Policy.read(R));finish(R,M.wire());return M

def key_cells(k):return 1 if k is None else 3+sum(1+len(w)for w in k[1])

@dataclass(frozen=True)
class Plan:
    program:tuple
    keep:int # old public key prefix retained
    append:tuple # actual new public key slots
    kind:str

class Scheduler:
    """Actual public metadata aligned to latent typed block stack.
    Key birth/removal uses exact raw equality and true dynamic position.
    Dict lookup resolves collisions by equality; no probabilistic ID.
    Plans read-only; resource failure never interpreted as no-match.
    """
    def __init__(self,M,L):
        self.M=M;self.L=L;self.H=Arena(L);self.keys=[None];self.lookup={};self.valid=True;self.stats=Counter();self.P=dict(M.policy.pushes);self.Q=dict(M.policy.reducers);self.R=dict(M.policy.locals)
        self.bytype={}
        for t,i in M.policy.reducers:self.bytype.setdefault(t[-1],[]).append((t,i))
        self.H.add(1)
    def _ordinary(self,T,V,y):
        # Existing paid public Rule fallback, new metadata for its
        # non-keyed push is explicit absent; replaces retain oldest slot.
        P=self.M.base.dispatch(T,V,y,self.L);n=keep=len(T)
        for i in P:
            o=self.M.ops[i]
            if o.mode:n+=1
            else:n-=len(o.inputs)-1;keep=min(keep,n)
        return Plan(P,keep,(None,)*(n-keep),"ordinary")
    def _reduce(self,T,target):
        """Exact minimum number of shared reducer calls reaching target,
        then lexicographic physical op-ID sequence (encoded semantics).
        A state is (oldest consumed original position,new top type).
        Strict position decrease gives finite DAG, no greedy rejection
        of a feasible typed reduction path. Work depends only actual
        consumed suffix and decoder's typed reducer bank."""
        M=self.M;L=self.L;A=Arena(L);D={};last=len(T)-1
        try:
            for t in range(len(M.types)):A.add(2);D[target,t]=(0,None,None)
            for j in range(target+1,last+1):
                for t,Q in self.bytype.items():
                    best=None;link=None
                    for I,i in Q:
                        n=len(I)-1;p=j-n;L.charge(1+n)
                        if p<target or tuple(T[p:j])!=I[:-1]:continue
                        v=M.ops[i].output;q=D.get((p,v))
                        if q is None:continue
                        k=q[0]+1,i
                        if best is None or k<best:best=k;link=(p,v)
                    if best is not None:A.add(4);D[j,t]=(best[0],best[1],link)
            z=(last,T[-1]);P=[]
            if z not in D:return None
            while z[0]>target:
                _,i,z=D[z];L.charge();P.append(i)
            return tuple(P),z[1]
        finally:A.close()
    def plan(self,T,V,y):
        if not self.valid or len(T)!=len(self.keys):raise ValueError("actual aligned public key and latent stack")
        L=self.L;M=self.M
        for r in M.policy.routes:
            k=r.key(V,y,L)
            if k is None:continue
            j=self.lookup.get(k)
            if j is None:
                i=self.P.get(T[-1])
                if i is not None:return Plan((i,),len(T),(k,),"push")
                continue
            # Complete typed schedule BEFORE any mutation. No missing
            # typed reducer means no partial dynamic return.
            z=self._reduce(T,j)
            if z is None:continue
            P,t=z;i=self.R.get(t)
            if i is not None:P=P+(i,)
            return Plan(P,j+1,(),"return"if j+1<len(T)else"local")
        return self._ordinary(T,V,y)
    def commit(self,p,reset):
        if not self.valid:raise Refused("actual public key scheduler fail-stop")
        try:
            if not 0<=p.keep<=len(self.keys):raise AssertionError("actual public key plan extent")
            if reset:
                self.H.close();self.keys=[None];self.lookup.clear();self.H.add(1);self.stats["resets"]+=1
                return
            # Stage capacity first; actual key lifetimes charged once.
            self.H.add(sum(key_cells(k)for k in p.append))
            for j in range(len(self.keys)-1,p.keep-1,-1):
                k=self.keys[j];self.L.charge()
                if k is not None:
                    if self.lookup.pop(k)!=j:raise AssertionError("actual latest unique live key")
                self.H.drop(key_cells(k))
            del self.keys[p.keep:]
            for k in p.append:
                j=len(self.keys);self.keys.append(k)
                if k is not None:
                    if k in self.lookup:raise AssertionError("actual absent key birth")
                    self.lookup[k]=j
            self.stats[p.kind]+=1;self.stats["operations"]+=len(p.program);self.stats["peak_depth"]=max(self.stats["peak_depth"],len(self.keys));self.stats["peak_key_cells"]=max(self.stats["peak_key_cells"],self.H.n)
        except BaseException:self.valid=False;raise
    def close(self):self.valid=False;self.keys.clear();self.lookup.clear();self.H.close()

class _Dispatch:
    """Private per-reader public schedule proxy. Base Engine/Trace
    calls dispatch exactly once per actual observed event, never on
    predictions. Advance public key clock here; base owner commits the
    same observed raw Clock immediately afterward. Any subsequent
    failure poisons owner, no partial state reused."""
    def __init__(self,M,L,fields=0):
        self.model=M;self.S=Scheduler(M,L);self.fields=fields
    def __getattr__(self,n):return getattr(self.model,n)
    def dispatch(self,T,V,y,L):
        p=self.S.plan(T,V,y);shape=self.model.shape(T,p.program)
        if shape is None or len(shape)!=p.keep+len(p.append):raise AssertionError("actual typed dynamic key plan")
        if y==STOP:self.fields+=1
        reset=y==STOP and self.model.reset and self.fields%self.model.reset==0
        self.S.commit(p,reset);return p.program
    def close(self):self.S.close()

class Engine(LSP.Engine):
    """Reuse exact LSP positive state/Clock semantics. Key schedule is
    per instance, never a mutable shared model parameter."""
    def __init__(self,M,A,*,fields=0):
        if not isinstance(M,Model)or fields and(not M.reset or fields%M.reset):raise ValueError("actual fresh or resetting source boundary")
        self.proxy=_Dispatch(M,A.L,fields)
        try:super().__init__(self.proxy,A);self.clock.fields=fields
        except BaseException:self.proxy.close();raise
    def close(self):
        try:super().close()
        finally:self.proxy.close()

class Trace(FX.Trace):
    """Same exact numeric effect compiler with actual public keyed
    schedule, no duplicate latent inference. Whole contract includes
    actual key policy. Numerical edits preserve same schedule."""
    def __init__(self,M,L,source_token):
        self.proxy=_Dispatch(M,L)
        try:super().__init__(self.proxy,L,source_token)
        except BaseException:self.proxy.close();raise
    def close(self):
        try:super().close()
        finally:self.proxy.close()

def reader(cp,old_limits,latent_limits,*,old=None,owner_certified_boundary=False):
    """Complete proper whole model Reader; reuse verified strongest
    old binding and exact normalized latent state methods. Borrowed
    trained old state requires actual reset-aligned field boundary."""
    M=Model.read(cp);R=LSP.Reader(M.base.wire(),old_limits,latent_limits,old=old,owner_certified_boundary=owner_certified_boundary)
    n=R.local.R.fields;charged=len(M.base.wire())
    try:
        R.E.close();R.E=Engine(M,Arithmetic(latent_limits),fields=n);OLD.adjust_external(R.old,len(cp)-charged);charged=len(cp);R.cp=bytes(cp);R.M=M
        return R
    except BaseException:
        if old is not None:
            R.E.close();OLD.adjust_external(R.old,-charged,check=False)
        else:R.close()
        raise

def geometry(M,routes,source,L):
    """Input-only potential nesting geometry for actual route proposals.
    One shared public Clock, no latent operations or gold. This is the
    schedule IF every push/return is available, not an activation count
    for a differently typed learned reducer bank. Actual source owner
    offers arbitrary feature-ref tuples under full physical code cap.
    """
    R=tuple(routes);C=Clock(M,L);A=Arena(L);D=[{}for _ in R];T=[[]for _ in R];N=[Counter()for _ in R];H=[Counter()for _ in R];B=[[]for _ in R];events=0
    try:
        A.add(len(R));[r.check(M)for r in R]
        for y in source:
            if type(y)is not int or not 0<=y<=STOP:raise ValueError("actual raw source chronology")
            V=C.features()
            for r,X,Y,Z,J,I in zip(R,D,T,N,H,B):
                Z["prebyte_nonempty"]+=int(bool(Y));Z["sum_prebyte_live_keys"]+=len(Y)
                k=r.key(V,y,L)
                if k is None:Z["inactive"]+=1;continue
                j=X.get(k)
                if j is None:
                    A.add(key_cells(k));X[k]=len(Y);Y.append(k);I.append(events);Z["pushes"]+=1;Z["peak_keys"]=max(Z["peak_keys"],len(Y))
                else:
                    d=len(Y)-j-1;Z["returns"]+=1;Z["nonlocal_returns"]+=int(d>0);Z["retired"]+=d;Z["max_return_arity"]=max(Z["max_return_arity"],d+1)
                    J[d+1]+=1;Z["same_key_elapsed_sum"]+=events-I[j];Z["max_same_key_elapsed"]=max(Z["max_same_key_elapsed"],events-I[j])
                    for q,b in zip(Y[j+1:],I[j+1:]):
                        L.charge();X.pop(q);A.drop(key_cells(q));Z["retired_lifetime_sum"]+=events-b;Z["max_retired_lifetime"]=max(Z["max_retired_lifetime"],events-b)
                    del Y[j+1:];del I[j+1:]
            events+=1
            if C.commit(y):
                for X,Y,Z,I in zip(D,T,N,B):
                    for q,b in zip(Y,I):
                        A.drop(key_cells(q));Z["reset_lifetime_sum"]+=events-b;Z["reset_retired"]+=1
                    X.clear();Y.clear();I.clear()
        for Y,Z,I in zip(T,N,B):
            Z["open_at_cutoff"]=len(Y);Z["open_lifetime_sum"]=sum(events-b for b in I)
        return dict(events=events,routes=R,geometry=tuple(dict(z,return_arity=tuple(sorted(j.items())))for z,j in zip(N,H)))
    finally:A.close();C.close()

def route_offers(M,L,byte_cap,records,*,include_symbol=True,namespace=0):
    """All nonempty single-route Feature-key subsets admitted by ACTUAL
    Route physical bytes, no maximum arity constant. For one route,
    reordering / repeating its raw key components preserves exact key
    equality, hence canonical sorted distinct refs suffice. Arbitrary
    multi-route cross-key reorderings are separate, not excluded."""
    if type(byte_cap)is not int or byte_cap<0 or type(records)is not int or records<1:raise ValueError("actual physical key route budget")
    V=tuple(range(-int(include_symbol),len(M.features)));O=[];A=Arena(L);reason=None;excluded=0
    def children(j,Q):
        for i in range(j,len(V)):yield i+1,Q+(V[i],)
    stack=[iter(children(0,()))]
    try:
        while stack:
            try:j,Q=next(stack[-1])
            except StopIteration:stack.pop();continue
            L.charge(1+len(Q));r=Route(namespace,Q);n=len(r.wire())
            # Route payload length nondecreasing with each new ref;
            # exact for this declared single-route physical codec.
            if n>byte_cap:excluded+=1;continue
            if len(O)>=records:raise Refused("actual source key route records")
            A.add(1+n);O.append(r);stack.append(iter(children(j,Q)))
    except Refused as e:reason=str(e)
    finally:A.close()
    return dict(routes=tuple(O),complete=reason is None,reason=reason,physical_prefix_excluded=excluded)

def neutral_model(old,bank,features,route,*,reset,segment_limit):
    """Actual minimal typed unit carrier architecture generated from
    one admitted source key route, no hidden call/return labels.
    Distinct root/node type identities permit later learned state-axis
    birth. Push/reduce unit maps are proper; full law exactly old,
    hence no paid gain until a nonneutral candidate is learned.
    Every live matching key in this generated structure can reduce via
    shared binary node reducer; its potential geometry is actual.
    """
    T=(LSP.Type(()),LSP.Type(()));H=(LSP.Head(LSP.Emission(1)),)*2
    O=(LSP.Op(1,(0,),1,None),LSP.Op(1,(1,),1,None),LSP.Op(0,(1,1),1,None))
    B=LSP.Model(old,bank,features,reset,segment_limit,T,0,LSP.Tickets(((0,1),)),H,O,(),())
    return Model(B,Policy((route,),((0,0),(1,1)),(((1,1),2),),()))

def neutral_events(M,A,source):
    """Actual keyed public schedule and same neutral latent transition
    posterior iterator, shared LSP owner implementation. Each emitted
    NeutralEvent is from real prebyte latent top/type/depth and actual
    observed operation program, no answer labels."""
    P=_Dispatch(M,A.L)
    try:yield from LSP.neutral_events(P,A,source)
    finally:P.close()

