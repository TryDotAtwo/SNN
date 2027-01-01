"""Goal-directed semantic proof graphs for causal residual program invention.

No grammar/program-token enumeration. Given actual finite typed value
universe, causal leaf providers, and installed primitive semantics,
expand inverse PREIMAGES of desired residual outcomes. Hypergraph
shortest-proof DP finds cheapest LOCAL tree witness under the declared
additive tree tariff; not a global shared program or paid raw optimum.
Anti-unify multiple actual witness trees into shared multi-root typed
hole skeletons (including tied repeated holes), then evaluate actual
whole use panel with residual_inverse_join. All literal/new providers
must have actual code and causal deployment semantics.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter,deque
from itertools import product
from heapq import heappush,heappop
from predictive_state_operations import Refused

@dataclass(frozen=True)
class Value:
    sort:object;value:object
    def __post_init__(self):hash(self.sort);hash(self.value)

@dataclass(frozen=True)
class Leaf:
    sort:object;provider:object # actual existing executable provider identity
    def __post_init__(self):hash(self.sort);hash(self.provider)

@dataclass(frozen=True)
class Apply:
    sort:object;op:object;children:tuple
    def __post_init__(self):object.__setattr__(self,'children',tuple(self.children));hash(self.sort);hash(self.op)

@dataclass(frozen=True)
class Hole:
    sort:object;id:int

@dataclass(frozen=True)
class Primitive:
    key:object;inputs:tuple;output:object;run:object;tree_fee:int
    inverse:object=None # inverse(target, actual finite operand domains)->tuples
    inverse_complete:bool=False
    def __post_init__(self):
        object.__setattr__(self,'inputs',tuple(self.inputs));hash(self.key);hash(self.output)
        if type(self.tree_fee)is not int or self.tree_fee<=0 or not callable(self.run)or self.inverse is not None and not callable(self.inverse):raise ValueError('actual typed primitive/positive local tree record tariff')

@dataclass(frozen=True)
class Provider:
    value:Value;leaf:Leaf;tree_fee:int
    def __post_init__(self):
        if self.value.sort!=self.leaf.sort or type(self.tree_fee)is not int or self.tree_fee<0:raise ValueError('actual causal provider/value/declared tree fee')

@dataclass(frozen=True)
class Proofs:
    trees:dict
    costs:dict
    complete:bool
    demands:int
    value_nodes:int
    inverse_edges:int
    status:str

class Inverse:
    """Actual finite value universe is scope, not a guessed global
    grammar completeness claim. Complete installed inverse optionally
    accelerates. Otherwise exact direct VALUE tuple product fallback
    (not all expression/program combinations). Partial inverse used
    only if caller explicitly requests proposal, status unresolved.
    """
    def __init__(self,domains,primitives,W,record_cap=None,external=0):
        self.D={k:tuple(dict.fromkeys(v))for k,v in domains.items()};self.S={k:frozenset(v)for k,v in self.D.items()};self.P=tuple(primitives);self.by=defaultdict(list);self.W=W;self.cap=record_cap;self.ext=external
        if len({p.key for p in self.P})!=len(self.P)or any(p.output not in self.D or any(t not in self.D for t in p.inputs)for p in self.P):raise ValueError('actual finite typed primitive universe')
        for p in self.P:self.by[p.output].append(p)
        self.fixed=sum(map(len,self.D.values()))+len(self.D)+len(self.P)
    def charge(self,n,records,kind):
        if self.cap is not None and self.fixed+records>self.cap:raise Refused('inverse proof named records')
        self.W.charge(n,self.ext+self.fixed+records,kind)
    def preimages(self,p,target,proposal=False):
        A=tuple(self.D[k]for k in p.inputs)
        if p.inverse is not None and (p.inverse_complete or proposal):
            for z in p.inverse(target,A):
                v=tuple(z)
                if len(v)!=len(A)or any(x not in self.S[t]for t,x in zip(p.inputs,v))or p.run(v)!=target:raise ValueError('actual inverse semantic witness does not replay')
                yield v
        else:
            for v in product(*A):
                self.W.charge(1,self.ext+self.fixed,'inverse_direct_value_tuple')
                if p.run(v)==target:yield v
    def proofs(self,targets,providers,proposal=False):
        T=tuple(dict.fromkeys(targets));V=set();A=[];uses=defaultdict(list);leaf={};ret=0;complete=True;reason='complete finite inverse value graph';C={};choice={};H=[];serial=0
        for x in T:
            if not isinstance(x,Value)or x.sort not in self.S or x.value not in self.S[x.sort]:raise ValueError('actual finite residual target value')
        for p in providers:
            if p.value.sort not in self.S or p.value.value not in self.S[p.value.sort]:raise ValueError('causal leaf outside offered value universe')
            x=leaf.get(p.value)
            if x is None or p.tree_fee<x.tree_fee:leaf[p.value]=p
        Q=deque(T);queued=set(T)
        try:
            while Q:
                x=Q.popleft();V.add(x);self.charge(1,ret+len(V)+len(Q)+len(leaf),'inverse_goal_node')
                for p in self.by[x.sort]:
                    if proposal and p.inverse is not None and not p.inverse_complete:complete=False;reason='partial installed inverse proposal'
                    for z in self.preimages(p,x.value,proposal):
                        Y=tuple(Value(t,v)for t,v in zip(p.inputs,z));k=len(A);A.append((x,p,Y));ret+=len(Y)+1
                        for y,n in Counter(Y).items():
                            uses[y].append((k,n));ret+=1
                            if y not in queued:queued.add(y);Q.append(y)
                        self.charge(1,ret+len(queued)+len(leaf),'inverse_hyperedge')
        except (Refused,MemoryError,RecursionError)as e:complete=False;reason='partial inverse graph: '+(str(e)or type(e).__name__)
        # Generalized nonnegative Dijkstra/Knuth for additive TREE
        # derivations, repeated child counts charged. Positive op
        # record costs prevent an optimum cyclic self-proof.
        R=[len(Y)for x,p,Y in A];L=[p.tree_fee for x,p,Y in A]
        def push(x,c,a):
            nonlocal serial
            serial+=1;self.charge(1,ret+len(V)+len(leaf)+len(H)+len(C),'inverse_proof_frontier');heappush(H,(c,serial,x,a))
        try:
            for x,p in leaf.items():
                if x in queued:push(x,p.tree_fee,p.leaf)
            for i,(x,p,Y)in enumerate(A):
                if not Y:push(x,p.tree_fee,i)
            while H:
                c,_,x,a=heappop(H)
                if x in C:continue
                C[x]=c;choice[x]=a;self.charge(1,ret+len(V)+len(leaf)+len(H)+len(C),'inverse_proof_settle')
                for i,n in uses.get(x,()):
                    R[i]-=n;L[i]+=n*c;self.charge(1,ret+len(V)+len(leaf)+len(H)+len(C),'inverse_proof_join')
                    if not R[i]:push(A[i][0],L[i],i)
        except (Refused,MemoryError,RecursionError)as e:complete=False;reason='partial proof solve: '+(str(e)or type(e).__name__)
        memo={}
        def tree(x):
            if x in memo:return memo[x]
            a=choice[x]
            if isinstance(a,Leaf):z=a
            else:
                _,p,Y=A[a];z=Apply(x.sort,p.key,tuple(tree(y)for y in Y))
            memo[x]=z;return z
        out={};cost={}
        try:
            for x in T:
                if x in C:out[x]=tree(x);cost[x]=C[x]
        except (MemoryError,RecursionError):complete=False;reason='proof extraction resource partial'
        return Proofs(out,cost,complete,len(T),len(V),len(A),reason)

@dataclass(frozen=True)
class Skeleton:
    roots:tuple
    holes:tuple # sort by actual hole ID
    examples:tuple # hole ID -> tuple of distinct actual witness subtrees across examples
    def run(self,values,primitives,provider,context):
        if len(values)!=len(self.holes):raise ValueError('actual typed hole count')
        P={p.key:p for p in primitives};memo={}
        def go(t):
            if t in memo:return memo[t]
            if isinstance(t,Hole):v=values[t.id]
            elif isinstance(t,Leaf):v=provider(t.provider,context)
            else:
                p=P[t.op]
                if tuple(x.sort for x in t.children)!=p.inputs or t.sort!=p.output:raise ValueError('actual skeleton typing')
                v=p.run(tuple(go(x)for x in t.children))
            hash(v);memo[t]=v;return v
        return tuple(go(x)for x in self.roots)


def antiunify(programs):
    """Multi-root structural least general generalization in the
    declared first-order typed syntax. A tuple of differing witness
    subtrees reused at two sites becomes the SAME hole. Preserves
    actual repeated-argument constraints, not independent projection.
    Arbitrarily deep witness compositions (including unpaid children).
    This is a proposal of shared program topology, not exhaustive
    abstraction/library optimization or proof of generalization."""
    P=tuple(tuple(x)for x in programs)
    if not P or not P[0]or any(len(x)!=len(P[0])for x in P):raise ValueError('comparable actual witness roots')
    ids={};sort=[];example=[]
    def go(A):
        A=tuple(A);t=A[0];s=t.sort
        if any(x.sort!=s for x in A):raise ValueError('same typed witness output')
        if all(x==t for x in A):return t
        if all(isinstance(x,Apply)and isinstance(t,Apply)and x.op==t.op and len(x.children)==len(t.children)for x in A):return Apply(s,t.op,tuple(go(x)for x in zip(*(q.children for q in A))))
        k=ids.get(A)
        if k is None:k=len(sort);ids[A]=k;sort.append(s);example.append(tuple(dict.fromkeys(A)))
        return Hole(s,k)
    R=tuple(go(x)for x in zip(*P));return Skeleton(R,tuple(sort),tuple(example))


def proposed_skeletons(witnesses):
    """Actual residual-induced witness corpus. Group by common typed
    root operation signature, not hand-coded examples. Each input is
    (distinct causal context ID, tuple of actual trees, directed gain
    upper). Rank by observed optimistic gain coverage; no safe grammar
    exclusion, no invented probability. Include local witness roots
    as alternatives even if grouping has no common structure."""
    G=defaultdict(list);bank={}
    def signature(x):return (x.sort,x.op,len(x.children))if isinstance(x,Apply)else (x.sort,None,0)
    for c,R,u in witnesses:
        R=tuple(R);G[tuple(signature(x)for x in R)].append((c,R,u))
    def add(s,D):
        k=s.roots,s.holes;q=bank.get(k)
        if q is None:bank[k]=[s,dict(D)]
        else:
            old=q[0];q[0]=Skeleton(s.roots,s.holes,tuple(tuple(dict.fromkeys(a+b))for a,b in zip(old.examples,s.examples)))
            for c,u in D.items():q[1][c]=max(q[1].get(c,u),u)
    for X in G.values():
        # Individual topology and common multi-use abstraction both
        # offered. Repeated context IDs do not multiply evidence.
        D={}
        for c,R,u in X:
            D[c]=max(D.get(c,u),u);add(antiunify((R,)),{c:u})
        if len(D)>1:add(antiunify(tuple(R for c,R,u in X)),D)
    return tuple(sorted(((sum(D.values()),len(D),s)for s,D in bank.values()),key=lambda x:(-x[0],-x[1])))
