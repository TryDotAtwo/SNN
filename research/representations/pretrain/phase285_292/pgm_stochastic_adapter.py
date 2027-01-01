"""Actual PGM1 stochastic consuming-instrument adapter.

Finite certified local owned domains only. Stochastic branch tickets
choose before emitted symbol; deterministic template selected after
symbol may use actual causal outcome. No reconstruction from matching
gold, no availability-dependent renormalization, no resource failure
as neutral event. Complete output state includes all actual hidden
address/transport effects. The owner supplies public provider and
proper readout codec; this is not a whole raw language CP.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import gcd
from bayesian_marked_forest import Refused,guard,pbytes,u
from persistent_graph_program import Program,Result
from persistent_incidence_memory import Summary,Graph,glue
from typed_stochastic_blocks import Operation

def _f(x):
    if type(x)is int or isinstance(x,F):return F(x)
    raise ValueError("actual exact nonnegative ticket/probability")
def _idx(i,n):
    if type(i)is not int or not 0<=i<n:raise ValueError("actual typed operation/state index")
    return i

@dataclass(frozen=True)
class Branch:
    ticket:int
    default:object # None explicit no-write, or actual template ID
    overrides:tuple=() # actual observed port symbol -> template ID/None
    def __post_init__(self):
        if type(self.ticket)is not int or self.ticket<=0 or self.default is not None and(type(self.default)is not int or self.default<0)or type(self.overrides)is not tuple or tuple(sorted(set(y for y,t in self.overrides)))!=tuple(y for y,t in self.overrides)or any(type(y)is not int or y<0 or t is not None and(type(t)is not int or t<0)or t==self.default for y,t in self.overrides):
            raise ValueError("actual canonical stochastic edit branch")
    def template(self,y):
        for a,t in self.overrides:
            if a==y:return t
        return self.default
    def effect_wire(self):
        z=u(0 if self.default is None else self.default+1)+u(len(self.overrides))
        return z+b"".join(u(y)+u(0 if t is None else t+1)for y,t in self.overrides)
    def check(self,P,symbols):
        for t in (self.default,*(t for y,t in self.overrides)):
            if t is not None:_idx(t,len(P.templates))
        if any(y not in symbols for y,t in self.overrides):raise ValueError("actual emitted port dispatch")

@dataclass(frozen=True)
class Row:
    branches:tuple
    def __post_init__(self):
        if type(self.branches)is not tuple or not self.branches or any(not isinstance(a,Branch)for a in self.branches):raise ValueError("actual complete positive branch row")
        # Do not merge same deterministic template automatically:
        # distinct branch identity can carry different decoded emission.
        d=0
        for a in self.branches:d=gcd(d,a.ticket)
        if d!=1:raise ValueError("actual primitive ticket row")
    @property
    def total(self):return sum(a.ticket for a in self.branches)
    def wire(self,P,symbols):
        """Physical stochastic template dispatch body only. Actual
        emission/provider, PGM, domain and state wire separately priced."""
        for a in self.branches:a.check(P,symbols)
        return b"SGR1"+u(len(self.branches))+b"".join(u(a.ticket)+a.effect_wire()for a in self.branches)

@dataclass(frozen=True)
class Owned:
    graph:object # actual Graph or Summary
    address:object # complete immutable actual block-local handle/alias metadata
    def __post_init__(self):
        if not isinstance(self.graph,(Summary,Graph)):raise ValueError("actual graph block state")

def compose_summaries(A,L,*,owner_disjoint_certified=False):
    """Exact graph glue for independent physical owners with disjoint
    interiors and occurrence owners, same actual live boundary.
    Alias duplicate inputs already contracted by actual caller.
    """
    if not owner_disjoint_certified or not A or any(not isinstance(a.graph,Summary)for a in A):raise ValueError("actual exact disjoint summary glue certificate")
    g=A[0].graph
    from latent_rule_provenance import Arena
    h=Arena(L)
    try:
        for a in A[1:]:
            x=glue(g,a.graph,L);h.add(x.cells)
            if g is not A[0].graph:h.drop(g.cells)
            g=x
        return g
    finally:h.close()

class Packet:
    def __init__(self,op,L,held):self.operation=op;self.L=L;self.held=held;self.closed=False
    def close(self):
        if not self.closed:self.L.release(self.held);self.held=0;self.closed=True

def _rowmass(D,L):
    a=F(0)
    for p in D.values():L.charge();a+=p;guard(L,a)
    return a

def _neutral(g):
    live=g.live if isinstance(g,Summary)else g.live_types
    return Result(g,False,(),tuple((h,h)for h,t in live))

def build(P,key,ports,alias,out,symbols,domains,row,compose,emission,invocation,post,L,*,state_key,owner_certified=False):
    """Compile actual exhaustive local finite instrument table.

    domains[t] are actual distinct immutable Owned states. state_key
    returns exact canonical bytes for complete graph+address state.
    compose(inputs,L) -> composed actual graph; emission(branch_index,
    branch,inputs,graph,L) -> proper complete finite symbol mass BEFORE
    target; invocation(branch, y, inputs, graph,L) -> (args,fresh_ids)
    used AFTER y; post(inputs,graph,actual Result,branch_index,y,L) ->
    actual output Owned state. Public context is in decoded caller
    closures. No hidden input state dropped except declared consume.
    """
    if not owner_certified or not isinstance(P,Program)or not isinstance(row,Row)or not callable(state_key)or not all(map(callable,(compose,emission,invocation,post))):raise ValueError("actual complete PGM stochastic contract")
    domains=tuple(domains);ports=tuple(ports);alias=tuple(alias);symbols=tuple(symbols);U=[]
    if any(type(d)is not tuple for d in domains):raise ValueError("actual immutable finite domain roster")
    if len(ports)!=len(alias)or not symbols or tuple(sorted(set(symbols)))!=symbols:raise ValueError("actual alias/emitted port format")
    for t,j in zip(ports,alias):
        _idx(t,len(domains))
        if type(j)is not int or not 0<=j<=len(U):raise ValueError("actual physical alias pattern")
        if j==len(U):U.append(t)
        elif U[j]!=t:raise ValueError("same physical graph block type")
    _idx(out,len(domains))
    for a in row.branches:a.check(P,symbols)
    if any(not domains[t]for t in U+( [out] if out not in U else [])):raise ValueError("actual finite inhabited type")
    outkeys={};held=0;tmp=0
    try:
        for i,s in enumerate(domains[out]):
            if not isinstance(s,Owned):raise ValueError("actual graph block owner")
            k=state_key(s)
            if type(k)is not bytes or k in outkeys:raise ValueError("actual distinct exact output state key")
            n=4+len(k);L.take(n);tmp+=n;outkeys[k]=i
        R=[];total=row.total
        for A in product(*(domains[t]for t in U)):
            if any(not isinstance(s,Owned)for s in A):raise ValueError("actual typed input owner")
            g=compose(A,L)
            if not isinstance(g,(Summary,Graph))or g.spec!=P.spec:raise ValueError("actual same PGM composition")
            h=g.cells;L.take(h);mass={};mh=0
            try:
                for j,a in enumerate(row.branches):
                    E={};eh=0
                    try:
                        for y,p in emission(j,a,A,g,L):
                            p=_f(p)
                            if type(y)is not int or y not in symbols or y in E or p<0:raise ValueError("actual proper pretarget emitted row")
                            guard(L,p);n=2+pbytes((p,p));L.take(n);eh+=n;E[y]=p
                        if _rowmass(E,L)!=1:raise ValueError("actual full normalized emitted law")
                        for y,p in E.items():
                            if not p:continue
                            t=a.template(y)
                            if t is None:r=_neutral(g)
                            else:
                                args,new=invocation(a,y,A,g,L);r=P.invoke(g,t,args,new,L)
                            # Resource refusal propagates; only actual
                            # semantic _Inactive yields decoded neutral.
                            rh=0 if r.state is g else r.state.cells;L.take(rh)
                            try:
                                z=post(A,g,r,j,y,L)
                                if not isinstance(z,Owned)or z.graph.spec!=P.spec:raise ValueError("actual complete post-effect memory/address")
                                zh=0 if z.graph is r.state or z.graph is g else z.graph.cells;L.take(zh)
                                try:
                                    k=state_key(z);i=outkeys.get(k)
                                    if i is None or domains[out][i]!=z:
                                        raise Refused("actual complete output state domain unresolved; no map-to-nearest or dropped event")
                                    w=F(a.ticket,total)*p;guard(L,w);q=mass.get((y,i),F(0));v=q+w;guard(L,v)
                                    n=(4 if not q else 0)+pbytes((v,v))-(pbytes((q,q))if q else 0)
                                    if n>0:L.take(n);mh+=n
                                    elif n<0:L.release(-n);mh+=n
                                    mass[y,i]=v
                                finally:L.release(zh)
                            finally:L.release(rh)
                    finally:L.release(eh)
                if _rowmass(mass,L)!=1:raise ArithmeticError("actual complete proper joint emission/effect")
                z=tuple((y,i,p)for (y,i),p in sorted(mass.items())if p)
                n=2+sum(4+pbytes((p,p))for y,i,p in z);L.take(n);held+=n;R.append(z)
            finally:L.release(mh+h)
        op=Operation(key,ports,alias,out,symbols,tuple(R));return Packet(op,L,held)
    except BaseException:L.release(held);raise
    finally:L.release(tmp)

def mix_operations(operations,tickets,L,*,owner_certified=False):
    """Reuse complete actual deterministic/stochastic branch tables
    for a proposed physical positive ticket mixture. Same interface;
    exact closure equations may be obtained by typed_stochastic_blocks.
    Same actual ordered type state-ID domains, decoded provider and
    public context must be owner-certified (row shape alone insufficient).
    No source re-invocation of branches.
    """
    A=tuple(operations);W=tuple(tickets)
    if not owner_certified or not A or len(A)!=len(W)or any(type(w)is not int or w<0 for w in W)or not any(W):raise ValueError("actual candidate nonnegative ticket bank")
    sig=lambda a:(a.ports,a.alias,a.output,a.symbols,len(a.rows))
    if any(not isinstance(a,Operation)or sig(a)!=sig(A[0])for a in A):raise ValueError("actual same exhaustive operation interface")
    d=0
    for w in W:d=gcd(d,w)
    W=tuple(w//d for w in W);N=sum(W);R=[];held=0
    try:
        for rows in zip(*(a.rows for a in A)):
            D={};h=0
            try:
                for p,row in zip(W,rows):
                    if not p:continue
                    for y,j,z in row:
                        a=D.get((y,j),F(0));b=a+F(p,N)*z;guard(L,b)
                        n=(4 if not a else 0)+pbytes((b,b))-(pbytes((a,a))if a else 0)
                        if n>0:L.take(n);h+=n
                        elif n<0:L.release(-n);h+=n
                        D[y,j]=b
                if _rowmass(D,L)!=1:raise ArithmeticError("actual mixture proper")
                z=tuple((y,j,p)for (y,j),p in sorted(D.items()));n=2+sum(4+pbytes((p,p))for y,j,p in z);L.take(n);held+=n;R.append(z)
            finally:L.release(h)
        a=A[0];key=b"SGM1"+u(len(W))+b"".join(u(len(t.key))+t.key+u(w)for t,w in zip(A,W))
        return Packet(Operation(key,a.ports,a.alias,a.output,a.symbols,tuple(R)),L,held)
    except BaseException:L.release(held);raise
