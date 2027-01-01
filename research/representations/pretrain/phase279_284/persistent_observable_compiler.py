"""Exact observable recurrent linear quotient of typed graph profile memory.

Declared COMPLETE finite public boundary modes/primitive action alphabet,
and actual observer bindings (including every guard/readout). Reachable
span generated from actual initial state via actual linear graph actions,
then all observer pullbacks closed. Minimal linear chart on the declared
reachable vector spaces over verified finite prime field or Q. Not an
arbitrary nonlinear finite-state bit lower; unknown actions/guards need
full summary/direct replay or a new closure. Source-only, no source IO.
"""
from dataclasses import dataclass
from collections import defaultdict,deque
from latent_coordinate_operations import Field,Basis,RowSolver
from retrieval_observable import Refused as AlgebraRefused
from joint_latent_parse import Refused as RuntimeRefused
from latent_rule_provenance import Arena
from persistent_incidence_memory import Summary,fresh,append,transport,seal,drop,edit,glue,observe
from persistent_incidence_rewrite import rewrite

@dataclass(frozen=True)
class Action:
    tag:int
    args:tuple
    # 0 fresh(h,t), 1 append(route,ports,copies), 2 transport(mapping),
    # 3 seal(h), 4 drop(h), 5 profile edit(op), 6 rewrite(op,handles),
    # 7 glue fixed known disjoint piece (linear in previous state).
    def apply(self,M,L):
        t,a=self.tag,self.args
        if t==0:return fresh(M,*a)
        if t==1:return append(M,*a,L)
        if t==2:return transport(M,*a,L)
        if t==3:return seal(M,*a,L)
        if t==4:return drop(M,*a,L)
        if t==5:return edit(M,*a,L)
        if t==6:return rewrite(M,*a,L)
        if t==7:return glue(M,*a,L)
        raise ValueError("actual declared linear graph action")

@dataclass(frozen=True)
class Command:
    source:int
    target:int
    action:Action

@dataclass(frozen=True)
class Observer:
    mode:int
    pattern:int
    bindings:tuple=()

@dataclass(frozen=True)
class Domain:
    modes:tuple # canonical actual boundary metadata (handle,type) tuples
    commands:tuple
    observers:tuple
    initial_mode:int
    initial:Summary
    def __post_init__(self):
        n=len(self.modes)
        if not isinstance(self.initial,Summary)or not self.initial.patterns or type(self.modes)is not tuple or len(set(self.modes))!=n or type(self.initial_mode)is not int or not 0<=self.initial_mode<n or self.initial.live!=self.modes[self.initial_mode]:
            raise ValueError("actual finite recurrent boundary domain")
        for m in self.modes:
            if type(m)is not tuple or tuple(sorted(m))!=m or len({h for h,t in m})!=len(m)or any(type(h)is not int or h<0 or type(t)is not int or t<0 for h,t in m):raise ValueError("actual boundary mode")
        for c in self.commands:
            if not isinstance(c,Command)or not isinstance(c.action,Action)or any(type(i)is not int or not 0<=i<n for i in(c.source,c.target)):raise ValueError("actual complete finite transition alphabet")
        for o in self.observers:
            if not isinstance(o,Observer)or type(o.mode)is not int or not 0<=o.mode<n or type(o.pattern)is not int or not 0<=o.pattern<len(self.initial.patterns):raise ValueError("actual finite observer")
            if type(o.bindings)is not tuple or tuple(sorted(set(v for v,h in o.bindings)))!=tuple(v for v,h in o.bindings):raise ValueError("actual root binding")
            P=self.initial.patterns[o.pattern];B=dict(self.modes[o.mode])
            if any(type(v)is not int or not 0<=v<len(P.types)or type(h)is not int or h not in B for v,h in o.bindings):raise ValueError("actual observer boundary handle")

def _flat(M,K):
    D={}
    for j,b in enumerate(M.banks):
        for s,z in b:
            v=K.q(z)
            if v:K.L.take(c=1);D[j,s]=v
    return D

def _add_into(A,B,x,K):
    if not x:return
    for i,a in B.items():
        v=K.add(A.get(i,0),K.mul(x,a))
        if v:
            if i not in A:K.L.take(c=1)
            A[i]=v
        elif i in A:del A[i]

def _scale(A,x,K):
    K.L.take(c=len(A));return {i:K.mul(x,a)for i,a in A.items()}

class Chart:
    """Retains original independent ACTUAL reachable summary vectors,
    so transitions are evaluated on valid nonnegative/residue states,
    not a fictitious rational signed graph.
    """
    def __init__(self,K,A):self.K=K;self.A=A;self.rows={};self.states=[]
    def reduce(self,v):
        K=self.K;w=dict(v);c={}
        while w:
            p=max(w);r=self.rows.get(p)
            if r is None:break
            z,h=r;a=w[p]
            _add_into(w,z,K.sub(0,a),K);_add_into(c,h,a,K)
        return w,c
    def offer(self,M):
        K=self.K;r,c=self.reduce(_flat(M,K))
        if not r:return None,c
        p=max(r);a=K.inv(r[p]);j=len(self.states);h={j:1};_add_into(h,c,-1,K)
        self.A.add(M.cells);self.states.append(M);self.rows[p]=_scale(r,a,K),_scale(h,a,K)
        return j,{j:1}
    def solve(self,M):
        r,c=self.reduce(_flat(M,self.K))
        if r:raise ValueError("actual state outside compiled reachable span")
        return c

def _dense(c,n):return tuple(c.get(i,0)for i in range(n))
def _pull(w,columns,K):
    K.L.take(c=len(columns))
    return tuple(K.dot(w,c)for c in columns)

@dataclass(frozen=True)
class State:
    mode:int
    coordinates:tuple

@dataclass(frozen=True)
class Quotient:
    domain:Domain
    p:int
    reachable:tuple
    dimensions:tuple
    matrices:tuple # command -> target row x source column
    reads:tuple # observer -> row over its actual mode
    initial:State
    def step(self,S,command,K):
        if K.p!=self.p or type(command)is not int or not 0<=command<len(self.domain.commands):raise ValueError("actual compiled transition field")
        c=self.domain.commands[command]
        if S.mode!=c.source or len(S.coordinates)!=self.dimensions[S.mode]:raise ValueError("actual recurrent source mode")
        return State(c.target,tuple(K.dot(w,S.coordinates)for w in self.matrices[command]))
    def read(self,S,observer,K):
        if K.p!=self.p or type(observer)is not int or not 0<=observer<len(self.domain.observers):raise ValueError("actual compiled observation")
        o=self.domain.observers[observer]
        if S.mode!=o.mode or len(S.coordinates)!=self.dimensions[S.mode]:raise ValueError("actual recurrent observer mode")
        z=K.dot(self.reads[observer],S.coordinates)
        # Exact integer count on actual reachable states, rational chart
        # coordinates internally allowed. Formal span vectors need not be
        # legal predictive memory; caller only deploys actual trajectory.
        if not self.p:
            if z<0 or getattr(z,"denominator",1)!=1:raise ValueError("actual nonnegative integer observer on valid trajectory")
            return int(z)
        return z

@dataclass(frozen=True)
class Result:
    quotient:object
    status:str
    reachable:tuple
    observable:tuple
    algebra:dict
    reason:object

def compile(D,L,B):
    """Actual arithmetic/runtime source-independent semantic compile.
    L bounds graph transition executions; B bounds sparse/dense field
    elimination. Both charged in full. No capped quotient called exact.
    """
    if not isinstance(D,Domain):raise ValueError("actual declared transition domain")
    p=D.initial.modulus or 0;K=Field(p,B);A=Arena(L);C=tuple(Chart(K,A)for _ in D.modes);O=[];reason=None;X=None
    outgoing=defaultdict(list);incoming=defaultdict(list)
    for j,c in enumerate(D.commands):outgoing[c.source].append(j);incoming[c.target].append(j)
    columns=[{}for _ in D.commands];Q=deque()
    try:
        j,init=C[D.initial_mode].offer(D.initial)
        if j is not None:Q.append((D.initial_mode,j))
        # Reachable span via actual independent states.
        while Q:
            m,i=Q.popleft();S=C[m].states[i]
            for j in outgoing[m]:
                cmd=D.commands[j];T=cmd.action.apply(S,L)
                if T.live!=D.modes[cmd.target]or T.spec!=D.initial.spec or T.patterns!=D.initial.patterns or T.modulus!=D.initial.modulus:raise ValueError("actual declared primitive target mode")
                k,c=C[cmd.target].offer(T);B.take(c=1+len(c));columns[j][i]=c
                if k is not None:Q.append((cmd.target,k))
        n=tuple(len(c.states)for c in C);M=[]
        for j,cmd in enumerate(D.commands):
            B.take(c=n[cmd.source]*n[cmd.target])
            M.append(tuple(_dense(columns[j][i],n[cmd.target])for i in range(n[cmd.source])))
        # Original actual observers and all pullbacks. Keep independent
        # original row forms, derive induced update from row span.
        B0=tuple(Basis(k,K)for k in n);O=[[]for _ in n];base=[];Q=deque()
        def offer(m,r):
            if B0[m].offer(r):
                B.take(c=len(r));O[m].append(r);Q.append((m,r))
        for o in D.observers:
            r=tuple(K.q(observe(S,o.pattern,L,dict(o.bindings)))for S in C[o.mode].states)
            B.take(c=len(r));base.append(r);offer(o.mode,r)
        while Q:
            m,r=Q.popleft()
            for j in incoming[m]:
                cmd=D.commands[j];offer(cmd.source,_pull(r,M[j],K))
        # Exact observer rows descend and every allowed update maps
        # equivalent latent columns to equivalent next-mode columns.
        solver=tuple(RowSolver(O[m],n[m],K)for m in range(len(n)));T=[];R=[]
        for j,c in enumerate(D.commands):
            T.append(tuple(solver[c.source].express(_pull(r,M[j],K))for r in O[c.target]))
        for o,r in zip(D.observers,base):R.append(solver[o.mode].express(r))
        v=_dense(init,n[D.initial_mode]);s=State(D.initial_mode,tuple(K.dot(r,v)for r in O[D.initial_mode]))
        X=Quotient(D,p,n,tuple(map(len,O)),tuple(T),tuple(R),s)
    except (AlgebraRefused,RuntimeRefused)as e:reason=str(e)
    finally:A.close()
    return Result(X,"complete"if X is not None else "refused",tuple(len(c.states)for c in C),tuple(map(len,O)),B.receipt(),reason)

