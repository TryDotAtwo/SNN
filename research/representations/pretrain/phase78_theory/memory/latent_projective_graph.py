"""Exact positive symbolic projective factor graphs. Scalar path
weight W times local factors, each connected component cached norm.
No joint materialization or per-step conditional division required.
Logical live names may alias one physical variable; released private
variables may remain charged auxiliary coordinates.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from math import prod
from latent_symbolic_factor import Table,Rep
from latent_symbolic_decision import Arena
from latent_symbolic_filter import scalar,join,project,rename,groups,contract
from latent_capture_factor import Work,cap
from stack_condition_core import uv,pq,Decode,Refused
def mul(A,V):
    z=A.one
    for x in V:z=A.mul(z,x)
    return z
def factor_key(f):return f.scope,f.rows
def normalized_group(Fs):return tuple(sorted(Fs,key=factor_key))
@dataclass(frozen=True)
class Component:
    factors:tuple
    norm:int
    @property
    def scope(self):return tuple(sorted(set().union(*(set(f.scope)for f in self.factors))))
class Graph:
    """One actual latent term's unnormalized joint event law. Internal
    constructor trusts component norm functions; create or restore
    verifies them. No arbitrary partial factors are discarded."""
    def __init__(self,A,live,W,C):
        self.A=A;self.live=dict(live);self.W=W
        self.C=tuple(sorted((Component(normalized_group(c.factors),c.norm)for c in C),key=lambda c:c.scope))
        if any(type(v)!=int or v<1 or type(p)!=int or p<1 for v,p in self.live.items())or not 0<=W<len(A.N):raise ValueError("live binding/scalar")
        S=set()
        for c in self.C:
            s=set(c.scope)
            if not s or S&s or not s&set(self.live.values())or not 0<=c.norm<len(A.N):raise ValueError("component/private scope")
            if len(groups(c.factors)[0])!=1 or any(not f.scope for f in c.factors):raise ValueError("connected graph component")
            S|=s
            for f in c.factors:f.check(A)
        if not set(self.live.values())<=S:raise ValueError("free live variable")
        self.scope=tuple(sorted(S));self.Z=mul(A,(W,*(c.norm for c in self.C)))
    @classmethod
    def create(cls,A,live,Fs,W,work,old=None,meters=None,extra_cache=None):
        """Integrate scalars and disconnected entirely-dead components.
        Untouched exact norm functions reused across all same-use edits.
        Retire only semantic live names; attached internal aux retained.
        """
        def bump(k):
            if meters is not None:meters[k]=meters.get(k,0)+1
        cache={}if old is None else{c.factors:c.norm for c in old.C}
        if extra_cache is not None:cache.update(extra_cache)
        G,Q=groups(Fs);w=mul(A,(W,*(q.total(A)for q in Q)));C=[]
        if w==A.zero:return None
        L=set(live.values())
        for s,F0 in G:
            F0=normalized_group(F0);n=cache.get(F0)
            if n is None:n=contract(A,F0,(),work).total(A);bump("normalizer_contracts")
            else:bump("normalizer_reuses")
            if n==A.zero:return None
            if L&set(s):C.append(Component(F0,n))
            else:w=A.mul(w,n);bump("dead_components_integrated")
        if w==A.zero:return None
        R=cls(A,live,w,C)
        if R.Z==A.zero:return None
        return R.canonical()
    def canonical(self):
        # Dense physical variable renaming in existing order; exact
        # logical alias map preserved. No graph-isomorphism claim.
        D={v:i+1 for i,v in enumerate(self.scope)}
        if all(v==x for v,x in D.items()):return self
        return Graph(self.A,{k:D[v]for k,v in self.live.items()},self.W,tuple(Component(tuple(rename(self.A,f,D)for f in c.factors),c.norm)for c in self.C))
    def aux(self):return tuple(v for v in self.scope if v not in set(self.live.values()))
    def factors(self):return tuple(f for c in self.C for f in c.factors)
    def roots(self):return(self.W,self.Z,*(c.norm for c in self.C),*(i for c in self.C for f in c.factors for x,i in f.rows))
    def wire(self):
        b,at,n=self.A.arena_wire(self.roots());w=bytearray(b'LSG1'+b+uv(at[self.W])+uv(at[self.Z])+uv(len(self.live)))
        for v,p in sorted(self.live.items()):w+=uv(v)+uv(p)
        w+=uv(len(self.C))
        for c in self.C:
            w+=uv(at[c.norm])+uv(len(c.factors))
            for f in c.factors:w+=table_wire(f,at)
        return bytes(w)
    @classmethod
    def load(cls,w,work=None,max_nodes=None,max_apply=None):
        if w[:4]!=b'LSG1':raise ValueError("graph wire")
        D=Decode(w,4);A,N=read_arena(D,max_nodes,max_apply);s,z=D.u(),D.u()
        live={}
        for _ in range(D.count()):
            k,v=D.u(),D.u()
            if k in live:raise ValueError("logical map")
            live[k]=v
        C=[];W=Work()if work is None else work
        for _ in range(D.count()):
            n=D.u();Fs=tuple(read_table(D,N)for _ in range(D.count()))
            if n>=N or contract(A,Fs,(),W).total(A)!=n:raise ValueError("component norm")
            C.append(Component(Fs,n))
        R=cls(A,live,s,C)
        if z>=N or R.Z!=z or D.i!=len(w)or R.wire()!=w:raise ValueError("canonical graph state")
        return R
    def event_marginal(self,names,W):
        """Full unnormalized term marginal of requested logical reads.
        Same physical alias yields diagonal coordinates, never redraw.
        Untouched comp norms multiply; no conditional division."""
        names=tuple(sorted(set(names)))
        if not set(names)<=set(self.live):raise ValueError("dead/private auxiliary is not a semantic read")
        R=set(self.live[v]for v in names);Fs=[];z=self.W;A=self.A
        for c in self.C:
            s=set(c.scope)&R
            if s:Fs.append(contract(A,c.factors,s,W))
            else:z=A.mul(z,c.norm)
        f=contract(A,Fs,R,W);ix=tuple(f.scope.index(self.live[v])for v in names)
        X=Table.make(A,names,{tuple(x[i]for i in ix):A.mul(z,p)for x,p in f.rows})
        if X.total(A)!=self.Z:raise RuntimeError("event marginal mass")
        return X
    def report(self):
        b,at,n=self.A.arena_wire(self.roots())
        return dict(wire_bytes=len(self.wire()),reachable_nodes=n,arena_wire_bytes=len(b),live_names=len(self.live),physical_vars=len(self.scope),auxiliary_vars=len(self.aux()),
            components=len(self.C),factors=sum(len(c.factors)for c in self.C),rows=sum(len(f.rows)for f in self.factors()))
def table_wire(f,at,rename_ids=None):
    D={}if rename_ids is None else rename_ids
    w=bytearray(uv(len(f.scope))+b''.join(uv(D.get(v,v))for v in f.scope)+uv(len(f.rows)))
    # Dense renaming is order-preserving, row key order unchanged.
    for x,i in f.rows:w+=b''.join(map(uv,x))+uv(at[i])
    return bytes(w)
def read_table(D,N):
    s=tuple(D.u()for _ in range(D.count()));R=[]
    for _ in range(D.count()):
        x=tuple(D.u()for _ in s);i=D.u()
        if i>=N:raise ValueError("root")
        R.append((x,i))
    return Table(s,R)
def read_arena(D,max_nodes=None,max_apply=None):
    S=tuple(D.count()for _ in range(D.count()));A=Arena(S,max_nodes,max_apply);N=D.count()
    if N<2:raise ValueError("mandatory constants")
    for i in range(N):
        k=D.byte()
        if k==0:j=A.const(D.q())
        elif k==1:
            g=D.u()
            if g>=len(S):raise ValueError("group")
            C=tuple(D.u()for _ in range(S[g]))
            if any(x>=i for x in C):raise ValueError("child-first")
            j=A.node(g,C)
        else:raise ValueError("node")
        if i!=j or i<2 and(A.N[i][0]!=len(S)or A.N[i][1]!=i):raise ValueError("canonical node table")
    return A,N
@dataclass(frozen=True)
class Effect:
    y:int
    dst:object
    table:Table # LOGICAL old/new names, may alias
    births:tuple=()
    retire:tuple=()
    rename:tuple=()
    aliases:tuple=() # (fresh logical name, existing surviving logical name)
    def __post_init__(self):
        object.__setattr__(self,'births',tuple(self.births));object.__setattr__(self,'retire',tuple(self.retire));object.__setattr__(self,'rename',tuple(tuple(x)for x in self.rename));object.__setattr__(self,'aliases',tuple(tuple(x)for x in self.aliases))
    def transform(self,R):
        A=R.A;B=set(self.births);T=set(self.retire);D=dict(self.rename);S=dict(self.aliases);L=set(R.live)
        if type(self.y)!=int or not 0<=self.y<=256 or len(B)!=len(self.births)or len(T)!=len(self.retire)or len(D)!=len(self.rename)or len(S)!=len(self.aliases)or B&L or not T<=L or any(type(v)!=int or v<1 for v in B)or not B<=set(self.table.scope)or not set(self.table.scope)<=L|B:raise ValueError("logical effect")
        self.table.check(A);M=dict(R.live);n=max(R.scope,default=0)+1
        for v in sorted(B):M[v]=n;n+=1
        # Diagonalize actual aliases, never create independent copies.
        scope=tuple(sorted({M[v]for v in self.table.scope}));rows={}
        for x,p in self.table.rows:
            E={};ok=True
            for v,b in zip(self.table.scope,x):
                t=M[v]
                if t in E and E[t]!=b:ok=False;break
                E[t]=b
            if ok:
                k=tuple(E[v]for v in scope)
                if k in rows:raise RuntimeError("logical diagonal uniqueness")
                rows[k]=p
        f=Table.make(A,scope,rows);reads=set(scope)&set(R.scope)
        live={v:p for v,p in M.items()if v not in T}
        if not set(D)<=set(live)or any(type(v)!=int or v<1 for v in D.values())or len({D.get(v,v)for v in live})!=len(live):raise ValueError("logical rename")
        live={D.get(v,v):p for v,p in live.items()}
        if set(S)&set(live)or any(type(v)!=int or v<1 for v in S)or not set(S.values())<=set(live):raise ValueError("alias target")
        old=dict(live)
        for v,t in S.items():live[v]=old[t]
        return f,reads,live
def query(R,e,W,cache=None,norm_cache=None):
    A=R.A;f,reads,live=e.transform(R);k=tuple(sorted(reads))
    if cache is not None and k in cache:z,q,Fs=cache[k]
    else:
        z=R.W;Q=[];Fs=[]
        for c in R.C:
            s=reads&set(c.scope)
            if s:Q.append(contract(A,c.factors,s,W));Fs.extend(c.factors)
            else:z=A.mul(z,c.norm)
        q=contract(A,Q,reads,W)
        if cache is not None:cache[k]=(z,q,Fs)
    n=contract(A,(q,f),(),W).total(A)
    if norm_cache is not None and f.scope:norm_cache[normalized_group(tuple(Fs)+(f,))]=n
    return A.mul(z,n)
def update(R,e,W,meters=None,norm_cache=None):
    f,reads,live=e.transform(R)
    return Graph.create(R.A,live,R.factors()+(f,),R.W,W,old=R,meters=meters,extra_cache=norm_cache)
