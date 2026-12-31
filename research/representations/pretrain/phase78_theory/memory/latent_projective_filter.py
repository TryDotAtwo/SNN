"""Streaming positive symbolic graph filter, exact latent local
effects and physical alias IDs. Entire raw mass functions propagated
without conditional division. Optional auxiliary storage compaction."""
from dataclasses import dataclass
from collections import defaultdict
from latent_projective_graph import Graph,Effect,query,update,table_wire
from latent_symbolic_factor import Table
from latent_projective_eliminate import eliminate_aux
from latent_capture_factor import Work,cap,STOP
from stack_condition_core import uv,Refused
def bundle(A,arms):
    D=defaultdict(dict);Q={}
    for a in arms:
        k=(a.y,a.dst,a.table.scope,a.births,a.retire,a.rename,a.aliases);R=D[k];Q[k]=a
        for x,p in a.table.rows:R[x]=A.add(R.get(x,A.zero),p)
    return tuple(Effect(a.y,a.dst,Table.make(A,a.table.scope,D[k]),a.births,a.retire,a.rename,a.aliases)for k,a in Q.items())
@dataclass(frozen=True)
class Term:
    ctrl:object
    graph:Graph
def mixture_wire(T):
    T=tuple(T)
    if not T:return b'LSH1'+uv(0)
    A=T[0].graph.A;roots=[i for t in T for i in t.graph.roots()]
    b,at,n=A.arena_wire(roots);w=bytearray(b'LSH1'+b+uv(len(T)))
    for t in T:
        R=t.graph
        if R.A is not A:raise ValueError("shared arena")
        w+=uv(at[R.W])+uv(at[R.Z])+uv(len(R.live))
        for v,p in sorted(R.live.items()):w+=uv(v)+uv(p)
        w+=uv(len(R.C))
        for c in R.C:
            w+=uv(at[c.norm])+uv(len(c.factors))
            for f in c.factors:w+=table_wire(f,at)
    return bytes(w)
def coalesce(A,T):
    D={}
    for t in T:
        R=t.graph;k=(t.ctrl,tuple(sorted(R.live.items())),R.C)
        if k in D:
            q=D[k];D[k]=Term(t.ctrl,Graph(A,R.live,A.add(q.graph.W,R.W),R.C))
        else:D[k]=t
    return tuple(D.values())
class Filter:
    """Provider(h,ctrl,graph,selected) actual local disjoint proper
    arms. Live logical names only accessible; retired physical axes
    retained solely as representation. No natural boundary labels."""
    def __init__(self,A,ctrl,R,provider,work=None,max_terms=None):
        if R.A is not A:raise ValueError("arena")
        self.A=A;self.T=(Term(ctrl,R),);self.Z=R.Z;self.provider=provider;self.W=Work()if work is None else work;self.cap=cap(max_terms)
        self.h=b'';self.done=False;self.last=None;self.cache=None;self.queries=self.updates=self.arm_visits=self.bundled=self.coalesced=0;self.meters={};self.eliminations=[];self.peak_terms=1
    def arms(self,t,y):
        V=tuple(self.provider(self.h,t.ctrl,t.graph,y));self.arm_visits+=len(V);Q=bundle(self.A,V);self.bundled+=len(V)-len(Q);return Q
    def law(self):
        if self.done:raise ValueError("stopped")
        A=self.A;L={};B=[]
        for t in self.T:
            C={};D={}
            for e in self.arms(t,None):
                z=query(t.graph,e,self.W,C,D);L[e.y]=A.add(L.get(e.y,A.zero),z)
            B.append((C,D))
        if A.sum(L.values())!=self.Z:raise ValueError("symbolic full law normalization")
        self.last=L;self.cache=tuple(B);self.queries+=1
        return L
    def observe(self,y):
        if self.done or type(y)!=int or not 0<=y<=STOP:raise ValueError("selected byte")
        A=self.A;V=[];z=A.zero
        for i,t in enumerate(self.T):
            C,D=self.cache[i]if self.cache is not None else({}, {})
            for e in self.arms(t,y):
                if e.y!=y:raise ValueError("selected arm")
                if y==STOP:z=A.add(z,query(t.graph,e,self.W,C,D));continue
                R=update(t.graph,e,self.W,self.meters,D)
                if R is not None:
                    if self.cap is not None and len(V)>=self.cap:raise Refused("graph term cap")
                    V.append(Term(e.dst,R));z=A.add(z,R.Z)
        if self.last is not None and z!=self.last.get(y,A.zero):raise ValueError("selected effect mismatch")
        Q=coalesce(A,V)
        if y!=STOP and A.sum(t.graph.Z for t in Q)!=z:raise RuntimeError("graph coalescence")
        self.coalesced+=len(V)-len(Q);self.T=Q;self.Z=z;self.done=y==STOP;self.h+=b''if self.done else bytes((y,));self.last=self.cache=None;self.updates+=1;self.peak_terms=max(self.peak_terms,len(Q))
        return z
    def compact_aux(self,term_index,v,**kw):
        """Storage adoption checks full shared mixture wire too.
        Standalone graph lower excludes only its explicit replacement,
        not every possible cross-term byte sharing."""
        if self.done or type(term_index)!=int or not 0<=term_index<len(self.T):raise ValueError("term")
        T=list(self.T);q=T[term_index];R,d=eliminate_aux(q.graph,v,self.W,**kw)
        if R is not q.graph:
            T[term_index]=Term(q.ctrl,R);T=coalesce(self.A,T);before=len(mixture_wire(self.T));after=len(mixture_wire(T))
            d.update(full_mixture_before=before,full_mixture_candidate=after)
            # Storage-only outer gate; explicit caller needing a
            # query-first graph may use eliminate_aux directly under
            # declared workload contract.
            if after<before:
                if self.A.sum(t.graph.Z for t in T)!=self.Z:raise RuntimeError("aux elimination mass")
                self.T=T;self.last=self.cache=None
            else:d['adopted']=False;d['reason']="shared mixture wire not smaller"
        self.eliminations.append(d);return d
    def report(self):
        return dict(raw_bytes=len(self.h),terms=len(self.T),peak_terms=self.peak_terms,shared_graph_wire_bytes=len(mixture_wire(self.T)),
            arm_visits=self.arm_visits,bundled=self.bundled,queries=self.queries,updates=self.updates,coalesced=self.coalesced,
            normalizers=self.meters,eliminations=self.eliminations,work=self.W.report(),arena=self.A.report())
