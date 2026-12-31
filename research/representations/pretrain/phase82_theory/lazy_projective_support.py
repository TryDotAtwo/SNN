"""Exact unary positive-support propagation across prior score factors,
without global likelihood ADD. Rectangular allowed sets are a safe
overapproximation of positive prefix care, not full SAT inference."""
from collections import defaultdict,deque
from bisect import bisect_right,bisect_left
from latent_capture_factor import cap,uv,Refused
class Care:
    def __init__(self,A,max_edges=None):
        self.A=A;self.allowed=tuple(tuple(range(n))for n in A.D);self.dead=False;self.complete=True;self.roots={};self.uses=defaultdict(set);self.cap=cap(max_edges)
        self.edges=self.nodes=self.projections=self.removed=self.queue_pushes=self.refusals=0
    def edge(self):
        if self.cap is not None and self.edges>=self.cap:raise Refused("prior support edge cap")
        self.edges+=1
    def project(self,r):
        A=self.A;V=A.reachable((r,));self.projections+=1;self.nodes+=len(V);live={}
        for i in V:
            g,x=A.N[i]
            if g==A.n:live[i]=bool(x)
            else:
                H=[]
                for j in self.allowed[g]:self.edge();H.append(live[x[j]])
                live[i]=any(H)
        if not live[r]:return None
        S=self.roots[r];D={g:set()for g in S};gap=[0]*(len(S)+1);seen=set();todo=[r]
        def skip(g,h):
            i,j=bisect_right(S,g),bisect_left(S,h)
            if i<j:gap[i]+=1;gap[j]-=1
        skip(-1,A.head(r))
        while todo:
            i=todo.pop()
            if i in seen:continue
            seen.add(i);g,x=A.N[i]
            if g==A.n:continue
            for j in self.allowed[g]:
                self.edge();v=x[j]
                if not live[v]:continue
                D[g].add(j);skip(g,A.head(v));todo.append(v)
        c=0;R={}
        for i,g in enumerate(S):
            c+=gap[i];d=self.allowed[g]if c else tuple(j for j in self.allowed[g]if j in D[g])
            if not d:raise RuntimeError("positive path support projection")
            if d!=self.allowed[g]:R[g]=d
        return R
    def add(self,r):
        if self.dead:return
        A=self.A
        if type(r)!=int or not 0<=r<len(A.N):raise ValueError("support factor root")
        if r in self.roots and self.complete:return # repeated support constraint adds no information
        if r not in self.roots:
            S=tuple(sorted({A.head(i)for i in A.reachable((r,))if A.head(i)<A.n}));self.roots[r]=S
            for g in S:self.uses[g].add(r)
        # If prior cap interrupted closure, retain safe old restrictions;
        # future visits restart all known factors only if budget permits.
        if self.cap is not None and self.edges>=self.cap:
            self.complete=False;return
        todo=deque(sorted(self.roots)if not self.complete else(r,));queued=set(todo);self.queue_pushes+=len(todo);self.complete=True
        while todo:
            q=todo.popleft();queued.remove(q)
            try:D=self.project(q)
            except Refused:
                self.refusals+=1;self.complete=False;return
            if D is None:self.dead=True;return
            if not D:continue
            V=list(self.allowed)
            for g,d in D.items():
                self.removed+=len(V[g])-len(d);V[g]=d
                for p in sorted(self.uses[g]):
                    if p!=q and p not in queued:queued.add(p);todo.append(p);self.queue_pushes+=1
            self.allowed=tuple(V)
    def payload(self):
        # Named actual cache encoding of allowed domains and factor
        # scope/index pairs; derived from retained event roots on restore.
        return len(uv(len(self.allowed)))+sum(len(uv(len(v)))+sum(len(uv(j))for j in v)for v in self.allowed)+len(uv(len(self.roots)))+sum(len(uv(r))+len(uv(len(s)))+sum(len(uv(g))for g in s)for r,s in self.roots.items())
    def report(self):return dict(allowed=self.allowed,dead=self.dead,arc_consistent=self.complete,projections=self.projections,visited_records=self.nodes,
        decision_edges=self.edges,removed_options=self.removed,queue_pushes=self.queue_pushes,refusals=self.refusals,derived_cache_payload_bytes=self.payload(),reverse_index_records=sum(map(len,self.uses.values())))
