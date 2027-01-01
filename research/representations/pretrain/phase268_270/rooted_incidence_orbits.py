"""Exact rooted typed incidence graph orbits; optimistic partial quotient.

Consumes the actual sealed context_key_graph.GraphSet, no raw provider
replay and no lexical labels. Every proved merge is a type/port/alias/
multiplicity-preserving rooted WHOLE prior-context isomorphism. Unknown
comparisons under named budget stay distinct, so any all-equivariant
source likelihood upper using this partition remains safe. Not a
portable learned classifier; actual operation CP and scores separate.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from retrieval_observable import Refused

@dataclass(frozen=True)
class Component:
    labels:tuple
    adj:tuple # ordered tuple of (actual neighbor, ordered port-label tuple)
    roots:tuple # global value-node ID, None for incidence occurrence vertex
    @property
    def n(self):return len(self.labels)
    @property
    def tree(self):return sum(map(len,self.adj))==2*(self.n-1)

def components(G,ctx,L):
    """Compress exactly duplicate projected hyperedge rows to one
    occurrence-vertex type with multiplicity. Repeated argument alias
    becomes one adjacency carrying the complete ordered port set.
    Neither operation changes typed value-vertex isomorphism.
    """
    V=tuple(sorted(ctx.nodes.values()));I={v:i for i,v in enumerate(V)};n=len(V);E=set()
    L.take(w=n,c=2*n)
    for v in V:
        for e,j in G.incidence[v]:
            L.take(w=1)
            if e not in E:L.take(c=1);E.add(e)
    H=Counter()
    for e in E:
        x=G.edges[e];L.take(w=1+len(x.nodes),c=1+len(x.nodes))
        H[x.route,x.alias,tuple(I[v]for v in x.nodes)]+=1
    A=[[]for _ in range(n+len(H))];lab=[(0,G.node_types[v])for v in V];root=list(V);L.take(c=2*len(A)+n)
    for (r,a,N),k in sorted(H.items()):
        t=len(lab);lab.append((1,r,a,k));root.append(None);P=defaultdict(list)
        for j,v in enumerate(N):L.take(w=1,c=1);P[v].append(j)
        for v,Q in P.items():
            w=tuple(Q);L.take(c=2+len(w));A[v].append((t,w));A[t].append((v,w))
    seen=set()
    for i in range(len(A)):
        if i in seen:continue
        Q=[i];seen.add(i);L.take(c=1)
        for v in Q:
            for w,z in A[v]:
                L.take(w=1)
                if w not in seen:L.take(c=1);seen.add(w);Q.append(w)
        J={v:j for j,v in enumerate(Q)};L.take(c=3*len(Q)+sum(len(A[v])for v in Q))
        yield Component(tuple(lab[v]for v in Q),tuple(tuple(sorted((J[w],p)for w,p in A[v]))for v in Q),tuple(root[v]for v in Q))

class Trees:
    """All rooted signatures via exact rerooted tree messages. Shared
    physical source interner IDs are equality only (never CP values).
    """
    def __init__(self,L):self.L=L;self.I={}
    def sig(self,label,children):
        L=self.L;L.take(w=max(1,len(children)),c=1);C=tuple(sorted(children));k=label,C;v=self.I.get(k)
        if v is None:
            L.take(c=2+len(C));v=len(self.I);self.I[k]=v
        return v
    def all(self,C):
        if not C.tree or not C.n:raise ValueError("actual connected tree component")
        L=self.L;n=C.n;P=[-2]*n;P[0]=-1;O=[0];port=[None]*n;L.take(c=5*n)
        for v in O:
            for w,p in C.adj[v]:
                L.take(w=1)
                if w==P[v]:continue
                if P[w]!=-2:raise AssertionError("actual tree extent")
                P[w]=v;port[w]=p;O.append(w)
        if len(O)!=n:raise AssertionError("actual connected tree")
        D=[None]*n;U=[None]*n;S=[None]*n
        for v in reversed(O):
            D[v]=self.sig(C.labels[v],tuple((p,D[w])for w,p in C.adj[v]if P[w]==v))
        for v in O:
            A=tuple((p,U[v]if w==P[v]else D[w])for w,p in C.adj[v]);S[v]=self.sig(C.labels[v],A);M={}
            for w,p in C.adj[v]:
                if P[w]!=v:continue
                z=p,D[w];u=M.get(z)
                if u is None:
                    # Deleting one labeled identical child message.
                    B=list(A);B.remove(z);u=self.sig(C.labels[v],B);M[z]=u
                U[w]=u
        return min(S),tuple(S)

def _hist(A):return tuple(sorted(Counter(A).items()))
def invariant(C):
    # Same actual labels and labeled neighbor degree profiles necessary.
    return _hist((C.labels[i],_hist(p for j,p in C.adj[i]))for i in range(C.n))

def _intern(A,B):
    J={};X=tuple(J.setdefault(x,len(J))for x in A);Y=tuple(J.setdefault(y,len(J))for y in B)
    return X,Y,len(J)

def _refine(A,B,marks,L):
    ZA={v:i+1 for i,(v,w)in enumerate(marks)};ZB={w:i+1 for i,(v,w)in enumerate(marks)}
    C,D,k=_intern(tuple((a,ZA.get(i,0))for i,a in enumerate(A.labels)),tuple((b,ZB.get(i,0))for i,b in enumerate(B.labels)))
    L.take(c=A.n+B.n+2*len(marks))
    while True:
        L.take(w=A.n+B.n,c=A.n+B.n)
        if _hist(C)!=_hist(D):return None
        def one(X,G):
            Q=[]
            for v,a in enumerate(G.adj):
                L.take(w=1+len(a),c=1+len(a))
                Q.append((X[v],tuple(sorted((p,X[w])for w,p in a))))
            return Q
        X,Y,m=_intern(one(C,A),one(D,B))
        if m<k:raise AssertionError("actual monotone individualization")
        C,D=X,Y
        if m==k:
            if _hist(C)!=_hist(D):return None
            return C,D,m
        k=m

def isomorphic(A,B,L,rootA=None,rootB=None):
    """Complete exact individualization/refinement, finite named refusal
    UNKNOWN. No all-graph polynomial-time assertion. Distinguishes
    separate root condition and actual adjacency multiplicities/ports."""
    if A.n!=B.n or invariant(A)!=invariant(B):return False
    if (rootA is None)!=(rootB is None):raise ValueError("actual rooted comparison")
    if rootA is not None and(not 0<=rootA<A.n or not 0<=rootB<B.n):raise ValueError("actual roots")
    start=()if rootA is None else ((rootA,rootB),);Q=[start]
    L.take(c=1)
    while Q:
        marks=Q.pop();L.take(w=1)
        R=_refine(A,B,marks,L)
        if R is None:continue
        C,D,m=R
        if m==A.n:
            J={x:i for i,x in enumerate(D)};P=tuple(J[x]for x in C);L.take(c=2*A.n,w=A.n)
            if any(A.labels[i]!=B.labels[P[i]]or tuple(sorted((P[j],p)for j,p in A.adj[i]))!=B.adj[P[i]]for i in range(A.n)):
                continue
            return True
        X=defaultdict(list);Y=defaultdict(list)
        for i,c in enumerate(C):X[c].append(i)
        for j,d in enumerate(D):Y[d].append(j)
        _,c=min((len(v),k)for k,v in X.items()if len(v)>1);v=X[c][0]
        for w in reversed(Y[c]):
            L.take(c=1+len(marks)+1,w=1);Q.append(marks+((v,w),))
    return False

class Cycles:
    def __init__(self,L):
        self.L=L;self.U=defaultdict(list);self.R=defaultdict(list);self.n=0;self.r=0;self.calls=0;self.yes=0;self.no=0
    def _eq(self,A,B,a=None,b=None):
        self.calls+=1;v=isomorphic(A,B,self.L,a,b)
        if v:self.yes+=1
        else:self.no+=1
        return v
    def all(self,C):
        L=self.L;I=invariant(C);u=None
        for v,A in self.U[I]:
            if self._eq(C,A):u=v;break
        if u is None:
            u=self.n;self.n+=1;L.take(c=1);self.U[I].append((u,C))
        R={}
        for i,v in enumerate(C.roots):
            if v is None:continue
            key=u,C.labels[i],_hist(p for j,p in C.adj[i]);r=None
            for z,A,j in self.R[key]:
                if self._eq(C,A,i,j):r=z;break
            if r is None:
                r=self.r;self.r+=1;L.take(c=1);self.R[key].append((r,C,i))
            R[i]=r
        return u,R

@dataclass(frozen=True)
class OrbitColoring:
    owner:object
    colors:tuple
    complete:bool
    receipt:dict
    reason:object
    @property
    def scope(self):return "whole_rooted_typed_incidence_iso"
    @property
    def stable(self):return self.complete # exact full-orbit scope, not local rounds
    @property
    def rounds(self):return 0
    @property
    def counts(self):return (len(set(self.colors)),)
    def check(self,G):
        if self.owner is not G or not G.sealed or len(self.colors)!=len(G.node_types):raise ValueError("actual same complete source graph")
    def lookup(self,G,i,namespace,raw):
        self.check(G);return self.colors[G.contexts[i].nodes[namespace,raw]]

def classify(G,L):
    """Complete graph-context rooted orbit classes if admitted. Otherwise
    only proved merges: every unprocessed context's occurrence nodes keep
    their own unique colors, no collision with previously interned class.
    All comparisons are analysis only; no source color IDs in model.
    """
    if not G.sealed:raise ValueError("actual sealed source graph")
    N=len(G.node_types);L.take(c=N);C=list(range(N));T=Trees(L);R=Cycles(L);I={};done=trees=cycles=0;reason=None
    try:
        for ctx in G.contexts:
            A=[]
            for X in components(G,ctx,L):
                if X.tree:
                    trees+=1;u,S=T.all(X);A.append(((0,u),tuple((v,(0,S[i]))for i,v in enumerate(X.roots)if v is not None)))
                else:
                    cycles+=1;u,S=R.all(X);A.append(((1,u),tuple((v,(1,S[i]))for i,v in enumerate(X.roots)if v is not None)))
            H=Counter(u for u,B in A);pending=[]
            for u,B in A:
                H[u]-=1
                # Whole rooted context, not its connected component only.
                other=tuple(sorted((k,n)for k,n in H.items()if n))
                for v,s in B:
                    key=s,other;g=I.get(key)
                    if g is None:
                        L.take(c=1+len(other));g=N+len(I);I[key]=g
                    L.take(c=1);pending.append((v,g))
                H[u]+=1
            # Commit only after complete context classification.
            for v,g in pending:C[v]=g
            done+=1
    except Refused as e:reason=str(e)
    return OrbitColoring(G,tuple(C),reason is None,dict(contexts=len(G.contexts),completed=done,tree_components=trees,cyclic_components=cycles,tree_signatures=len(T.I),cyclic_classes=R.n,cyclic_root_classes=R.r,iso_calls=R.calls,iso_yes=R.yes,iso_no=R.no,colors=len(set(C)),named=L.receipt()),reason)

