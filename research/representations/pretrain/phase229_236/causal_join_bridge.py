"""Source-born connected latent join witnesses without row-subset enumeration.

Actual prior rows/role values define a bipartite incidence graph. Each
observed output slot supplies a GROUP of all compatible donor ports.
Group-Steiner subset DP (Dreyfus-Wagner) + shortest paths finds minimal
ADDITIVE GRAPH witness trees over arbitrary output arity, including
latent bridge rows that provide no rendered slot. This is a proposal
objective (shared physical recipe fields can couple); actual recipe CP,
full all-use likelihood and strong independent controls decide.
"""
from collections import defaultdict,Counter
from heapq import heappush,heappop
from itertools import product
from causal_join_emitter import Catalog,Atom,Recipe,Render,anchors_from_copies,refcode
from causal_native_package import u
from joint_latent_parse import Refused
from latent_rule_provenance import Arena


class Incidence:
    def __init__(self,view,ports):
        self.V=view;self.L=view.L;self.A=Arena(self.L);self.rows=[];self.donors=defaultdict(list)
        try:
            for route,R in sorted(ports.items()):
                R=tuple(R)
                for i,B in view.occurrence_rows(route,R):
                    k=len(self.rows);self.A.add(3+len(R)+sum(map(len,B)));self.rows.append((route,R,B))
                    for r,w in zip(R,B):self.A.add(2);self.donors[w].append((k,r))
            self.N=len(self.rows);self.values=tuple(sorted(self.donors));I={w:self.N+i for i,w in enumerate(self.values)}
            self.A.add(3*len(I)+self.N);self.edges=[];self.adj=[[]for _ in range(self.N+len(I))]
            self.cost=tuple(len(u(j))+len(u(t))+1 for (j,t),R,B in self.rows)+(0,)*len(I)
            for k,(route,R,B) in enumerate(self.rows):
                for r,w in zip(R,B):
                    v=I[w];c=1+len(refcode(r));i=len(self.edges)
                    self.A.add(7);self.edges.append((k,r,v,c));self.adj[k].append((v,i));self.adj[v].append((k,i))
        except BaseException:self.close();raise
    def close(self):
        self.rows.clear();self.donors.clear();self.edges=[];self.adj=[];self.values=();self.cost=();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


class Steiner:
    """Exact minimum of declared additive connected donor graph cost.

    Virtual slot endpoint cost is one output port field; graph traversal
    separately charges selected incidence edges. This can double-charge
    a reused port, and actual code has variable ULEB/ref dependencies:
    graph minimizer is a proposal, NOT certified global physical optimum.
    All actual compatible donors in every supplied group considered;
    all graph-optimal ties may stream subject to actual named resources.
    """
    def __init__(self,G,groups,W):
        self.G=G;self.L=G.L;self.W=W;self.A=Arena(self.L);self.groups=tuple(tuple(x)for x in groups);k=len(self.groups)
        if not k or any(not x for x in self.groups):raise ValueError('actual nonempty donor group geometry')
        # Finite subset DP admission from actual record/work budget,
        # before shifting/allocating the 2^k state dimension.
        if k>=max(1,(self.L.cells-self.L.live+1).bit_length())or k>=max(1,(W.cap-W.n+1).bit_length()):
            raise Refused('actual arbitrary-arity Steiner subset state capacity')
        self.full=(1<<k)-1;self.D={};self.P={};self.roots=();self.minimum=None
        try:
            self.A.add(2*self.full)
            for m in range(1,self.full+1):
                self.W.charge(1,kind='actual donor subset DP');D={};P={};Q=[];self.D[m]=D;self.P[m]=P
                def offer(v,x,p):
                    old=D.get(v)
                    if old is None or x<old:
                        if old is None:self.A.add(4)
                        else:self.A.drop(len(P[v])*3)
                        self.A.add(5);D[v]=x;P[v]=[p];heappush(Q,(x,v))
                    elif x==old and p not in P[v]:self.A.add(3);P[v].append(p)
                if m&(m-1)==0:
                    j=m.bit_length()-1
                    for r,p in self.groups[j]:
                        self.W.charge(1,kind='actual compatible endpoint donor')
                        offer(r,G.cost[r]+1+len(refcode(p)),(0,j,r,p))
                else:
                    a=(m-1)&m
                    while a:
                        b=m^a
                        if a<b:
                            X,Y=self.D[a],self.D[b]
                            if len(X)>len(Y):X,Y=Y,X
                            for v,x in X.items():
                                self.W.charge(1,kind='actual Steiner subset merge')
                                if v in Y:offer(v,x+Y[v]-G.cost[v],(1,a,b,v))
                        a=(a-1)&m
                # Nonnegative actual node/edge costs; all incidence
                # edges strictly positive so backpointers acyclic.
                while Q:
                    d,v=heappop(Q);self.A.drop(2);self.W.charge(1,kind='actual incidence shortest path')
                    if d!=D[v]:continue
                    for w,i in G.adj[v]:
                        self.W.charge(1,kind='actual compatible port equality incidence')
                        offer(w,d+G.edges[i][3]+G.cost[w],(2,v,i))
            Z=self.D[self.full]
            if Z:self.minimum=min(Z.values());self.roots=tuple(v for v,d in Z.items()if d==self.minimum)
        except BaseException:self.close();raise
    def close(self):self.D.clear();self.P.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def witnesses(self,*,all_ties=True):
        """Stream optimal actual port endpoints and edge sets. A tie
        choice may be explicitly deferred (never claimed complete).
        """
        def go(m,v):
            for p in self.P[m][v]:
                self.W.charge(1,kind='actual optimal connected witness reconstruction')
                if p[0]==0:yield ((p[1],p[2],p[3]),),frozenset()
                elif p[0]==1:
                    for A,E in go(p[1],v):
                        for B,F in go(p[2],v):yield A+B,E|F
                else:
                    for A,E in go(m,p[1]):yield A,E|{p[2]}
                if not all_ties:return
        for v in self.roots:
            for a,e in go(self.full,v):yield tuple((r,p)for j,r,p in sorted(a)),e
            if not all_ties:return


def recipe(G,anchors,ports,selected_edges):
    """Actual physical anonymous recipe from a witness incidence tree.
    Variable equality follows selected value nodes, not the concrete
    witness strings or per-frame row identities. Distinct raw source
    instances sharing the same physical atom syntax remain ordinary
    independent join atoms unless selected variables tie them.
    """
    D=defaultdict(list);P={};J={}
    def see(x):
        if x not in P:P[x]=x
        return x
    def root(x):
        while P[x]!=x:x=P[x]
        return x
    for z in ports:see(z)
    for i in sorted(selected_edges):
        r,p,v,c=G.edges[i];z=see((r,p));D[v].append(z)
    for A in D.values():
        if len(A)<2:continue
        a=root(A[0])
        for z in A[1:]:
            b=root(z)
            if b!=a:P[b]=a
    # Order actual physical atoms by output slot order first; remaining
    # bridge nodes use their physical route/port syntax, not source bytes.
    K=list(dict.fromkeys(r for r,p in ports));S={r for r,p in P}
    def refs(r):return tuple(sorted((p for k,p in P if k==r),key=lambda x:x.wire()))
    K.extend(sorted(S-set(K),key=lambda r:(G.rows[r][0],tuple(p.wire()for p in refs(r)),r)))
    A=[]
    for r in K:
        C=[]
        for p in refs(r):
            v=J.setdefault(root((r,p)),len(J));C.append((p,v))
        A.append(Atom(*G.rows[r][0],tuple(C)))
    R=Render(tuple(J[root(z)]for z in ports),anchors)
    return Recipe(tuple(A),R)


class BridgeCatalog(Catalog):
    """Physical reusable operation acquisition from observed source
    field and copied query slot equalities. No hidden answer labels,
    no supplied relation names or required intermediate path length.
    All compatible occurrences are endpoint groups. Optional separation
    by actual physical donor port choices avoids one arbitrary global
    minimum; all min graph witnesses (or explicit partial) per group.
    """
    def observe(self,V,target,spans,*,all_ties=True,all_physical=True,independent=True):
        if V.G.wire()!=self.G.wire()or V.bank.wire()!=self.bank.wire():raise ValueError('actual prior physical source bank')
        A,C=anchors_from_copies(target,spans);seen=set();self.frame_seen_cells=0
        if not C:
            self.put(Recipe((),Render((),A)),seen);self.frames+=1;return
        with Incidence(V,self.ports)as G:
            D=tuple(tuple(G.donors.get(w,()))for w in C)
            if any(not R for R in D):self.frames+=1;self.stats['uncovered_frames']+=1;return
            if all_physical:
                H=[]
                for R in D:
                    T=defaultdict(list)
                    for r,p in R:T[G.rows[r][0],p].append((r,p))
                    H.append(tuple(tuple(z)for k,z in sorted(T.items(),key=lambda a:(a[0][0],a[0][1].wire()))))
                O=product(*H)
            else:O=(D,)
            got=False
            for T in O:
                self.W.charge(1,kind='actual physical donor role combinations')
                with Steiner(G,T,self.W)as X:
                    self.stats['graph_solutions']+=1
                    if X.minimum is None:self.stats['disconnected_groups']+=1;continue
                    for ports,E in X.witnesses(all_ties=all_ties):
                        q=recipe(G,A,ports,E);self.put(q,seen);got=True;self.stats['optimal_witnesses']+=1
                        if independent:
                            for z in q.independent():self.put(z,seen)
            self.frames+=1
            if got:self.stats['connected_frames']+=1

