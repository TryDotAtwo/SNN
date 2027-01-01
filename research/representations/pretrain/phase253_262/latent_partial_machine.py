"""Source-consistent partial Moore automaton congruence acquisition.

RPNI/EDSM state merging is prior art (Lang, Pearlmutter, Price 1998,
Results of the Abbadingo One DFA Learning Competition and a New
Evidence-Driven State Merging Algorithm, ICGI98). Our labels are
NOT supplied semantic latent labels: they are proposed source-derived
joint/query contrast partitions of actual physical feature cells.

Unlike a full raw trie default law, unobserved transitions and
nonterminal output labels are FREE. Congruence closure merges exactly
compatible demanded prefix states, then chooses actual compact row
completion and full-alphabet Moore minimization. Unknown strings have
explicit proper decoded semantics; no equivalence to previous unseen
trie law or global optimal grammar claim. Actual source likelihood
identical for a fixed partition only under unchanged complete provider,
render and class-head gauge; physical full CP and replay remain authority.
"""
from dataclasses import dataclass
from collections import Counter
from types import MappingProxyType
from latent_key_automaton import DFA,CellRow
from learned_span_operations import Transition
from causal_native_package import u
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused


class Skeleton:
    """Input-only actual raw feature prefix geometry reused over ANY
    proposed finite label partition. A shared machine must assign the
    same output to the same raw word across all its physical groups.
    """
    def __init__(self,cells,L,W):
        self.L=L;self.W=W;self.A=Arena(L);self.rows=[{}];self.depth=[0];self.terminal={};self.cells=tuple(sorted(set(cells)));self.groups=tuple(sorted({g for g,w in self.cells}))
        if any(type(g)is not int or g<0 or type(w)is not bytes for g,w in self.cells):raise ValueError('actual finite raw feature cells')
        try:
            self.A.add(2)
            for c in self.cells:
                p=0
                for b in c[1]:
                    W.charge(1,kind='actual partial classifier prefix geometry');r=self.rows[p];v=r.get(b)
                    if v is None:
                        v=len(self.rows);self.A.add(4);r[b]=v;self.rows.append({});self.depth.append(self.depth[p]+1)
                    p=v
                self.A.add(2);self.terminal[c]=p
            self.rows=tuple(MappingProxyType(r)for r in self.rows);self.depth=tuple(self.depth);self.terminal=MappingProxyType(self.terminal)
        except BaseException:self.close();raise
    def close(self):self.rows=();self.depth=();self.terminal={};self.A.close()
    def labels(self,desired):
        D=dict(desired);Z={}
        if not set(D)<=set(self.cells)or any(type(v)is not int or v<0 for v in D.values()):raise ValueError('actual finite source contrast partition')
        for c,p in self.terminal.items():
            y=D.get(c,0)
            if p in Z and Z[p]!=y:return None
            Z[p]=y
        return Z


@dataclass(frozen=True)
class Fold:
    owner:object
    epoch:int
    parents:tuple
    rows:tuple
    labels:tuple
    removed:int
    tested:int
    overlap:int


class Quotient:
    """Mutable source partial deterministic state quotient. Trial uses
    local DSU and copy-on-write row union; recursive successor equality
    closure is exact even when current graph has cycles. Incompatible
    terminal labels are the only semantic merge rejection.
    """
    def __init__(self,X,desired):
        self.X=X;self.L=X.L;self.W=X.W;self.A=Arena(self.L);self.parent=list(range(len(X.rows)));self.rows={i:r for i,r in enumerate(X.rows)};self.labels=X.labels(desired);self.epoch=0
        if self.labels is None:raise Refused('same raw value has incompatible source-proposed class labels')
        self.A.add(3*len(self.parent)+len(self.labels))
    def close(self):self.rows.clear();self.parent.clear();self.labels.clear();self.A.close()
    def find(self,x):
        while self.parent[x]!=x:x=self.parent[x]
        return x
    def fold(self,a,b):
        L=self.L;W=self.W;A=Arena(L);P={};R={};Y={};todo=[(a,b)];tested=overlap=removed=0
        def find(x):
            x=self.find(x)
            while x in P:x=P[x]
            return x
        def row(x):return R.get(x,self.rows[x])
        def label(x):return Y.get(x,self.labels.get(x))
        try:
            A.add(2)
            while todo:
                u,v=todo.pop();A.drop(2);W.charge(1,kind='actual partial Moore congruence fold');u=find(u);v=find(v)
                if u==v:continue
                if u>v:u,v=v,u
                a=label(u);b=label(v)
                if a is not None and b is not None:
                    if a!=b:return None
                    tested+=1
                Q=row(u);T=row(v);W.charge(len(Q)+len(T),kind='actual tied transition congruence closure')
                D=dict(Q);A.add(3+len(Q)+len(T));P[v]=u;removed+=1
                Y[u]=a if a is not None else b
                for x,j in T.items():
                    if x in D:
                        overlap+=1;A.add(2);todo.append((D[x],j))
                    else:D[x]=j
                R[u]=D
            # Only surviving local representatives published; all
            # shared edges are interpreted through the final DSU.
            B=tuple((i,MappingProxyType(r))for i,r in sorted(R.items())if find(i)==i)
            C=tuple((i,v)for i,v in sorted(Y.items())if find(i)==i)
            return Fold(self,self.epoch,tuple(sorted(P.items())),B,C,removed,tested,overlap)
        finally:A.close()
    def commit(self,T):
        if T.owner is not self or T.epoch!=self.epoch:raise ValueError('actual same immutable partial automaton epoch')
        # Retained rows replace references to original immutable
        # geometry; charge all newly allocated union payload once.
        self.A.add(sum(1+len(r)for i,r in T.rows)+len(T.parents)+len(T.labels))
        for i,j in T.parents:self.parent[i]=j;self.rows.pop(i);self.labels.pop(i,None)
        for i,r in T.rows:self.rows[i]=r
        for i,v in T.labels:
            if v is not None:self.labels[i]=v
            else:self.labels.pop(i,None)
        self.epoch+=1
    def frontier(self,R):
        red={self.find(i)for i in R};B=set()
        for i in red:
            for j in self.rows[i].values():
                self.W.charge(1,kind='actual partial automaton frontier');j=self.find(j)
                if j not in red:B.add(j)
        return red,B
    def complete(self):
        """One actual free-transition completion. Root-first actual
        demanded-byte BFS; unresolved transitions choose minimum
        physical default row, unresolved final label canonical0. Full
        all-string semantic minimization is optional and exact.
        """
        Q=[self.find(0)];I={Q[0]:0};W=self.W;L=self.L;A=Arena(L)
        try:
            A.add(2)
            for q in Q:
                for b,j in sorted(self.rows[q].items()):
                    W.charge(1,kind='actual partial automaton physical completion');j=self.find(j)
                    if j not in I:A.add(2);I[j]=len(Q);Q.append(j)
            R=[];Y=[];A.add(2*len(Q))
            for q in Q:
                D={b:I[self.find(j)]for b,j in self.rows[q].items()};C=Counter(D.values());m=len(D)
                if not D:d=0
                else:
                    all_cost=sum(1+len(Transition(j,b'').wire())for j in D.values())
                    d=min(C,key=lambda j:(len(Transition(j,b'').wire())+len(u(m-C[j]))+all_cost-C[j]*(1+len(Transition(j,b'').wire())),j))
                R.append(CellRow(d,tuple(sorted((b,j)for b,j in D.items()if j!=d))));Y.append(self.labels.get(q,0))
            return DFA(tuple(R),tuple(Y))
        finally:A.close()


@dataclass(frozen=True)
class Result:
    machine:object
    operation:object
    stats:dict
    complete_partition:bool


def infer(X,desired,*,policy='evidence',compact=True):
    """Actual finite red/blue state merge proposal on reusable source
    skeleton. Evidence prioritizes checked terminal agreement, then
    fewer partial states and overlapping transition constraints;
    'first' is lower-work exact compatible-merge proposal. Neither
    completeness over all consistent DFAs nor min physical CP claimed.
    If merge work refuses, caller may retain its existing full-trie
    or another already-priced actual candidate, never a false exclusion.
    """
    if policy not in ('first','evidence'):raise ValueError('actual finite proposal route')
    Q=Quotient(X,desired);R={0};trials=merges=promoted=checks=0
    try:
        while True:
            R,B=Q.frontier(R)
            if not B:break
            b=min(B,key=lambda i:(X.depth[i],i));best=None
            for a in sorted(R,key=lambda i:(X.depth[i],i)):
                trials+=1;T=Q.fold(a,b)
                if T is None:continue
                if policy=='first':best=T;break
                if best is None or (T.tested,T.removed,T.overlap)>(best.tested,best.removed,best.overlap):best=T
            if best is None:R.add(b);promoted+=1
            else:Q.commit(best);merges+=best.removed;checks+=best.tested
        D=Q.complete();M=D.minimize(X.L,X.W)if compact else D;o=M.operation(X.L,X.W,compact=False)
        # Verify the complete ACTUAL source mapping under final compact
        # machine, not just a candidate fold or arbitrary test subset.
        Y=dict(desired)
        for c in X.cells:
            X.W.charge(1+len(c[1]),kind='actual final partial machine source equality')
            if M.apply(c[1])!=Y.get(c,0):raise AssertionError('actual complete source partial machine disagreement')
        return Result(M,o,dict(prefixes=len(X.rows),partial_states=len(D.rows),states=len(M.rows),trials=trials,removed=merges,promoted=promoted,terminal_checks=checks,bytes=len(o.wire()),policy=policy),True)
    finally:Q.close()
