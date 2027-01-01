"""Exact finite anchored typed SUPPORT graph equivalence.

Scope: arbitrary constant-free positive relational/CQ/Datalog Boolean
observers, actual physical latest anchors as constants, typed domain.
Primitive multiplicities, raw spelling, inequality, and arbitrary graph
witness rendering are NOT in this observer contract. Two structures
have the same all-positive-existential theory iff mutually
homomorphic; positive least-support-rule closure preserves every hom.

Optional primitive-alias-colored relation symbols preserve exact
within-PRIMITIVE-tuple alias tests only. They do NOT justify arbitrary
inequality or full alias tests on derived support tuples. Default pure
equality-positive theory. Exact source class oracle, NOT a deployed
fingerprint feature. Resource uncertainty yields finer unique classes,
safe only as an optimistic free-head likelihood upper.
"""
from dataclasses import dataclass
from collections import defaultdict
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from deterministic_relation_program import Graph

def alias(X):
    D={};return tuple(D.setdefault(v,len(D))for v in X)

@dataclass(frozen=True)
class Structure:
    ports:tuple # actual physical typed route schema
    types:tuple # temporary local abstract vertex types
    relations:tuple # physical ordered primitive route support sets
    anchors:tuple # actual route order, None or ordered vertex constants
    colored:bool=False
    def __post_init__(self):
        if type(self.ports)is not tuple or type(self.types)is not tuple or type(self.relations)is not tuple or type(self.anchors)is not tuple or len(self.ports)!=len(self.relations)or len(self.ports)!=len(self.anchors)or type(self.colored)is not bool:raise ValueError("actual finite anchored typed support")
        for S,R,A in zip(self.ports,self.relations,self.anchors):
            for X in (*R,*(()if A is None else(A,))):
                if type(X)is not tuple or any(type(i)is not int or not 0<=i<len(self.types)for i in X)or tuple(self.types[i]for i in X)!=S:raise ValueError("actual ordered typed tuple support")
    @property
    def n(self):return len(self.types)
    @property
    def cells(self):return 3+len(self.types)+sum(1+sum(1+len(X)for X in R)for R in self.relations)+sum(1+(0 if q is None else len(q))for q in self.anchors)
    @classmethod
    def from_graph(cls,G,latest,L,*,colored=False):
        if not isinstance(G,Graph)or not G.valid or G.L is not L or type(colored)is not bool:raise ValueError("actual deterministic prior graph")
        # Raw spellings determine TEMPORARY enumeration only; never
        # enter comparison labels, bucket or class ID criterion.
        V=tuple(sorted(G.values,key=lambda v:(v.sort,v.key)));D={v:i for i,v in enumerate(V)};R=[]
        for U in G.rows:
            Q=tuple(sorted(tuple(D[v]for v in X)for X in U));L.charge(1+sum(1+len(X)for X in Q));R.append(Q)
        A=[]
        for j,s in enumerate(G.S.ports):
            q=latest.get(j)
            if q is None:A.append(None);continue
            if tuple(v.sort for v in q)!=s or any(v not in D for v in q):raise ValueError("actual prior anchor domain")
            A.append(tuple(D[v]for v in q))
        return cls(G.S.ports,tuple(v.sort for v in V),tuple(R),tuple(A),colored)
    def invariant(self):
        """Necessary mutual-hom invariants only (never degree/size
        or WL hash, which are NOT hom-equivalence invariants)."""
        D={};A=tuple(None if q is None else tuple(D.setdefault(v,len(D))for v in q)for q in self.anchors)
        R=tuple(tuple(sorted({alias(X)for X in U}))if self.colored else bool(U)for U in self.relations)
        return self.ports,self.colored,tuple(sorted(set(self.types))),A,R
    def without(self,v):
        """Induced substructure after removing one unanchored vertex."""
        if any(q is not None and v in q for q in self.anchors):raise ValueError("cannot remove actual named anchor")
        def f(j):return j-int(j>v)
        R=tuple(tuple(tuple(f(j)for j in X)for X in U if v not in X)for U in self.relations)
        A=tuple(None if q is None else tuple(f(j)for j in q)for q in self.anchors)
        return Structure(self.ports,self.types[:v]+self.types[v+1:],R,A,self.colored)

def hom(A,B,L):
    """Exact typed constant-preserving hom A->B. General finite CSP
    with sound arc consistency then exhaustive assignment. Unknown
    resource refusal is never false.
    """
    if A.colored!=B.colored or A.ports!=B.ports:raise ValueError("actual same physical support signature")
    # Anchor availability is part of the observable contract; missing
    # constant cannot be silently assigned any target value.
    T=defaultdict(set)
    for j,t in enumerate(B.types):T[t].add(j)
    D=[set(T[t])for t in A.types]
    if any(not U for U in D):return False
    for x,y in zip(A.anchors,B.anchors):
        if(x is None)!=(y is None):return False
        if x is None:continue
        if len(x)!=len(y):raise ValueError("actual same anchor port schema")
        for i,j in zip(x,y):
            if j not in D[i]:return False
            D[i]={j}
    C=tuple((r,X)for r,U in enumerate(A.relations)for X in U)
    H=Arena(L)
    try:
        H.add(A.n+B.n+sum(len(U)for U in D)+sum(2+len(X)for r,X in C))
        def propagate(D):
            changed=True
            while changed:
                changed=False
                for r,X in C:
                    U=Arena(L)
                    try:
                        J=set(X);U.add(2+3*len(X)+sum(len(D[i])for i in J))
                        V={i:set()for i in X};ok=False;Q=alias(X)if A.colored else None
                        L.charge(1+len(X))
                        for Y in B.relations[r]:
                            L.charge(1+len(Y))
                            if Q is not None and alias(Y)!=Q:continue
                            E={};valid=True
                            for i,j in zip(X,Y):
                                if j not in D[i]or i in E and E[i]!=j:valid=False;break
                                E[i]=j
                            if not valid:continue
                            ok=True
                            for i,j in E.items():V[i].add(j)
                        if not ok:return False
                        for i,S in V.items():
                            W=D[i]&S
                            if not W:return False
                            if W!=D[i]:D[i]=W;changed=True
                    finally:U.close()
            return True
        def search(D):
            L.charge();R=Arena(L)
            try:
                R.add(A.n+sum(len(U)for U in D))
                if not propagate(D):return False
                J=[i for i,U in enumerate(D)if len(U)>1]
                if not J:return True # every atom checked by propagate
                i=min(J,key=lambda i:(len(D[i]),i))
                for j in sorted(D[i]):
                    Q=list(D);Q[i]={j}
                    # propagate replaces sets, never mutates shared
                    # other domains, so recursive shallow copy safe.
                    if search(Q):return True
                return False
            finally:R.close()
        try:return search(D)
        except RecursionError as e:raise Refused("actual finite support hom stack")from e
    finally:H.close()

def equivalent(A,B,L):
    if A.invariant()!=B.invariant():return False
    return hom(A,B,L)and hom(B,A,L)

def core(A,L):
    """Optional exact core reduction: if A maps into induced A-v
    while preserving anchors, restriction is mutual-hom equivalent.
    Repeat until no unanchored vertex removable. Every noninjective
    endomorphism misses such a vertex, so completed result a core.
    Resource failure returns last proved equivalent structure plus
    complete=False, not assertion of minimum core.
    """
    C=A;H=Arena(L)
    try:
        H.add(C.cells)
        while True:
            fixed={v for q in C.anchors if q is not None for v in q};change=False
            for v in range(C.n):
                if v in fixed:continue
                D=C.without(v);T=Arena(L)
                try:
                    T.add(D.cells)
                    if hom(C,D,L):
                        H.close();H=T;T=None;C=D;change=True;break
                finally:
                    if T is not None:T.close()
            if not change:return C,True
    except Refused:return C,False
    finally:H.close()

class Catalog:
    """Actual source partition into proved mutual-hom classes.
    Representatives retained by necessary invariant bucket. Any
    resource-refused comparison/context can stay unique (finer
    partition), safe for optimistic free-head upper only. No
    serialized hidden graph label in deployable model.
    """
    def __init__(self,L,*,reduce=False):
        self.L=L;self.H=Arena(L);self.reduce=reduce;self.buckets=defaultdict(list);self.labels=[];self.next=0;self.unknown=0;self.comparisons=0;self.reduced=0;self.complete=True
    def close(self):self.buckets.clear();self.labels=[];self.H.close()
    def add_unknown(self):
        k=self.next;self.next+=1;self.unknown+=1;self.complete=False;self.labels.append(k);return k
    def add(self,A):
        if not isinstance(A,Structure):raise ValueError("actual source support structure")
        L=self.L
        try:
            if self.reduce:
                Q,done=core(A,L);self.reduced+=A.n-Q.n;A=Q
                # A partially reduced core is still exact hom-equivalent,
                # can be compared directly without assuming minimality.
            b=A.invariant();R=self.buckets[b]
            for k,B in R:
                self.comparisons+=1
                if equivalent(A,B,L):self.labels.append(k);return k
            self.H.add(A.cells+3);k=self.next;self.next+=1;R.append((k,A));self.labels.append(k);return k
        except Refused:return self.add_unknown()
    def receipt(self):
        return dict(contexts=len(self.labels),classes=self.next,unknown_unique=self.unknown,comparisons=self.comparisons,removed_vertices=self.reduced,complete=self.complete,scope="all positive equality CQ/Datalog support observer class oracle, no count/raw renderer/fingerprint claim")

