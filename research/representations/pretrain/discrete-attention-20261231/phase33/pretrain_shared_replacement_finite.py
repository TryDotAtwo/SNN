"""Exact finite arbitrary shared replacements by candidate-equivalence partition.
Same union factor graph contract; supports may vary with candidate.
"""
from fractions import Fraction as F
from collections import Counter
from dataclasses import dataclass
from shared_rat_graph import Factor,Graph,signed_score

@dataclass(frozen=True)
class Encoding:
    classes:tuple=None
    dense:tuple=None
    def size(self):return len(self.classes)if self.classes is not None else len(self.dense)

def bit_indices(m):
    while m:
        k=m&-m;yield k.bit_length()-1;m^=k

class Partition:
    """Exact pointwise semiring over candidate coordinates, represented by
    disjoint candidate masks having identical current message values.
    No approximate equality or hidden support prune.
    """
    def __init__(self,indices):
        self.indices=tuple(indices);self.D=len(self.indices);assert self.D>0
        self.full=(1<<self.D)-1;self.log=Counter();self.cache={}
        self.zero=Encoding(((F(0),self.full),));self.one=Encoding(((F(1),self.full),))
    def encode(self,v):
        assert len(v)==self.D
        C={}
        for j,x in enumerate(v):C[x]=C.get(x,0)|(1<<j)
        self.log['encoded_values']+=self.D
        self.log['largest_distinct_classes']=max(self.log['largest_distinct_classes'],len(C))
        return Encoding(tuple(sorted(C.items())))if len(C)<self.D else Encoding(dense=tuple(v))
    def decode(self,q):
        if q.dense is not None:return q.dense
        v=[None]*self.D
        for x,m in q.classes:
            for j in bit_indices(m):v[j]=x
        self.log['decoded_values']+=self.D
        return tuple(v)
    def masked(self,C):
        if len(C)<self.D:
            self.log['largest_distinct_classes']=max(self.log['largest_distinct_classes'],len(C))
            return Encoding(tuple(sorted(C.items())))
        # All masks singleton, no loss from falling back to dense.
        return Encoding(dense=self.decode(Encoding(tuple(C.items()))))
    def leaf(self,v):
        if v not in self.cache:self.cache[v]=self.encode(tuple(v[j]for j in self.indices))
        else:self.log['leaf_cache_hits']+=1
        return self.cache[v]
    def combine(self,a,b,mul):
        if mul:
            if a==self.zero or b==self.zero:return self.zero
            if a==self.one:return b
            if b==self.one:return a
        else:
            if a==self.zero:return b
            if b==self.zero:return a
        f=(lambda x,y:x*y)if mul else(lambda x,y:x+y)
        # Use pair intersections only when pair checks ≤ direct vector
        # arithmetic count; else vector. Conversion/check bitset cost
        # separate; structural heuristic, no hardware timing assumption.
        if a.classes is not None and b.classes is not None and len(a.classes)*len(b.classes)<=self.D:
            C={}
            self.log['partition_pair_tests']+=len(a.classes)*len(b.classes)
            for x,m in a.classes:
                for y,n in b.classes:
                    z=m&n
                    if not z:continue
                    u=f(x,y);self.log['partition_value_ops']+=1;C[u]=C.get(u,0)|z
            return self.masked(C)
        self.log['dense_value_ops']+=self.D
        return self.encode(tuple(f(x,y)for x,y in zip(self.decode(a),self.decode(b))))
    def add(self,a,b):return self.combine(a,b,False)
    def mul(self,a,b):return self.combine(a,b,True)

class Scalar:
    def __init__(self,j):self.j=j;self.log=Counter()
    zero=F(0);one=F(1)
    def leaf(self,v):self.log['leaf_values']+=1;return v[self.j]
    def add(self,a,b):self.log['scalar_value_ops']+=1;return a+b
    def mul(self,a,b):self.log['scalar_value_ops']+=1;return a*b

class FiniteGraph:
    """Each local table cell carries exact per-candidate rational weights.
    Absent structure can be represented by unity/zero masks if same union
    variables and factors are semantically valid. Otherwise caller must
    construct/replay each candidate's own graph, not guess equivalence.
    """
    def __init__(self,domains,factors,D):
        assert isinstance(D,int)and D>=1;self.D=D
        W=[Factor(f.scope,{k:tuple(map(F,v))for k,v in f.values.items()})for f in factors]
        self.g=Graph(domains,W,leaf_check=lambda v:len(v)==D and all(x>=0 for x in v),
                     leaf_cost=lambda v:len(v),neutral=(F(1),)*D)
    def all(self,indices):
        S=Partition(indices);z=self.g.run(S);return S.decode(z),dict(S.log,leaf_cache_entries=len(S.cache))
    def scalar(self,j):
        assert 0<=j<self.D
        S=Scalar(j);return self.g.run(S),dict(S.log)

def select_finite(queries,candidates,allowed=lambda key,bits:True,force_scalar=False):
    """Exact full finite optimum with arbitrary local substitutions.
    candidates=(key,bits) in fixed source column order. Invalid zero
    partition candidates are excluded, not treated as zero-likelihood laws.
    Equal graph-value signatures share one exact likelihood comparison.
    """
    C=tuple(candidates);D=len(C)
    assert all(isinstance(b,int)and b>=0 for k,b in C)
    I=tuple(j for j,(k,b)in enumerate(C)if allowed(k,b))
    if not I:return None,None,{'infeasible':True}
    Q=tuple((g,w)for g,w in queries if w);assert all(g.D==D and isinstance(w,int)for g,w in Q)
    G=tuple(dict.fromkeys(g for g,w in Q));V={};L=Counter();L['active_candidates']=len(I)
    for g in G:
        if force_scalar:
            rows=[]
            for j in I:
                v,l=g.scalar(j);rows.append(v)
                for k,n in l.items():
                    if k.startswith('peak_')or k.startswith('largest_'):L[k]=max(L[k],n)
                    else:L[k]+=n
            V[g]=tuple(rows)
        else:
            v,l=g.all(I);V[g]=v
            for k,n in l.items():
                if k.startswith('peak_')or k.startswith('largest_'):L[k]=max(L[k],n)
                else:L[k]+=n
    # Exact whole-objective equivalence after latent sums, potentially much
    # coarser than source-cell equivalence. Refinement via candidate keys
    # costs O(active*#graphs), not all pairs of completed classes.
    P={};invalid=0
    for k,j in enumerate(I):
        vals=tuple(V[g][k]for g in G)
        q=dict(zip(G,vals));L['signature_cells']+=len(G)
        if any(w<0 and not q[g]for g,w in Q):invalid+=1;continue
        if vals not in P or C[j][1]<C[P[vals]][1]:P[vals]=j
    L['invalid_partition_candidates']=invalid;L['objective_classes']=len(P)
    best=None;ans=None
    for vals,j in P.items():
        v=dict(zip(G,vals));z=signed_score(((v[g],w)for g,w in Q),C[j][1]);L['exact_priced_comparisons']+=1
        if best is None or z>best:best,ans=z,(j,*C[j])
    return best,ans,dict(L)
