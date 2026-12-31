"""Exact one-shot nominal equality attention with packed exception bindings or full KV fallback.
No corpus/labels; name objects stay opaque and are only tested for equality. Time/index lives outside the name domain.
"""
from fractions import Fraction
from dataclasses import dataclass
from random import Random
from math import comb,factorial
from itertools import combinations,permutations,product
from collections import Counter
import json

def ceilrat(q):return -(-q.numerator//q.denominator)
def budget(n,beta):
    beta=Fraction(beta)
    if not n>=1 or beta<1:raise ValueError('requires n>0 and beta>=1')
    a=Fraction(n-1)*(beta-1)/(beta+n-1);k=ceilrat(a)
    return k,k+1,(a/k if k else Fraction(0))

@dataclass(frozen=True)
class State:
    default:object
    edges:tuple
    switch:Fraction
    def sample(self,q,rng):
        for key,v in self.edges:
            if q==key:
                if self.switch.numerator==self.switch.denominator or rng.randrange(self.switch.denominator)<self.switch.numerator:return v
                break
        return self.default
    def law(self,q):
        p=Counter({self.default:Fraction(1)})
        for k,v in self.edges:
            if k==q:p[self.default]-=self.switch;p[v]+=self.switch;break
        return +p

def compile_one(bindings,n,beta,rng):
    # n certified by caller. Unique keys & values and disjoint sorts are semantic preconditions;
    # checking them at compile may require a full set; no false claim that this is free. One pass
    # keeps k+1 pair records transiently (one extra key) and an index before default key is discarded.
    k,_,a=budget(n,beta);cap=k+1;pool=[];seen=0
    for item in bindings:
        seen+=1
        if seen<=cap:pool.append(item)
        else:
            j=rng.randrange(seen)
            if j<cap:pool[j]=item
    if seen!=n:raise ValueError('declared cardinality mismatch')
    j=rng.randrange(len(pool));default=pool.pop(j)[1]
    return State(default,tuple(pool),a)

def rational_occupancy(n,m,r):
    if m<0 or n<1 or r<0:raise ValueError
    ways=[0]*(min(n,m)+1);ways[0]=1
    # count raw draws resulting in d distinct labels; precision scales with m log n
    for i in range(m):
        ways=[(d*x + ((n-d+1)*ways[d-1] if d else 0)) for d,x in enumerate(ways)]
    total=n**m;assert sum(ways)==total
    return Fraction(sum(ways[r+1:]),total)

def sparse_maps(n,m,k,l):
    # General finite compiler vertices for arbitrary one external key query:
    # tuple (fresh default, output when queried by key index 0, ..., by n-1).
    if n<0 or m<1 or k<0 or l<1:raise ValueError('invalid finite menu')
    for default in range(m):
        for z in range(min(k,n)+1):
            for exc in combinations(range(n),z):
                for v in product([j for j in range(m) if j!=default],repeat=z):
                    if len(set(v))+1>l:continue
                    out=[default]*(n+1)
                    for i,y in zip(exc,v):out[i+1]=y
                    yield tuple(out)

def price(C,k,l):
    # Exact separation oracle for linear scores on sparse deterministic maps, general small finite menu.
    # C first row rewards fresh, other rows visible key identities. Suitable as a reference, not always cheap.
    n=len(C)-1;m=len(C[0]);assert all(len(row)==m for row in C) and n>=0 and m>=1 and k>=0 and l>=1
    best=None
    for b in range(m):
        # unused extra labels cannot lower a maximum; only largest admissible alphabet size need be considered.
        for more in combinations([y for y in range(m) if y!=b],min(l-1,m-1)):
            V=(b,)+more;out=[b]*(1+n);sc=sum(row[b] for row in C);delta=[]
            for i,row in enumerate(C[1:],1):
                j=max(V,key=lambda j:row[j]);d=row[j]-row[b]
                if d>0:delta.append((d,i,j))
            for d,i,j in sorted(delta,reverse=True)[:k]:sc+=d;out[i]=j
            if best is None or sc>best[0]:best=(sc,tuple(out))
    return best

def check():
    # Exact population enumeration of all equally likely default + unordered exceptions, not Monte Carlo.
    # n=5 beta=2 tests a fractional switch and residual nonuniform weights; beta=1 and strong/moderate
    # integral thresholds exercise off, saturated and boundary branches.
    rec=[]
    for n,beta in [(1,5),(5,1),(5,Fraction(3,2)),(5,2),(5,6),(5,31)]:
        k,l,p=budget(n,beta);mass=[Counter() for q in range(n+1)];M=0
        for b in range(n):
            for R in combinations([i for i in range(n) if i!=b],k):
                S=State(('v',b),tuple((('k',i),('v',i)) for i in R),p);M+=1
                for q in range(n+1):mass[q].update(S.law(('k',q)))
        for q,mu in enumerate(mass):
            for i in range(n):
                want=Fraction(1,n) if q==n else Fraction(beta if q==i else 1,beta+n-1)
                assert mu['v',i]/M==want
        rec.append(dict(n=n,beta=str(beta),key_slots=k,value_slots=l,switch=str(p),compiled_states=M))
    # A weakly-dependent three-by-four score matrix crosschecks pricing vs all maps. This is not an LM eval.
    C=[(2,1,3,0),(5,8,2,3),(5,0,4,1),(4,1,2,8)];keys=2;values=2
    ps=price(C,keys,values);allmaps=list(sparse_maps(len(C)-1,len(C[0]),keys,values))
    assert ps[1] in allmaps and ps[0]==max(sum(C[i][v] for i,v in enumerate(f)) for f in allmaps)
    return dict(exact_law_checks=rec,generic_price_check=dict(maps=len(allmaps),score=ps[0]),occupancy_n5_m3_r2=str(rational_occupancy(5,3,2)),uses_corpus=False)
if __name__=='__main__':print(json.dumps(check(),indent=2))
