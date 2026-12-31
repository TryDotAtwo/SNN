"""Exact finite adaptive negative-evidence cache controls. Constructed only.
No data, no production verifier. Costs are declared rational units.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations,product
from collections import defaultdict,Counter
from math import comb
import random

def normalize(p):
    p={x:F(v) for x,v in p.items() if v}
    assert p and min(p.values())>0 and sum(p.values(),F(0))==1
    return p

def mean(p,c):return sum((v*c[x] for x,v in p.items()),F(0))
def conditional(p,f,failed):
    p=normalize(p);d={x:v for x,v in p.items() if f(x) not in failed};Z=sum(d.values(),F(0))
    return (Z,normalize({x:v/Z for x,v in d.items()})) if Z else (F(0),None)

def next_new_rejection(p,f,failed,gen):
    """Raw iid generator+lookup cost gen[x], until f(x) not failed."""
    Z,Q=conditional(p,f,failed)
    if not Z:return None,None
    return mean(p,gen)/Z,Q

def verified_cost(p,f,correct,stage_gen,verify,unknown=None):
    """Exact finite state Bellman for fixed deterministic truth class set.
    unknown[x] is probability of an inconclusive verifier outcome (no-op),
    otherwise sound success/reject. Fixed truth unaffected by repeats.
    stage_gen(F,Q) includes full expected generation/prep/lookup until
    next unseen raw sample, whose law Q=P|f not in F is same for all arms.
    All supports finite, no arbitrary budget for stateful policies.
    """
    p=normalize(p);correct=frozenset(correct)
    if unknown is None:unknown={x:F(0) for x in p}
    assert all(0<=u<1 for u in unknown.values())
    if not any(f(x) in correct for x in p):return None
    @lru_cache(None)
    def V(failed):
        assert not failed&correct
        Z,Q=conditional(p,f,failed);assert Z
        base=F(stage_gen(failed,Q))+mean(Q,verify);stay=F(0)
        for x,w in Q.items():
            u=F(unknown[x]);stay+=w*u
            if f(x) not in correct:
                base+=w*(1-u)*V(failed|{f(x)})
        assert stay<1
        return base/(1-stay)
    return V(frozenset())

def classes(p,f):
    return tuple(sorted({f(x) for x in p}))

def uniform_first(M,k):
    # Expected first position under uniform random permutation with k hits.
    return sum((F(comb(M-k,t),comb(M,t)) for t in range(M-k+1)),F(0))

def all_subsets(X):
    for n in range(len(X)+1):
        yield from map(frozenset,combinations(X,n))

def test():
    R=random.Random(20261231);C=Counter()
    for _ in range(50):
        n=R.randrange(2,6);raw=tuple(range(n));m=R.randrange(2,n+1)
        p0=[R.randrange(1,10) for _ in raw];p={x:F(p0[x],sum(p0)) for x in raw}
        f=lambda x:x%m
        X=classes(p,f)
        gc={x:F(R.randrange(1,15),R.randrange(1,5))for x in raw}
        vc={x:F(R.randrange(1,15),R.randrange(1,5))for x in raw}
        unk={x:F(R.randrange(0,3),4)for x in raw}
        # Exact stage costs for all possible sound negative sets.
        direct={F0:F(R.randrange(1,15),R.randrange(1,5)) for F0 in all_subsets(X) if len(F0)<len(X)}
        for F0 in direct:
            Z,Q=conditional(p,f,F0);g,Q2=next_new_rejection(p,f,F0,gc);assert Q==Q2
            a=F(1)-Z
            assert g==sum((mean(p,gc)*a**j for j in range(5)),F(0))+a**5*g
            for x,q in Q.items():assert q==p[x]/Z and f(x) not in F0
            C['stage_law_and_cost']+=1
        def old(F0,Q):return mean(p,gc)/conditional(p,f,F0)[0]
        def chosen(F0,Q):return min(old(F0,Q),direct[F0])
        # No correctness prior: same choice function at each F, test ALL A.
        for A in all_subsets(X):
            if not A:continue
            b=verified_cost(p,f,A,old,vc)
            q=verified_cost(p,f,A,chosen,vc)
            assert q<=b
            iid=(mean(p,gc)+mean(p,vc))/sum((w for x,w in p.items()if f(x)in A),F(0))
            assert b<=iid # cache verifier only; no lookup/storage fee in this control
            # Unknown verdict no-op does NOT enter failed set. Same stage
            # output/unknown transition law, still inequality under self-loop.
            a=verified_cost(p,f,A,old,vc,unk)
            d=verified_cost(p,f,A,chosen,vc,unk)
            assert d<=a
            C['all_correct_events']+=1;C['inconclusive_noop_events']+=1
    for M in range(1,13):
        for k in range(1,M+1):
            e=uniform_first(M,k);assert e==F(M+1,k+1) and e<=F(M,k)
            if k<M:assert e<F(M,k)
            C['uniform_without_replacement']+=1
    # Distinct raw proof spellings with equal semantic answer can share only
    # if failed key is sound for ALL variants. Here class x//2 known.
    p={0:F(1,4),1:F(1,4),2:F(1,4),3:F(1,4)};f=lambda x:x//2
    Z,q=conditional(p,f,{0});assert Z==F(1,2)and q=={2:F(1,2),3:F(1,2)}
    vc={0:F(1),1:F(9),2:F(2),3:F(8)}
    assert mean(q,vc)==5
    # Canonicalizing to raw variant 2 changes expected verifier cost; not
    # entitled to same-cost cancellation solely from semantic class law.
    assert mean({2:F(1)},vc)==2;C['raw_vs_semantic_cost']=1
    # A timeout/unknown cannot be treated as certified wrong.
    p={0:F(1)};f=lambda x:x;g={0:F(2)};v={0:F(3)}
    z=verified_cost(p,f,{0},lambda F0,Q:mean(p,g),v,{0:F(1,2)})
    assert z==10 and conditional(p,f,{0})[0]==0
    C['unsound_negative_timeout']=1
    # Exact membership representations of k-sets are injective: differing
    # sets distinguished by a membership query at symmetric difference.
    for M in range(1,9):
        X=tuple(range(M))
        for k in range(M+1):
            S=list(combinations(X,k));m={tuple(int(i in a)for i in X)for a in S}
            assert len(m)==comb(M,k)
            C['membership_distinct_sets']+=len(S)
    return dict(C)
if __name__=='__main__':print(test())
