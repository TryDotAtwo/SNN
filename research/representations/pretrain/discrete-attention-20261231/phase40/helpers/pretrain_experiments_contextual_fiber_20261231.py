"""Feature-fiber relaxation for contextual latent operand learning.
Exact upper and robust margin certificates for ALL weights in a declared feature grammar.
The relaxation is deliberately larger than independent low-rank attention.
"""
from collections import defaultdict,Counter
from fractions import Fraction as F
from itertools import product
from math import prod
from dataclasses import dataclass

@dataclass(frozen=True)
class Item:
    value:object
    # Features actually available to this declared role selector; hashable raw-derived key.
    key:object

def fiber(O):
    G=defaultdict(Counter)
    for z in O:G[z.key][z.value]+=1
    return dict(G)

def signature(G):
    # Proportional total occurrence counts are enough for equal normalized fiber weights.
    n=sum(sum(c.values())for c in G.values())
    return {k:F(sum(c.values()),n)for k,c in G.items()} if n else {}

def conditional(groups,run):
    if any(not g for g in groups):return F(1),{}
    den=prod(sum(G.values())for G in groups)
    D=defaultdict(F);b=F(0)
    for z in product(*(G.items()for G in groups)):
        q=F(prod(v for _,v in z),den);y=run(*(x for x,_ in z))
        if y is None:b+=q
        else:D[y]+=q
    assert b+sum(D.values(),F(0))==1
    return b,dict(D)

@dataclass(frozen=True)
class World:
    # One question-only branch/role operand list per op, same branch list across group.
    # Global causal router context must be equivalent across worlds if using shared relaxation.
    branches:tuple
    base_mode:object
    base_prob:object
    target:object

def compile_group(worlds,ops):
    """Compile common columns for all possible shared logit values.
    ops are input-only immutable functions with None=invalid→base.
    All worlds must have same normalized occurrence fiber sizes per branch & slot.
    Caller must certify identical accessible operation/router context; not inferred from targets.
    Output columns: pure base and each conditionally uniform semantic fiber tuple.
    A full relaxation permits ANY shared probability over these columns, including zero tickets;
    independent roles or shared feature gates can only reduce this feasible set."""
    W=tuple(worlds);assert W and all(len(w.branches)==len(ops)for w in W)
    G=[tuple(tuple(fiber(O)for O in R)for R in w.branches)for w in W]
    C=[tuple((F(1),{})for w in W)];labels=[None]
    for j,run in enumerate(ops):
        S=[tuple(signature(g)for g in G[k][j])for k in range(len(W))]
        assert S[0] and all(s==S[0]for s in S), 'different normalized feature-fiber counts'
        if any(not g for g in G[0][j]):continue # pure base duplicate
        for K in product(*(tuple(g)for g in G[0][j])):
            C.append(tuple(conditional([G[k][j][l][f]for l,f in enumerate(K)],run)
                           for k in range(len(W))))
            labels.append((j,K))
    return labels,C

def mass(w,Q,y):
    b,D=Q;return b*w.base_prob(y)+D.get(y,F(0))

def target_vectors(worlds,columns):
    return [tuple(mass(w,Q,w.target)for w,Q in zip(worlds,C))for C in columns]

def pointwise_upper(worlds,columns):
    P=target_vectors(worlds,columns)
    return tuple(max(p[i]for p in P)for i in range(len(worlds)))

def relative_likelihood_bound(worlds,columns,anchor,weights=None):
    """Exact AMGM relative to ANY positive anchor; strict <1 excludes every column mixture.
    Marginal class target vectors, not raw response NLL; no class labels used in generation."""
    W=tuple(worlds);n=len(W);a=tuple(anchor);b=tuple(weights or (1,)*n)
    assert len(a)==len(b)==n and all(x>0 for x in a)and all(isinstance(x,int)and x>0 for x in b)
    S=sum(b)
    U=max(sum((z*p/x for z,p,x in zip(b,P,a)),F(0))
          for P in target_vectors(W,columns))/S
    return U**S

def margin_universe(worlds,columns):
    """Complete target-independent competitor universe: base mode + all native atoms for each world.
    Target used solely to construct evaluation inequalities. No supplied target candidate generator."""
    out=[]
    for i,w in enumerate(worlds):
        K={w.base_mode}
        for C in columns:K.update(C[i][1])
        out.extend((i,y,y<w.target)for y in sorted(K-{w.target}))
    return out

def margin_matrix(worlds,columns,rows):
    return tuple(tuple(mass(worlds[i],C[i],worlds[i].target)-mass(worlds[i],C[i],y)
                       for i,y,strict in rows)for C in columns)

def repair_impossible(worlds,columns,multipliers):
    """Multipliers map (world index, competitor class, strict tie-loss bool) to nonnegative rationals.
    Valid certified impossibility of all-world exact lex-first MAP if max weighted margin <0;
    equality also impossible when a strict needed margin has positive multiplier.
    Caller can search multipliers via numerical LP, but certificate checks all exact columns.
    Unproven choice of multipliers yields unknown, never a false impossibility.
    """
    R=tuple(multipliers);a=tuple(multipliers[r]for r in R)
    legal=set(margin_universe(worlds,columns))
    assert set(R)<=legal and all(z>=0 for z in a)and any(a)
    M=margin_matrix(worlds,columns,R)
    U=max(sum((x*y for x,y in zip(a,P)),F(0))for P in M)
    return U,U<0 or U==0 and any(z>0 and strict for z,(_,_,strict)in zip(a,R))

def evaluate_mixture(worlds,columns,tickets):
    assert len(tickets)==len(columns)and all(x>=0 for x in tickets)and sum(tickets)>0
    t=sum(tickets);M=[]
    for i,w in enumerate(worlds):
        K={w.base_mode}
        for C in columns:K.update(C[i][1])
        P={y:sum((z*mass(w,C[i],y)/t for z,C in zip(tickets,columns)),F(0))for y in K}
        y=min(K,key=lambda v:(-P[v],v));M.append((y,P[y]))
    return M

def selftest():
    # Two same accessible feature signatures; desired one left/right choice differs.
    # Direct source output depends only on causal inputs, not target.
    G=(Item(0,'a'),Item(1,'b'))
    B=lambda x:F(1,2)if x in (0,1)else F(0)
    W=(World(((G,),),0,B,0),World(((G,),),0,B,1))
    op=(lambda x:x,)
    labels,C=compile_group(W,op);assert len(C)==3
    R=margin_universe(W,C);assert R==[(0,1,False),(1,0,True)]
    U,no=repair_impossible(W,C,{r:F(1)for r in R});assert U==0 and no
    assert relative_likelihood_bound(W,C,(F(1,2),F(1,2)))==1
    for a in range(8):
        for b in range(8):
            for c in range(8):
                if a+b+c:
                    M=evaluate_mixture(W,C,(a,b,c));assert not all(y==w.target for (y,p),w in zip(M,W))
    # Stronger unavailable role identity: same feature fiber with two unequal semantic values
    U=(Item(2,'same'),Item(3,'same'))
    V=(Item(4,'same'),Item(5,'same'),Item(4,'same'),Item(5,'same'))
    base=lambda y:F(1)if y==0 else F(0)
    W=(World(((U,U),),0,base,5),World(((V,V),),0,base,9))
    op=(lambda x,y:x+y,);labels,C=compile_group(W,op)
    assert len(C)==2 and pointwise_upper(W,C)==(F(1,2),F(1,2))
    assert relative_likelihood_bound(W,C,(F(3,4),F(3,4)))==F(4,9)
    # Need actual normalized same signature, not just same available labels.
    Z=(Item(2,'same'),Item(3,'other'))
    try:compile_group((W[0],World(((Z,Z),),0,base,5)),op)
    except AssertionError:pass
    else:raise AssertionError('mismatched signature admitted')
    # Every actual weighted role draw belongs to shared convex fiber mixture.
    import random
    rng=random.Random(527);checks=0
    for trial in range(80):
        A=tuple(Item(rng.randrange(6),rng.randrange(3))for _ in range(6))
        a=tuple(Item(rng.randrange(6),z.key)for z in A)
        # Proportionate copy count preserves shared normalized distribution.
        a=a+a
        W=(World(((A,A),),0,base,rng.randrange(10)),World(((a,a),),0,base,rng.randrange(10)))
        labels,C=compile_group(W,op);theta=[F(2)**rng.randrange(-3,4)for _ in range(3)]
        n=Counter(z.key for z in A);raw=[F(1)]
        for j,(k,l)in labels[1:]:raw.append(n[k]*theta[k]*n[l]*theta[l])
        # Arbitrary base ticket raw[0], then direct weighted operand replay.
        D=sum(raw)
        P=target_vectors(W,C)
        for i,(w,O)in enumerate(zip(W,(A,a))):
            p=sum((r*x[i]for r,x in zip(raw,P)),F(0))/D
            s=sum(theta[z.key]for z in A)
            # Conditional native branch weight sum(raw[1:]); direct role normalization per world.
            S=sum(theta[z.key]for z in O)
            q=sum((theta[x.key]*theta[y.key]for x in O for y in O if x.value+y.value==w.target),F(0))/(S*S)
            assert p==(w.base_prob(w.target)+(D-1)*q)/D;checks+=1
    return {'shared_projection_checks':checks,'robust_tickets':511,'strict_tie_certificate':True,
            'feature_density_upper':'1/2','no_global_optimizer_claim':True}
if __name__=='__main__':print(selftest())
