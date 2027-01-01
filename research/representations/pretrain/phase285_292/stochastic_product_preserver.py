"""Exact independence and observable split certificates for finite
positive instruments. Universal product-preserver test is optional
finite fallback; structural scope proof cheaper when available.
No raw IO. Full posterior independence != future-law equivalence.
"""
from itertools import product,combinations
from fractions import Fraction as F
from bayesian_marked_forest import Refused,guard,pbytes
from typed_stochastic_blocks import _size,_strides,_product,_sum,_f

def _grid(n):
    """Positive homogeneous degree-two interpolation grid."""
    for j in range(n):yield ((j,F(1)),)
    for i,j in combinations(range(n),2):yield ((i,F(1,2)),(j,F(1,2)))

def _rank_one(T,shape,L):
    d=_size(shape,L)
    if len(T)!=d or any(v<0 for v in T):raise ValueError("actual nonnegative output tensor")
    a=next((i for i,v in enumerate(T)if v),None)
    if a is None:return True,None
    S=_strides(shape,L);p=T[a]
    # One fixed nonzero pivot for every one-block flattening. Check
    # all entries against pivot row/column; rank1 all flattenings.
    for i,n in enumerate(shape):
        if n==1:continue
        k=(a//S[i+1])%n
        for j,v in enumerate(T):
            l=(j//S[i+1])%n
            x=a+(l-k)*S[i+1];y=j+(k-l)*S[i+1]
            L.charge();q=v*p;r=T[x]*T[y];guard(L,q,r)
            if q!=r:return False,(i,a,j,x,y,q,r)
    return True,None

def universal(op,input_shape,output_shape,L,*,owner_certified=False):
    """Actual complete instrument table with a certified Cartesian
    identification of output state IDs into independent blocks.
    For each y every rank-one minor is homogeneous degree<=2 in each
    input vector; singleton/pair-average grid unisolvent by polarization.
    Any failing grid point is an actual product-belief witness.
    Capped check UNRESOLVED, never product-preserving. Initial
    actual domain-size validation may explicitly raise Refused.
    """
    input_shape=tuple(input_shape);output_shape=tuple(output_shape)
    if not owner_certified or len(input_shape)!=len(op.inputs)or any(type(n)is not int or n<1 for n in input_shape+output_shape)or not output_shape or _size(input_shape,L)!=len(op.rows):
        raise ValueError("actual exhaustive Cartesian type identification")
    n=_size(output_shape,L)
    if any(j>=n for R in op.rows for y,j,p in R):raise ValueError("actual complete output coordinates")
    G=[];held=0;done=0
    try:
        for d in input_shape:
            m=d*(d+1)//2;a=3+6*m;L.take(a);held+=a;G.append(tuple(_grid(d)))
        S=_strides(input_shape,L)
        for A in product(*G):
            for y in op.symbols:
                h=n*(2+pbytes((F(0),F(0))));L.take(h)
                try:
                    T=[F(0)]*n
                    for X in product(*A):
                        i=sum(j*S[k+1]for k,(j,p)in enumerate(X));w=_product((p for j,p in X),L)
                        for a,z,p in op.rows[i]:
                            if a==y:
                                v=T[z]+w*p;guard(L,v)
                                d0=pbytes((v,v))-pbytes((T[z],T[z]))
                                if d0>0:L.take(d0);h+=d0
                                elif d0<0:L.release(-d0);h+=d0
                                T[z]=v
                    ok,witness=_rank_one(T,output_shape,L);done+=1
                    if not ok:return dict(status="violates",checked=done,symbol=y,prior=A,minor=witness)
                finally:L.release(h)
        return dict(status="certified",checked=done)
    except (Refused,MemoryError)as e:return dict(status="unresolved",checked=done,reason=str(e))
    finally:L.release(held)

def observable_split(plan,block,parts,lift,*,owner_certified=False):
    """Check actual positive product replacement for a joint block
    using exactly old future-law feature means.
    lift maps complete substate IDs to actual old joint type state.
    Owner certifies newly split provider/aliases/operations implement
    SAME complete declared future interface. Representative posterior
    need not equal true hidden law. Failure only candidate failure.
    """
    parts=tuple(parts)
    if not owner_certified or not callable(lift)or any(p.rep is None for p in parts):raise ValueError("actual same-future product lift and positive reps")
    m=plan.means(block);B=plan.B[block.type].B;L=plan.L
    z=[F(0)]*len(B);L.take(len(z))
    try:
        for A in product(*(p.rep for p in parts)):
            i=lift(tuple(k for k,p in A))
            if type(i)is not int or not 0<=i<len(B[0]):raise ValueError("actual joint state lift")
            w=_product((p for k,p in A),L)
            for j,f in enumerate(B):
                z[j]+=w*f[i];guard(L,z[j]);L.charge()
        z=tuple(z);d=tuple(a-b for a,b in zip(z,m));guard(L,*d)
        return dict(equivalent=not any(d),delta=d,new_mean=z)
    finally:L.release(len(z))

def update_rank_bound(priors,conditional,weights,L,*,owner_certified=False):
    """Actual retained same-block product prior AND conditional product
    law for every positive observed symbol certified by owner.
    Compute exact orthogonality rank budget (source geometry only).
    conditional[j][y][state] is actual conditional marginal.
    """
    from typed_stochastic_blocks import Space
    if not owner_certified:raise ValueError("actual joint conditional and marginal product law certificate")
    priors=tuple(priors);conditional=tuple(conditional);w=tuple(_f(x)for x in weights)
    if not w or min(w)<=0 or sum(w)!=1 or len(priors)!=len(conditional):raise ValueError("actual positive emitted support")
    B=[];rank=[]
    try:
        for p,Q in zip(priors,conditional):
            p=tuple(_f(x)for x in p);Q=tuple(tuple(_f(x)for x in r)for r in Q)
            if not p or min(p)<0 or sum(p)!=1 or len(Q)!=len(w)or any(len(r)!=len(p)or min(r)<0 or sum(r)!=1 for r in Q):raise ValueError("actual prior/posterior row")
            S=Space(len(w),L);B.append(S)
            for j,a in enumerate(p):
                z=tuple(r[j] for r in Q)
                if _sum((u*v for u,v in zip(w,z)),L)!=a:raise ValueError("actual prior marginal parity")
                if not a:continue
                v=tuple(x/a-1 for x in z);S.add(v)
            rank.append(len(S.B))
        # Necessary exact orthogonality, NOT sufficient certificate of
        # full conditional independence on higher-order blocks.
        for i,S in enumerate(B):
            for Q in B[:i]:
                for f in S.B:
                    for g in Q.B:
                        if _sum((a*b*c for a,b,c in zip(w,f,g)),L):raise ArithmeticError("actual product prior/posterior certificate contradicted")
        if sum(rank)>len(w)-1:raise ArithmeticError("actual orthogonal posterior update rank budget")
        return tuple(rank),len(w)-1
    finally:
        for S in B:S.close()
