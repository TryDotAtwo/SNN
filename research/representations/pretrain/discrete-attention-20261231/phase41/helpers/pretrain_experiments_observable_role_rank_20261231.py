"""Observable-intervention transfer of product-role lower bounds.
No corpus. Marginally observed maps need linear identifiability, not merely joint-label injectivity.
"""
from fractions import Fraction as F
from itertools import product
from bound_role import norm_upper,sqrt_upper

def observation(maps,weights):
    """maps[j][i] is deterministic output class for latent label i, world weight w_j.
    The observed joint (world ID, output class) has linear probability map T_w."""
    maps=tuple(tuple(z)for z in maps);w=tuple(map(F,weights))
    assert maps and len(w)==len(maps)and sum(w)==1 and min(w)>0
    n=len(maps[0]);assert n and all(len(m)==n for m in maps)
    tags=[];T=[]
    for j,(m,a)in enumerate(zip(maps,w)):
        for y in sorted(set(m)):
            tags.append((j,y));T.append(tuple(a if z==y else F(0) for z in m))
    return tags,T

def inverse(A):
    n=len(A);assert n and all(len(r)==n for r in A)
    B=[list(map(F,r))+[F(i==j)for j in range(n)]for i,r in enumerate(A)]
    for i in range(n):
        k=next((j for j in range(i,n)if B[j][i]),None)
        if k is None:return None
        B[i],B[k]=B[k],B[i];a=B[i][i];B[i]=[x/a for x in B[i]]
        for j in range(n):
            if j!=i and B[j][i]:
                a=B[j][i];B[j]=[x-a*y for x,y in zip(B[j],B[i])]
    return tuple(tuple(r[n:])for r in B)
def left_inverse(T):
    """Exact row-minor certificate, no claim optimal inverse conditioning."""
    m=len(T);n=len(T[0]);basis={};piv=[]
    for i,row in enumerate(T):
        a=list(map(F,row))
        for j,r in sorted(basis.items()):
            z=a[j]
            if z:a=[x-z*y for x,y in zip(a,r)]
        p=next((j for j,x in enumerate(a)if x),None)
        if p is not None:
            z=a[p];basis[p]=[x/z for x in a];piv.append(i)
            if len(piv)==n:break
    if len(piv)<n:return None,dict(rank=len(piv),cols=n)
    A=inverse([T[i]for i in piv]);assert A
    R=[[F(0)]*m for i in range(n)]
    for j,i in enumerate(piv):
        for k in range(n):R[k][i]=A[k][j]
    assert all(sum(R[i][k]*T[k][j]for k in range(m))==F(i==j)for i,j in product(range(n),repeat=2))
    # ||R||_{1->1}=max column absolute sum.
    cap=max(sum(abs(R[i][j])for i in range(n))for j in range(m))
    return R,dict(rank=n,cols=n,l1_inverse_upper=cap,pivot_rows=piv)
def push(T,p):return tuple(sum(x*y for x,y in zip(r,p))for r in T)
def tv(p,q):return sum(abs(x-y)for x,y in zip(p,q))/2
def transfer(P,K,T,bits=24,iters=4):
    """Certified observed weighted KL lower using full observation injectivity.
    Return exact rational lower bound or explicit rank deficiency.
    Same latent product law across worlds is an external premise.
    """
    P=[tuple(map(F,r))for r in P];assert len(T[0])==sum(map(len,P))
    R,info=left_inverse(T)
    if R is None:return None,info
    c=norm_upper(P,bits,iters);s=min(F(1),sqrt_upper(K*c,bits));eta=max(F(0),1-s)
    # Weighted observed KL joint world_id×class ≥2 TV², and TV(TP,TQ)≥TV(P,Q)/cap.
    l=2*(eta/info['l1_inverse_upper'])**2
    info.update(spectral_cap=c,affinity_upper=s,latent_tv_lower=eta)
    return l,info

def selftest():
    P=(F(1,2),F(0),F(0),F(1,2));Q=(F(1,4),)*4
    # Joint map of latent label to (row,col) injective, yet separate row and column marginals lose correlation.
    M=[(0,0,1,1),(0,1,0,1)];tags,T=observation(M,[F(1,2)]*2)
    R,I=left_inverse(T);assert R is None and I['rank']==3 and push(T,P)==push(T,Q)
    # Three binary tests plus normalization span the four label law.
    M.append((0,1,1,0));tags,T=observation(M,[F(1,3)]*3)
    R,I=left_inverse(T);assert R and I['rank']==4
    l,info=transfer((P[:2],P[2:]),1,T);assert l>0
    import random
    r=random.Random(744);n=0
    for _ in range(100):
        a=[r.randrange(1,15)for i in range(4)];b=[r.randrange(1,15)for i in range(4)]
        a=[F(x,sum(a))for x in a];b=[F(x,sum(b))for x in b]
        u=push(T,a);v=push(T,b);assert tv(a,b)<=I['l1_inverse_upper']*tv(u,v);n+=1
    return {'checks':n,'marginal_rank':3,'identifying_rank':4,'inverse_bound':str(I['l1_inverse_upper']),'observed_KL_lower':str(l)}
if __name__=='__main__':print(selftest())
