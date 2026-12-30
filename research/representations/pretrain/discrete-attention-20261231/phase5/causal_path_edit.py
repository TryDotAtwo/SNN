"""Independent rational block-elimination checks for finite transient stochastic paths."""
from fractions import Fraction as F
from random import Random
def solve(A,B):
    n=len(A)
    if not n:return []
    w=len(B[0]);M=[list(map(F,a))+list(map(F,b)) for a,b in zip(A,B)]
    for j in range(n):
        k=next(i for i in range(j,n) if M[i][j]); M[j],M[k]=M[k],M[j]
        z=M[j][j];M[j]=[x/z for x in M[j]]
        for i in range(n):
            if i==j:continue
            z=M[i][j]
            if z:M[i]=[x-z*y for x,y in zip(M[i],M[j])]
    return [r[n:n+w] for r in M]
def sub(A,ids,js):return [[A[i][j] for j in js] for i in ids]
def eye_minus(A):return [[F(i==j)-x for j,x in enumerate(row)] for i,row in enumerate(A)]
def prepare(Q,R,B):
    U=[i for i in range(len(Q)) if i not in B];t=len(R[0]);W=solve(eye_minus(sub(Q,U,U)),[R[i]+[Q[i][j] for j in B] for i in U])
    return U,[w[:t] for w in W],[w[t:] for w in W]
def edit(Q,R,B,prep):
    U,A,H=prep;n=len(Q);t=len(R[0]);b=len(B)
    if not B:return A
    L=[[F(i==j)-Q[x][y]-sum(Q[x][u]*H[k][j] for k,u in enumerate(U)) for j,y in enumerate(B)] for i,x in enumerate(B)]
    G=[[R[x][z]+sum(Q[x][u]*A[k][z] for k,u in enumerate(U)) for z in range(t)] for x in B]
    V=solve(L,G);res=[None]*n
    for i,x in enumerate(B):res[x]=V[i]
    for k,u in enumerate(U):res[u]=[A[k][z]+sum(H[k][j]*V[j][z] for j in range(b)) for z in range(t)]
    return res
def row(rng,n,t):
    q=[rng.randrange(4) for _ in range(n)];r=[rng.randrange(4) for _ in range(t)];r[0]+=1
    s=sum(q+r);return [F(x,s) for x in q],[F(x,s) for x in r]
def test():
    rng=Random(92013);checks=0
    for n in range(1,8):
        for t in range(1,4):
            for _ in range(24):
                x=[row(rng,n,t) for _ in range(n)];Q,R=map(list,zip(*x));B=[j for j in range(n) if rng.randrange(2)]
                P=prepare(Q,R,B)
                for __ in range(5):
                    Q2=Q.copy();R2=R.copy()
                    for j in B:Q2[j],R2[j]=row(rng,n,t)
                    y=edit(Q2,R2,B,P);z=solve(eye_minus(Q2),R2)
                    assert y==z and all(sum(k)==1 and all(p>=0 for p in k) for k in y)
                    checks+=1
    print({"exact_candidate_checks":checks})
if __name__=="__main__":test()
