"""All-symbol observable reset existence reduction from integer mortality.
One positive initial context, strictly positive raw joint kernels.
No corpus. Five states and 20 symbols for six 3x3 integer generators.
"""
from fractions import Fraction as F
from itertools import product
from random import Random
import json,time

def eye(n):return tuple(tuple(F(i==j)for j in range(n))for i in range(n))
def mul(A,B):
    return tuple(tuple(sum(a*b for a,b in zip(r,c))for c in zip(*B))for r in A)
def scale(A,c):return tuple(tuple(c*v for v in r)for r in A)
def add(A,B):return tuple(tuple(x+y for x,y in zip(a,b))for a,b in zip(A,B))
def rank(A):
    R=[list(map(F,a))for a in A]
    if not R:return 0
    k=0
    for j in range(len(R[0])):
        i=next((i for i in range(k,len(R))if R[i][j]),None)
        if i is None:continue
        R[k],R[i]=R[i],R[k];v=R[k][j];R[k]=[x/v for x in R[k]]
        for i in range(k+1,len(R)):
            if R[i][j]:
                v=R[i][j];R[i]=[x-v*y for x,y in zip(R[i],R[k])]
        k+=1
        if k==len(R):break
    return k
def product_mats(M,w,n):
    A=eye(n)
    for i in w:A=mul(A,M[i])
    return A

def construct(D):
    D=tuple(tuple(tuple(F(x)for x in a)for a in M)for M in D)
    n=len(D[0]);m=n+2;k=len(D);assert k and n and all(len(M)==n and all(len(a)==n for a in M)for M in D)
    # Columns B: constant ones, n signed, 1 seed (zero-sum).
    B=tuple((F(1),)+tuple(F(int(i==j)-int(i==m-1)) for j in range(m-1))for i in range(m))
    # Dual rows C: uniform, e_j - uniform for each signed/seed.
    C=( (F(1,m),)*m, )+tuple(tuple(F(int(i==j))-F(1,m)for j in range(m)) for i in range(m-1))
    assert mul(B,C)==mul(C,B)==eye(m)
    P=[]
    for d in D:
        A=[[F(0)]*m for i in range(m)]
        for i in range(n):
            for j in range(n):A[i+1][j+1]=d[i][j]
        P.append(tuple(map(tuple,A)))
    obs=[];reach=[]
    def probe(i,j,sign):
        A=[[F(0)]*m for z in range(m)]
        for z in range(1,m):A[z][z]=1
        A[i][j]+=sign
        return tuple(map(tuple,A))
    for i in range(1,m):
        j=len(P);P.extend((probe(i,0,1),probe(i,0,-1)));obs.append((j,j+1))
    for j in range(1,n+1):
        i=len(P);P.extend((probe(m-1,j,1),probe(m-1,j,-1)));reach.append((i,i+1))
    a=F(1,len(P));J=tuple((a/F(m),)*m for i in range(m))
    E=[mul(mul(B,p),C)for p in P]
    H=max(abs(x)for t in E for r in t for x in r)
    eps=a/(m*(1+H))
    M=tuple(add(J,scale(e,eps))for e in E)
    A0=tuple(tuple((a if i==j==0 else F(0))for j in range(m))for i in range(m))
    T=tuple(add(A0,scale(p,eps))for p in P)
    for z,t in zip(M,T):assert mul(mul(C,z),B)==t and all(x>0 for r in z for x in r)
    assert all(sum(sum(M0[i])for M0 in M)==1 for i in range(m))
    eta=F(1,2*m);r=(F(1),)+(F(0),)*n+(eta,);alpha=mul((r,),C)[0]
    assert sum(alpha)==1 and min(alpha)>0
    # Full reach/observation from actual positive one-step witnesses.
    R=(alpha,)+tuple(mul((alpha,),z)[0]for z in M)
    one=( (F(1),), )*m
    O=((F(1),)*m,)+tuple(tuple(x[0]for x in mul(z,one))for z in M)
    assert rank(R)==rank(O)==m
    return dict(M=M,T=T,alpha=alpha,D=D,m=m,k=k,eps=eps,obs=obs,reach=reach)

def verify_word(X,w):
    M,T,D,m,k=(X[z]for z in ("M","T","D","m","k"))
    A=product_mats(M,w,m);B=product_mats(T,w,m)
    n=m-2;u=tuple(i for i in w if i<k);C=product_mats(D,u,n)
    r=rank(C);s=rank(A)
    assert s==rank(B)
    # Strip probes from signed product up to nonzero common scalar.
    mid=tuple(tuple(B[i+1][j+1]for j in range(n))for i in range(n))
    assert mid==scale(C,X['eps']**len(w))
    assert s>=1+r
    if s==1:assert u and r==0
    if len(u)==len(w):assert s==1+r
    return s,r

def control():
    t=time.perf_counter();n=3;I=eye(n)
    # Constructed mortality pair plus four invertible generators.
    D0=((1,0,0),(0,0,0),(0,0,0))
    D1=((0,0,0),(0,1,0),(0,0,0))
    S=((1,1,0),(0,1,0),(0,0,1))
    T=((1,0,0),(0,1,1),(0,0,1))
    V=((0,1,0),(0,0,1),(1,0,0))
    cases=( (D0,D1,I,S,T,V), (I,S,T,V,scale(I,2),scale(I,-1)) )
    rng=Random(0);tests=0;rec=[]
    for j,D in enumerate(cases):
        x=construct(D);m=x['m'];k=x['k'];a=len(x['M'])
        assert (m,a)==(5,20)
        reset=0
        for d in range(1,4):
            for w in product(range(k),repeat=d):
                r,s=verify_word(x,w);tests+=1;reset+=r==1
        mixed=0
        for _ in range(200):
            w=tuple(rng.randrange(a)for _ in range(rng.randrange(1,8)))
            r,s=verify_word(x,w);tests+=1;mixed+=r==1
        if j==0:assert verify_word(x,(0,1))==(1,0)
        else:assert not reset and not mixed
        rec.append(dict(states=m,symbols=a,epsilon=str(x['eps']),action_resets=reset,mixed_resets=mixed))
    return dict(cases=rec,exact_product_checks=tests,source_contexts=1,
        seconds=time.perf_counter()-t,scope="constructed exact finite controls, undecidability via reduction")
if __name__=="__main__":print(json.dumps(control()))
