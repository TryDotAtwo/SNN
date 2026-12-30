"""Exact finite-field rank-k recurrence edit vs literal modified transition replay."""
from random import Random
p=1009
def zeros(a,b):return [[0]*b for _ in range(a)]
def mat(A,B):
    return [[sum(x*y for x,y in zip(a,b))%p for b in zip(*B)] for a in A]
def add(A,B):return [[(x+y)%p for x,y in zip(a,b)] for a,b in zip(A,B)]
def sub(A,B):return [[(x-y)%p for x,y in zip(a,b)] for a,b in zip(A,B)]
def eye(n):return [[int(i==j) for j in range(n)] for i in range(n)]
def poly(A,B,T):
    z=[zeros(len(A[0]),len(B[0][0])) for _ in range(min(T,len(A)+len(B)-1))]
    for i,x in enumerate(A):
      for j,y in enumerate(B):
        if i+j>=T:break
        z[i+j]=add(z[i+j],mat(x,y))
    return z
def inverse(F,T):
    n=len(F[0]);G=[eye(n)];k=1
    while k<T:
        m=min(T,2*k);FG=poly(F[:m],G,m);W=[zeros(n,n) for _ in range(m)]
        W[0]=add(eye(n),eye(n))
        for i,x in enumerate(FG):W[i]=sub(W[i],x)
        G=poly(G,W,m);k=m
    return G[:T]
def run(M,X,s):
    out=[]
    for x in X:
        out.append(s);s=add(mat(M,s),x)
    return out
def test():
    rng=Random(7231);checks=0
    for r in range(1,7):
      for k in range(1,r+1):
       for T in range(1,18):
        for _ in range(2):
         rand=lambda a,b:[[rng.randrange(-3,4)%p for _ in range(b)] for _ in range(a)]
         M=rand(r,r);U=rand(r,k);V=rand(k,r);C=rand(3,r);X=[rand(r,1) for _ in range(T)];s=rand(r,1)
         old=run(M,X,s);new=run(add(M,mat(U,V)),X,s)
         B=[mat(V,z) for z in old];F=[eye(k)];G=[];P=U
         for t in range(T):
            F.append(sub(zeros(k,k),mat(V,P)));G.append(mat(C,P));P=mat(M,P)
         A=poly(inverse(F,T),B,T);out=[zeros(3,1)]+poly(G,A,max(T-1,1))[:T-1]
         assert A==[mat(V,z) for z in new]
         assert out==[mat(C,sub(a,b)) for a,b in zip(new,old)]
         checks+=T
    print({"state_time_exact_checks":checks})
if __name__=="__main__":test()
