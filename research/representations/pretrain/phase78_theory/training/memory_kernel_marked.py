"""Exact neutral launch-order credit for unknown reusable memory kernels.

All-native gate direction g, fixed causal whole word/next-memory law.
Truncated signed power coefficients computed by shared positive-graph
recurrence without latent labels. First order cannot see memory update
if old branch preserves/ignores it; higher order can. Bernstein envelope
uses genuine per-byte unused coin augmentation, so b_k is nonnegative
absolute raw cylinder probability <=1, not a formal guessed coefficient.
"""
from reusable_memory_kernel import *
from math import comb

def signatures(A,M):
    V=[]
    for I in M.instructions:V.append(A.evaluate(I,tuple(V)))
    return tuple(V[i]for i in M.roots)

def coefficients(A,R,degree):
    """Return relative raw prefix polynomial coefficients up to degree
    min(n,degree), each raw decision emits>=1 bit. O(degree*n*2^s)
    exact named recurrence evaluations, O(n*2^s) retained arrays.
    """
    if type(degree)is not int or degree<0:raise ValueError('nonnegative launch order')
    V=R[0][1];U=tuple(x[1]for x in R[1:]);out=[];work=0
    for w,n,P in A.prep:
        N=len(w);previous=[[F(1)]*A.M for _ in range(N+1)];q=[F(1)]
        for l in range(1,min(N,degree)+1):
            C=[[F(0)]*A.M for _ in range(N+1)]
            for i in range(N-1,-1,-1):
                for m in range(A.M):
                    e=A.index[w[:i],m];word=V[e];z=C[i+1][m];work+=1
                    if word is not None:
                        k=min(len(word),N-i);native=F(0)
                        if w[i:i+k]==word[:k]:
                            nxt=sum(x[e]<<j for j,x in enumerate(U));native=P[i]/P[i+k]*previous[i+k][nxt]
                        z+=native-previous[i+1][m]
                    C[i][m]=z
            q.append(C[0][0]);previous=C
        out.append((tuple(q),N,P[-1],n))
    return tuple(out),dict(named_state_updates=work)

def log_credit(C):
    """Natural log corpus Taylor coefficients. Multiply by log2(e)
    if display in bits. Neither coefficient alone is a raw paid proof.
    """
    a=F(0);b=F(0)
    for q,N,p,n in C:
        if min(N,2)>len(q)-1:raise ValueError('insufficient coefficient order')
        x=q[1]if len(q)>1 else F(0);y=q[2]if len(q)>2 else F(0)
        a+=n*x;b+=n*(y-x*x/2)
    return a,b

def bernstein(q,N):
    """Relative cylinder Bernstein coefficients through known order."""
    return tuple(sum((F(comb(k,j),comb(N,j))*q[j]for j in range(k+1)),F(0))for k in range(len(q)))

def envelope(C,g,bit_cap=None):
    g=F(g)
    if not 0<=g<=1:raise ValueError('gate')
    L=[];H=[]
    for q,N,p,n in C:
        B=bernstein(q,N)
        if any(not 0<=p*x<=1 for x in B):raise AssertionError('genuine coherent coin law')
        weights=tuple(comb(N,k)*g**k*(1-g)**(N-k)for k in range(len(B)));z=sum((x*y for x,y in zip(B,weights)),F(0));tail=1-sum(weights)
        L.append((z,n));H.append((z+tail/p,n))
    return checked_product(L,bit_cap),checked_product(H,bit_cap)
