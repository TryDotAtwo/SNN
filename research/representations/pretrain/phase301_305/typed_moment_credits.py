"""Exact minimal moment-degree credits for a declared typed polynomial
instrument bank. This is a sufficient degree method only, not an
impossibility result for sparse algebraic quotient/conjugacy.
"""
from dataclasses import dataclass
from collections import deque,defaultdict
from bayesian_marked_forest import Refused

@dataclass(frozen=True)
class Edge:
    source:int # successor type demand
    target:int # actual distinct consumed input type requirement
    d:int      # degree of successor feature in this input
    e:int      # degree of proper observed joint branch weight
    def __post_init__(self):
        if any(type(x)is not int or x<0 for x in (self.source,self.target,self.d,self.e)):raise ValueError("actual max-affine credit edge")
@dataclass(frozen=True)
class Receipt:
    ranks:tuple # None = no finite rank under this degree method
    bad_components:tuple
    positive:tuple
    components:tuple
    scope:str="least sufficient max-affine degree credits; no sparse quotient impossibility claim"

def solve(seeds,edges,L):
    A=tuple(seeds);E=tuple(edges);n=len(A)
    if not n or any(type(a)is not int or a<0 for a in A)or any(not isinstance(e,Edge)or e.source>=n or e.target>=n for e in E):raise ValueError("actual finite type constraint graph")
    h=8*n+6*len(E);L.take(h)
    try:
        v=list(A);G=[[]for _ in A];R=[[]for _ in A]
        for e in E:
            L.charge();v[e.target]=max(v[e.target],e.e)
            if e.d:G[e.source].append(e);R[e.target].append(e.source)
        # Iterative Kosaraju; no recursion cap dependence.
        seen=set();order=[]
        for s in range(n):
            if s in seen:continue
            seen.add(s);stack=[(s,0)]
            while stack:
                i,j=stack[-1];L.charge()
                if j<len(G[i]):
                    stack[-1]=(i,j+1);u=G[i][j].target
                    if u not in seen:seen.add(u);stack.append((u,0))
                else:order.append(i);stack.pop()
        which=[-1]*n;C=[]
        for s in reversed(order):
            if which[s]>=0:continue
            j=len(C);Q=[s];which[s]=j;A0=[]
            for i in Q:
                L.charge();A0.append(i)
                for u in R[i]:
                    if which[u]<0:which[u]=j;Q.append(u)
            C.append(tuple(sorted(A0)))
        # Positive-demand reachability through d>=1 dependencies.
        pos={i for i,a in enumerate(v)if a};Q=deque(pos)
        while Q:
            i=Q.popleft()
            for e in G[i]:
                L.charge()
                if e.target not in pos:pos.add(e.target);Q.append(e.target)
        bad=set();why=[];H=[[]for _ in C];ind=[0]*len(C);val=[max(v[i]for i in q)for q in C]
        for i in range(n):
            for e in G[i]:
                a,b=which[i],which[e.target]
                if a==b:
                    if e.e or e.d>1 and i in pos:
                        if a not in bad:why.append((a,e));bad.add(a)
                else:H[a].append((b,e));ind[b]+=1
        # Infinite obligations propagate along genuine dependency edges.
        inf=set(bad);Q=deque(bad)
        while Q:
            i=Q.popleft()
            for j,e in H[i]:
                L.charge()
                if j not in inf:inf.add(j);Q.append(j)
        Q=deque(i for i,d in enumerate(ind)if not d);done=0
        while Q:
            i=Q.popleft();done+=1
            for j,e in H[i]:
                L.charge()
                if i not in inf and j not in inf:
                    x=e.d*val[i]+e.e
                    if L.bits is not None and x.bit_length()>L.bits:raise Refused("actual moment-credit integer width")
                    val[j]=max(val[j],x)
                ind[j]-=1
                if not ind[j]:Q.append(j)
        if done!=len(C):raise ArithmeticError("actual SCC condensation")
        return Receipt(tuple(None if which[i]in inf else val[which[i]]for i in range(n)),tuple(why),tuple(sorted(pos)),tuple(C))
    finally:L.release(h)

def dense_cells(d,r,cap,L):
    """Saturated count of all monomials in d coordinates, degree<=r.
    Upper of demanded sparse basis size, not general memory lower."""
    if type(d)is not int or d<0 or type(r)is not int or r<0 or type(cap)is not int or cap<1:raise ValueError("actual dense degree/cap")
    n=d+r;k=min(d,r);x=1
    for i in range(1,k+1):
        L.charge();x=x*(n-k+i)//i
        if x>cap:return cap+1
    return x
