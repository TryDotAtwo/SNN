"""Sparse prefix count hulls for exact per-event far-window extrema."""
from fractions import Fraction as F
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
from temporal_positions import Trace

def cross(a,b,c):return (b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0])
def hull(P,lower,L):
    H=[]
    for p in P:
        while len(H)>=2:
            z=cross(H[-2],H[-1],p);L['hull_cross_tests']+=1
            if (z<=0 if lower else z>=0):H.pop()
            else:break
        H.append(p)
    L['hull_vertices_built']+=len(H)
    return tuple(H)
def slope(p,X,Y):
    assert X>p[0]
    return (Y-p[1])/(X-p[0])
def tangent(H,X,Y,maximum,L):
    """Lower hull -> unimodal max slope; upper -> unimodal min."""
    lo,hi=0,len(H)-1;assert hi>=0
    while lo<hi:
        m=(lo+hi)//2;a=slope(H[m],X,Y);b=slope(H[m+1],X,Y);L['tangent_comparisons']+=1
        if (a<b if maximum else a>b):lo=m+1
        else:hi=m
    return slope(H[lo],X,Y)

class HullTree:
    def __init__(self,P,lower,L):
        self.P=tuple(P);self.x=tuple(p[0]for p in P);self.lower=lower;self.n=len(P)
        assert all(a<b for a,b in zip(self.x,self.x[1:]))
        K=1<<(max(0,self.n-1).bit_length());self.K=K
        self.H=[()]*(2*K)
        for i,p in enumerate(P):self.H[K+i]=(p,)
        for i in range(K-1,0,-1):self.H[i]=hull(self.H[2*i]+self.H[2*i+1],lower,L)
        L['hull_leaf_points']+=self.n
        L['retained_hull_vertices']+=sum(map(len,self.H))
    def query(self,a,b,X,Y,L):
        i=bisect_left(self.x,a)+self.K;j=bisect_right(self.x,b)+self.K;V=[]
        while i<j:
            if i&1:V.append(tangent(self.H[i],X,Y,self.lower,L));i+=1;L['hull_nodes_queried']+=1
            if j&1:j-=1;V.append(tangent(self.H[j],X,Y,self.lower,L));L['hull_nodes_queried']+=1
            i//=2;j//=2
        return (max(V)if self.lower else min(V))if V else None

class Prefix:
    """One q,y staircase, O(#y occurrences+1) sparse endpoint points."""
    def __init__(self,n,K,L):
        self.n=n;self.K=tuple(K);m=len(K)
        self.R=HullTree([(k,i)for i,k in enumerate(K)]+[(n,m)],True,L)
        self.L=HullTree([(0,0)]+[(k+1,i+1)for i,k in enumerate(K)],False,L)
    def S(self,j):return bisect_left(self.K,j)
    def query(self,a,b,k,A,D,w,L):
        assert 0<=a<=b<=k<=self.n and D>0 and 0<A<=D and w>0
        X=F(k)+D/w;Y=F(self.S(k))+A/w
        hi=slope((b,self.S(b)),X,Y);lo=slope((a,self.S(a)),X,Y)
        z=self.R.query(a,b,X,Y,L);q=self.L.query(a,b,X,Y,L)
        if z is not None:hi=max(hi,z)
        if q is not None:lo=min(lo,q)
        assert 0<lo<=hi<=1
        return lo,hi

class Extrema:
    def __init__(self,tr,vertex_cap=None):
        self.tr=tr;self.cache={};self.log=Counter();self.vertex_cap=vertex_cap
    def scan(self,t,j0,j1,k,A,D,w):
        tr=self.tr;q,y,b=tr.rows[t];P=tr.Q[q];Y=tr.local[q,y]
        n=k-j0;c=bisect_left(Y,k)-bisect_left(Y,j0);lo=hi=None
        for j in range(j0,j1+1):
            z=(A+w*c)/(D+w*n)
            lo=z if lo is None else min(lo,z);hi=z if hi is None else max(hi,z)
            if j<j1:
                n-=1;c-=int(tr.rows[P[j]][1]==y)
            self.log['scan_rank_cells']+=1
        return lo,hi
    def bound(self,t,near,Wlo,Whi,A,D,w=1,force=None):
        """Exact extrema over ALL integer far bridge endpoints in [Wlo,Whi].
        For sparse candidate subsets it is an upper/lower relaxation.
        """
        A,D,w=F(A),F(D),F(w);assert 0<A<=D and w>=0
        if not w:return A/D,A/D
        j0,j1,k=self.tr.starts(t,near,Wlo,Whi)
        return self.batch([(t,j0,j1,k,A,D,w)],force)[0]
    def batch(self,rows,force=None):
        """rows t,j0,j1,k,A,D,w, group actual job by q,y. Select hull
        build+query vs direct optional rank scan from structural work.
        """
        rows=tuple(rows);G=defaultdict(list);out=[None]*len(rows);tr=self.tr
        for i,(t,a,b,k,A,D,w) in enumerate(rows):
            A,D,w=F(A),F(D),F(w);assert 0<A<=D and w>=0
            if not w:out[i]=(A/D,A/D);continue
            q,y,_=tr.rows[t];G[q,y].append((i,t,a,b,k,A,D,w))
        for key,R in G.items():
            direct=sum(b-a+1 for i,t,a,b,k,A,D,w in R)
            q,y=key;m=len(tr.local[key])+1
            # Conservative sparse tree retained vertex bound: two hulls,
            # each point can appear once per tree level.
            vertices=2*m*((m-1).bit_length()+1)
            build=4*vertices
            query=len(R)*(4*((m+1).bit_length())**2+4)
            have=key in self.cache
            fits=have or self.vertex_cap is None or self.log['retained_hull_vertices']+vertices<=self.vertex_cap
            use=force=='hull' or(force is None and fits and (0 if have else build)+query<direct)
            if use:
                if not have:
                    if not fits and force=='hull':raise ValueError("declared structural hull vertex cap")
                    self.cache[key]=Prefix(len(tr.Q[q]),tr.local[key],self.log)
                    self.log['prefix_hulls_built']+=1
                H=self.cache[key]
                for i,t,a,b,k,A,D,w in R:out[i]=H.query(a,b,k,A,D,w,self.log)
                self.log['hull_rows']+=len(R)
            else:
                for i,t,a,b,k,A,D,w in R:out[i]=self.scan(t,a,b,k,A,D,w)
                self.log['scan_rows']+=len(R)
        assert all(x is not None for x in out);return out
