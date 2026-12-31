"""Exact boundary row-resolvent reuse for finite nonnegative substochastic
stopped chains. Robust to singular unreachable/nonproductive union states.
SCC-local exact LU and first-return elimination; no approximation.
"""
from fractions import Fraction as F
from collections import defaultdict,deque
from time import perf_counter
import pretrain_native_fresh_lexical_20261231 as L

class LU:
    def __init__(self,A):
        n=len(A);R=[list(x) for x in A];P=list(range(n));ops=0;tests=0
        if any(len(x)!=n for x in R):raise ValueError('matrix shape')
        for k in range(n):
            pivot=None
            for i in range(k,n):
                tests+=1
                if R[i][k]:pivot=i;break
            if pivot is None:raise ArithmeticError('singular exact LU')
            if pivot!=k:R[k],R[pivot]=R[pivot],R[k];P[k],P[pivot]=P[pivot],P[k]
            z=R[k][k]
            for i in range(k+1,n):
                if not R[i][k]:continue
                a=R[i][k]/z;ops+=1;R[i][k]=a
                for j in range(k+1,n):
                    if R[k][j]:R[i][j]-=a*R[k][j];ops+=2
        self.R=tuple(tuple(x) for x in R);self.P=tuple(P);self.n=n
        self.factor_ops=ops;self.pivot_tests=tests;self.solve_ops=0;self.calls=0
    def solve(self,b,transpose=False):
        n=self.n;R=self.R
        if len(b)!=n:raise ValueError('RHS')
        if not any(b):return (F(0),)*n
        ops=0;self.calls+=1
        if not transpose:
            y=[b[i] for i in self.P]
            for i in range(n):
                for j in range(i):
                    if R[i][j] and y[j]:y[i]-=R[i][j]*y[j];ops+=2
            x=[F(0)]*n
            for i in range(n-1,-1,-1):
                z=y[i]
                for j in range(i+1,n):
                    if R[i][j] and x[j]:z-=R[i][j]*x[j];ops+=2
                x[i]=z/R[i][i];ops+=1
        else:
            # PA=LU => A^T P^T=U^T L^T; x=P^T z.
            y=[F(0)]*n
            for i in range(n):
                z=b[i]
                for j in range(i):
                    if R[j][i] and y[j]:z-=R[j][i]*y[j];ops+=2
                y[i]=z/R[i][i];ops+=1
            z=list(y)
            for i in range(n-1,-1,-1):
                for j in range(i+1,n):
                    if R[j][i] and z[j]:z[i]-=R[j][i]*z[j];ops+=2
            x=[F(0)]*n
            for i,j in enumerate(self.P):x[j]=z[i]
        self.solve_ops+=ops
        return tuple(x)

def factor_bound(n):
    return n*(n-1)//2+2*sum(k*k for k in range(n))
def solve_bound(n):
    return 2*n*(n-1)+n

def inscope(rows,A):
    """Induced subchain; retain global vertex ordering in A."""
    at={v:i for i,v in enumerate(A)}
    return tuple({at[j]:w for j,w in rows[v].items() if j in at and w} for v in A)

def productive(rows,reward):
    n=len(rows);rev=[[] for _ in rows]
    for i,R in enumerate(rows):
        for j,w in R.items():
            if w:rev[j].append(i)
    seen={i for i,x in enumerate(reward) if x};q=list(seen)
    while q:
        i=q.pop()
        for j in rev[i]:
            if j not in seen:seen.add(j);q.append(j)
    return seen
def reachable(rows,initial,allowed=None):
    seen={i for i,x in enumerate(initial) if x and (allowed is None or i in allowed)};q=list(seen)
    while q:
        i=q.pop()
        for j,w in rows[i].items():
            if w and (allowed is None or j in allowed) and j not in seen:seen.add(j);q.append(j)
    return seen

def graph_shape(rows):
    C=L.sccs(rows);where={v:j for j,G in enumerate(C) for v in G}
    cross=sum(where[i]!=where[j] for i,R in enumerate(rows) for j,w in R.items() if w)
    return C,where,cross
def shape_cost(rows):
    C,where,cross=graph_shape(rows);sizes=tuple(map(len,C))
    intra=sum(where[i]==where[j] for i,R in enumerate(rows) for j,w in R.items() if w)
    return dict(factor=sum(factor_bound(n) for n in sizes)+intra,solve=sum(solve_bound(n) for n in sizes)+2*cross,
                records=sum(n*n for n in sizes),max_scc=max(sizes,default=0),states=len(rows),cross=cross)

class Factors:
    """Fixed transient submatrix I-T, factor once per SCC, exact suffix and
    transpose visit RHS. All zero SCC RHS skipped. No arbitrary pivot eps.
    """
    def __init__(self,rows,max_scc=None):
        self.rows=tuple(rows);self.C,self.where,self.cross=graph_shape(self.rows);self.F=[];self.cross_ops=0;self.assembly_ops=0
        for G in self.C:
            n=len(G)
            if max_scc is not None and n>max_scc:raise L.Limit('factor SCC cap')
            idx={v:i for i,v in enumerate(G)}
            A=[[F(int(i==j)) for j in range(n)] for i in range(n)]
            for i,v in enumerate(G):
                for j,w in rows[v].items():
                    if j in idx:A[i][idx[j]]-=w;self.assembly_ops+=1
            self.F.append(LU(A))
    def suffix(self,rhs):
        if len(rhs)!=len(self.rows):raise ValueError('RHS')
        v=[F(0)]*len(rhs)
        for g in range(len(self.C)-1,-1,-1):
            G=self.C[g];b=[]
            for i in G:
                z=rhs[i]
                for j,w in self.rows[i].items():
                    if self.where[j]!=g and v[j]:z+=w*v[j];self.cross_ops+=2
                b.append(z)
            x=self.F[g].solve(b)
            for i,z in zip(G,x):v[i]=z
        return tuple(v)
    def visits(self,init):
        if len(init)!=len(self.rows):raise ValueError('initial')
        v=[F(0)]*len(init);b=list(init)
        for g,G in enumerate(self.C):
            x=self.F[g].solve([b[i] for i in G],True)
            for i,z in zip(G,x):
                v[i]=z
                if z:
                    for j,w in self.rows[i].items():
                        if self.where[j]!=g:b[j]+=z*w;self.cross_ops+=2
        return tuple(v)
    def stats(self):
        return dict(factor_ops=sum(x.factor_ops for x in self.F)+self.assembly_ops,solve_ops=sum(x.solve_ops for x in self.F)+self.cross_ops,
                    pivot_tests=sum(x.pivot_tests for x in self.F),calls=sum(x.calls for x in self.F),
                    factor_records=sum(x.n*x.n for x in self.F),max_scc=max((x.n for x in self.F),default=0))

def color_sum(visits,stop,colors):
    out=defaultdict(F)
    for v,s,c in zip(visits,stop,colors):
        if v and s:out[c]+=v*s
    return dict(out)

def direct_structure(rows,stop,alpha):
    # Minimal event solution: only states that can reach positive stop and
    # actually reachable from alpha need visit occupancy.
    prod=productive(rows,stop);active=tuple(sorted(reachable(rows,alpha,prod)))
    return active,inscope(rows,active)

def direct(rows,stop,alpha,colors,max_scc=None,suffix=False,structure=None):
    if structure is None:active,R=direct_structure(rows,stop,alpha)
    else:active,R=structure
    Q=Factors(R,max_scc);V=Q.visits(tuple(alpha[i] for i in active));O=color_sum(V,tuple(stop[i] for i in active),tuple(colors[i] for i in active))
    result=dict(colors=O,stats=Q.stats(),active=len(active))
    if suffix:
        # Full all-state minimal suffix, including productive but initially
        # unreachable vertices. Additional explicit work.
        A=tuple(sorted(productive(rows,stop)));G=Factors(inscope(rows,A),max_scc);x=G.suffix(tuple(stop[i] for i in A));h=[F(0)]*len(rows)
        for i,z in zip(A,x):h[i]=z
        result.update(suffix=tuple(h),suffix_stats=G.stats())
    return result

class BoundaryStructure:
    """Eliminate unchanged U states once; structural first-hit reach masks
    derive exact nonzero G support and candidate reduced graph before paying
    rational factorization. Udead unable to reach STOP or boundary A zero.
    """
    def __init__(self,rows,stop,affected):
        n=len(rows);self.base_rows=tuple(dict(R) for R in rows);self.base_stop=tuple(stop);self.A=tuple(sorted(set(affected)));self.ai={v:i for i,v in enumerate(self.A)};self.n=n
        if any(not 0<=a<n for a in self.A):raise ValueError('affected')
        U0=tuple(i for i in range(n) if i not in self.ai);loc={v:i for i,v in enumerate(U0)}
        R0=inscope(rows,U0)
        reward=tuple(bool(stop[v] or any(j in self.ai and w for j,w in rows[v].items())) for v in U0)
        alive=productive(R0,reward);self.U=tuple(v for i,v in enumerate(U0) if i in alive);self.ui={v:i for i,v in enumerate(self.U)};self.dead_count=n-len(self.A)-len(self.U)
        self.R=inscope(rows,self.U);self.f=tuple(stop[v] for v in self.U)
        self.B=tuple({self.ai[j]:w for j,w in rows[v].items() if j in self.ai and w} for v in self.U)
        C,where,cross=graph_shape(self.R);mask=[0]*len(self.U);has=[False]*len(self.U)
        for g in range(len(C)-1,-1,-1):
            G=C[g];m=0;z=False
            for i in G:
                z|=bool(self.f[i])
                for j,w in self.B[i].items():
                    if w:m|=1<<j
                for j,w in self.R[i].items():
                    if w and where[j]!=g:m|=mask[j];z|=has[j]
            for i in G:mask[i]=m;has[i]=z
        self.mask=tuple(mask);self.has=tuple(has);self.G_records=sum(m.bit_count() for m in mask)
        # Structural prep arithmetic bound: fixed LU + each reachable
        # boundary/stop RHS local solve and cross contributions.
        factor=shape_cost(self.R)['factor']
        prep=factor
        for G in C:
            i=G[0];prep+=solve_bound(len(G))*(mask[i].bit_count()+int(has[i]))
        for i,R in enumerate(self.R):
            for j,w in R.items():
                if where[i]!=where[j] and w:prep+=2*(mask[j].bit_count()+int(has[j]))
        self.prep_bound=prep;self.Ucost=shape_cost(self.R)
    def reduced_shape(self,rows,stop,alpha):
        """Exact positive supports of first-return R, stop and effective alpha."""
        R=[];f=[];a=[bool(alpha[v]) for v in self.A];assemble=0
        for v in self.A:
            m=0;b=bool(stop[v])
            for j,w in rows[v].items():
                if not w:continue
                if j in self.ai:m|=1<<self.ai[j];assemble+=1
                elif j in self.ui:
                    u=self.ui[j];m|=self.mask[u];b|=self.has[u]
                    assemble+=2*(self.mask[u].bit_count()+int(self.has[u]))
            rr={}
            while m:
                k=m&-m;m-=k;rr[k.bit_length()-1]=1
            R.append(rr);f.append(b)
        for u,v in enumerate(self.U):
            if alpha[v]:
                m=self.mask[u];assemble+=2*m.bit_count()
                while m:
                    k=m&-m;m-=k;a[k.bit_length()-1]=True
        prod=productive(R,f);A=tuple(sorted(reachable(R,a,prod)));C=shape_cost(inscope(R,A))
        # Recover visits in U from actual positive effective A support.
        back=sum(2 for i in A for j,w in rows[self.A[i]].items() if w and j in self.ui)
        # Include fixed-U transpose solve cost and color terminal aggregation.
        upper=assemble+C['factor']+C['solve']+back+self.Ucost['solve']
        return dict(active=A,cost=C,assembly_bound=assemble,back_ops=back,work_upper=upper,positive_stop=tuple(f),rows=tuple(R),initial=tuple(a))

class Boundary:
    """Numeric first-return basis. Exact even if full union T or reduced
    nonproductive SCC singular. Only fixed U with path to STOP/boundary
    factored, candidate productive reduced chain trimmed.
    """
    def __init__(self,structure,max_scc=None,max_basis_records=None):
        S=self.S=structure
        if max_basis_records is not None and S.G_records+S.Ucost['records']>max_basis_records:raise L.Limit('boundary basis records cap')
        self.F=Factors(S.R,max_scc);self.H=self.F.suffix(S.f);G=[{} for _ in S.U]
        targets=set(j for R in S.B for j,w in R.items() if w)
        for j in sorted(targets):
            v=self.F.suffix(tuple(R.get(j,F(0)) for R in S.B))
            for i,x in enumerate(v):
                if x:G[i][j]=x
        self.G=tuple(G);self.prep_stats=self.F.stats()
        if sum(map(len,G))!=S.G_records:raise AssertionError('positive first-return support')
        if any(h<0 or sum(r.values(),F(0))+h>1 for r,h in zip(G,self.H)):raise ArithmeticError('fixed excursion probabilities')
    def evaluate(self,rows,stop,alpha,colors,max_scc=None,suffix=False,structure=None,validated=False):
        S=self.S
        if not validated:
            validate_chain(rows,stop,alpha,colors)
            if any(rows[v]!=S.base_rows[v] or stop[v]!=S.base_stop[v] for v in range(S.n) if v not in S.ai):raise ValueError('edited row outside boundary')
        R=[];f=[];a=[alpha[v] for v in S.A];ops=0
        for v in S.A:
            D=defaultdict(F);b=stop[v]
            for j,w in rows[v].items():
                if not w:continue
                if j in S.ai:D[S.ai[j]]+=w;ops+=1
                elif j in S.ui:
                    u=S.ui[j]
                    for k,x in self.G[u].items():D[k]+=w*x;ops+=2
                    if self.H[u]:b+=w*self.H[u];ops+=2
            if sum(D.values(),F(0))+b>1 or b<0:raise ArithmeticError('first-return chain')
            R.append(dict(D));f.append(b)
        for u,v in enumerate(S.U):
            w=alpha[v]
            if w:
                for j,x in self.G[u].items():a[j]+=w*x;ops+=2
        if structure is None:
            prod=productive(R,f);P=tuple(sorted(reachable(R,a,prod)))
        else:P=tuple(structure['active'])
        F0=Factors(inscope(R,P),max_scc);z=F0.visits(tuple(a[i] for i in P));y=[F(0)]*len(R)
        for i,x in zip(P,z):y[i]=x
        b=[alpha[v] for v in S.U]
        for i,x in zip(P,z):
            if x:
                for j,w in rows[S.A[i]].items():
                    if j in S.ui and w:b[S.ui[j]]+=x*w;ops+=2
        before=self.F.stats();u=self.F.visits(tuple(b));after=self.F.stats()
        O=defaultdict(F)
        for v,s in zip(S.U,u):
            if s and stop[v]:O[colors[v]]+=s*stop[v]
        for v,s in zip(S.A,y):
            if s and stop[v]:O[colors[v]]+=s*stop[v]
        result=dict(colors=dict(O),reduced_states=len(P),candidate_ops=ops,stats=F0.stats(),
                    fixed_transpose_ops=after['solve_ops']-before['solve_ops'])
        if suffix:
            P0=tuple(sorted(productive(R,f)));Q=Factors(inscope(R,P0),max_scc);z=Q.suffix(tuple(f[i] for i in P0));h=[F(0)]*S.n
            for i,x in zip(P0,z):h[S.A[i]]=x
            for u,v in enumerate(S.U):h[v]=self.H[u]+sum((x*h[S.A[j]] for j,x in self.G[u].items()),F(0))
            if any(not 0<=x<=1 for x in h):raise ArithmeticError('suffix')
            if sum((x*y for x,y in zip(alpha,h)),F(0))!=sum(O.values(),F(0)):raise AssertionError('suffix/visit consistency')
            result.update(suffix=tuple(h),suffix_stats=Q.stats())
        return result

def validate_chain(rows,stop,alpha,colors):
    n=len(rows)
    if len(stop)!=n or len(alpha)!=n or len(colors)!=n:raise ValueError('chain shape')
    for R,f,a in zip(rows,stop,alpha):
        if not isinstance(f,F) or not isinstance(a,F) or f<0 or a<0 or any(not isinstance(j,int) or not 0<=j<n or not isinstance(w,F) or w<0 for j,w in R.items()) or sum(R.values(),f)>1:raise ValueError('substochastic row')
    if sum(alpha,F(0))>1:raise ValueError('initial mass')
