"""Exact directional rectangle all-use auxiliary optimization.
Fixed query mask + arbitrary donor activation on a paid causal partition:
negative auxiliary is submodular (modular reward, concave penalty on
nonnegative integer subset sums). Adaptive exact log-group mincut chords.
No floating point, no dense per-donor likelihood replay, no cardinality
constraint claim. Fixed donor mask gives exact arbitrary query-tree DP.
"""
from donor_role_key import *
from collections import deque

def scale(A,x):return Counter({k:v*x for k,v in A.items()if v*x})
def constant(x):return Counter({2:F(x)})if x else Counter()
def bag_value(q,m):R=Counter();atom(R,q,m);return R

def leaves(t):
    return (t,)if type(t)is int else leaves(t[1])+leaves(t[2])
def mask_tree(t,S):
    return(0 if t in S else -1)if type(t)is int else(t[0],mask_tree(t[1],S),mask_tree(t[2],S))
def rect(L,u,Q,D):
    return RoleModel(L.old,((u,equality_rectangle(Q,D)),))

@dataclass(frozen=True)
class Term:
    counts:tuple # sparse ((donor_group, nonnegative integer count), ...)
    den:int
    mass:F
    @property
    def top(self):return sum(v for i,v in self.counts)
    def x(self,S):return sum(v for i,v in self.counts if i in S)
    def knot(self,x,u):return bag_value(F(self.den+u*x,self.den),self.mass)

class RectangleAux:
    def __init__(self,L,query,partition,u):
        if type(u)is not int or u<1 or any(x not in(-1,0)for x in leaves(query))or 0 not in leaves(query):raise ValueError('query must have active key')
        A=leaves(partition)
        if min(A)<0 or len(set(A))!=len(A):raise ValueError('distinct donor partition leaves')
        self.L=L;self.B=L.B;self.query=query;self.partition=partition;self.u=u;self.groups=tuple(A)
        self.q=L.labels(query);self.p=L.labels(partition)
        self.reward={b:Counter()for b in A};T=Counter()
        for D,P in zip(L.D,L.posterior()):
            O=defaultdict(Occ)
            for i,p in enumerate(D.pr):O[self.p[p]].append(i)
            for i,p in enumerate(D.pr):
                if not i or self.q[p]<0:continue
                m,C=P[i]
                if not m:continue
                self.B.charge('rectangle posterior groups',len(O)+len(C)+1)
                for (q,w),v in C:atom(self.reward[self.p[q]],F(w+u,w),v)
                counts=tuple((b,x)for b,o in sorted(O.items())if(x:=o.count(i,L.old.K)))
                den=D.den[i];g=gcd(den,*(v for b,v in counts))
                k=den//g,tuple((b,v//g)for b,v in counts)
                T[k]+=m
        self.terms=tuple(Term(c,d,m)for(d,c),m in T.items())
        self.fixed=len(rect(L,u,query,mask_tree(partition,set())).wire())-len(L.old.wire())
        # Query branch is serialized first, so label0 already defined.
        # Each active donor leaf changes OFF tag1B to alias tag+ULEB(0)=2B.
        assert len(rect(L,u,query,mask_tree(partition,set(A))).wire())-len(L.old.wire())==self.fixed+len(A)
        self.B.retain(sum(len(t.counts)for t in self.terms)+sum(len(v)for v in self.reward.values()))
    def actual(self,S):
        z=constant(8*(self.fixed+len(S)))
        for i in S:z=bag_add(z,minus(self.reward[i]))
        for t in self.terms:z=bag_add(z,t.knot(t.x(S),self.u))
        return z
    def model(self,S):
        X=rect(self.L,self.u,self.query,mask_tree(self.partition,S))
        assert len(X.wire())-len(self.L.old.wire())==self.fixed+len(S)
        return RoleModel.read(X.wire(),self.L.old)

class LogFlow:
    """Edmonds-Karp in ordered additive real log-product group; capacities
    rational linear combinations of exact log integers, no giant powers.
    Named edge/work caps are not hard physical memory or wall bounds."""
    def __init__(self,n,B):self.G=[[]for _ in range(n)];self.B=B;self.edges=0;self.rounds=0
    def add(self,i,j,c):
        if not c:return
        q=cmp(c,Counter(),self.B)
        if q<0:raise ArithmeticError('negative capacity')
        if not q:return
        A,Z=self.G[i],self.G[j];A.append([j,len(Z),c]);Z.append([i,len(A)-1,Counter()]);self.edges+=1
        self.B.retain(len(self.G)+2*self.edges)
    def cut(self,s,t):
        G=self.G;B=self.B;flow=Counter()
        while True:
            pred={s:None};Q=deque([s]);self.rounds+=1
            while Q and t not in pred:
                i=Q.popleft()
                for k,(j,r,c)in enumerate(G[i]):
                    B.charge('cut arc visit')
                    if j not in pred and c and cmp(c,Counter(),B)>0:pred[j]=i,k;Q.append(j)
            if t not in pred:return flow,set(pred)
            j=t;v=None
            while j!=s:
                i,k=pred[j];c=G[i][k][2]
                if v is None or cmp(c,v,B)<0:v=c
                j=i
            j=t
            while j!=s:
                i,k=pred[j];q,r,c=G[i][k];assert q==j
                G[i][k][2]=bag_add(c,minus(v));G[j][r][2]=bag_add(G[j][r][2],v);j=i
            flow=bag_add(flow,v);B.charge('cut augment')

def chord_cut(A,knots):
    B=A.B;n=len(A.groups);idx={p:i for i,p in enumerate(A.groups)}
    U=[bag_add(constant(8),minus(A.reward[p]))for p in A.groups];E=[];N=n
    for t,K in zip(A.terms,knots):
        V=sorted(K)
        if len(V)<2:continue
        Y=[t.knot(x,A.u)for x in V]
        S=[scale(bag_add(b,minus(a)),F(1,y-x))for x,y,a,b in zip(V,V[1:],Y,Y[1:])]
        for k,d in t.counts:
            i=idx[k];U[i]=bag_add(U[i],scale(S[-1],d))
        for j in range(1,len(S)):
            c=bag_add(S[j-1],minus(S[j]));v=N;N+=1;U.append(scale(c,V[j]))
            for k,d in t.counts:E.append((idx[k],v,scale(c,d)));B.charge('cut hinge arc')
        B.retain(N+len(E))
    s=N;t=N+1;C=constant(8*A.fixed);G=LogFlow(N+2,B)
    for i,j,v in E:G.add(i,j,v)
    for i,v in enumerate(U):
        q=cmp(v,Counter(),B)
        if q>0:G.add(i,t,v)
        elif q<0:G.add(s,i,minus(v));C=bag_add(C,v)
    flow,S=G.cut(s,t)
    return bag_add(C,flow),{A.groups[i]for i in S if i<n},dict(arcs=G.edges,nodes=N+2,rounds=G.rounds)

def optimize_donor(A,byte_cap=None):
    """Exact unrestricted fixed-topology posterior paid optimum on donor
    membership; hard arbitrary cap binding means unresolved, not false
    optimum. Every candidate is actual priced and full raw replayed.
    """
    L=A.L;B=A.B;cap=L.cap(byte_cap);old=L.old
    if cap<len(old.wire()):raise ValueError('cap excludes OFF')
    K=[{0,t.top}for t in A.terms]
    lower=bag_add(constant(8*A.fixed),minus(bag_add(*A.reward.values())))
    best=set();v=A.actual(best);steps=[];complete=False
    feasible=old;paid=L.oldpaid
    try:
        while True:
            b,S,log=chord_cut(A,K)
            if cmp(b,lower,B)>0:lower=b
            z=A.actual(S)
            if cmp(z,v,B)<0:best,v=S,z
            if cmp(b,z,B)>0:raise ArithmeticError('chord bound')
            M=A.model(S);x=None
            if len(M.wire())<=cap:
                R=RoleRep(L);x=fee(R.raw(((A.u,R.labels(M.heads[0][1])),)),len(M.wire()))
                if cmp(x,paid,B)>0:feasible=M;paid=x
            steps.append(dict(**log,selected=len(S),lower=tuple(map(str,enclosure(b))),candidate=tuple(map(str,enclosure(z))),raw_scored=x is not None))
            if cmp(b,z,B)==0:complete=True;break
            add=0
            for t,P in zip(A.terms,K):
                x=t.x(S)
                if x not in P:P.add(x);add+=1
            if not add:raise ArithmeticError('missing chord refinement')
            B.charge('new chord knots',add)
    except (Refuse,RecursionError,MemoryError):pass
    # Exact unrestricted optimum is also constrained if minimizing witness
    # itself fits. Infeasible witness does NOT prove constrained optimum.
    exact=complete and len(L.old.wire())+A.fixed+len(best)<=cap
    return feasible,best,dict(complete_unrestricted=complete,complete_cap=exact,auxiliary_lower=tuple(map(str,enclosure(lower))),best_auxiliary_cost=tuple(map(str,enclosure(v))),actual_paid_gain=tuple(map(str,enclosure(bag_add(paid,minus(L.oldpaid))))),terms=len(A.terms),groups=len(A.groups),knots=sum(map(len,K)),steps=steps)

def query_rewards(L,donor,u):
    P=L.labels(donor);m=sum(1<<i for i,x in enumerate(P)if x>=0);R=[Counter()for _ in L.profiles]
    if any(x not in(-1,0)for x in leaves(donor)):raise ValueError('binary donor mask')
    for D,Q in zip(L.D,L.posterior()):
        for i,p in enumerate(D.pr):
            if not i:continue
            q,C=Q[i]
            if not q:continue
            L.B.charge('query rewards',len(C)+1)
            for (j,w),v in C:
                if m>>j&1:atom(R[p],F(w+u,w),v)
            d=D.den[i];atom(R[p],F(d,d+u*D.moments(i,m)),q)
    return R

def optimize_query(L,donor,u,byte_cap=None):
    """Fixed donor mask exact arbitrary offered Boolean causal query-tree
    EM auxiliary at full actual wire, including one first-active label
    credit and arbitrary hard byte cap. Actual raw replay authority."""
    cap=L.cap(byte_cap);old=L.old;B=L.B
    if cap<len(old.wire()):raise ValueError('cap excludes OFF')
    # Query active leaf virtual fee2; global first definition saves1 byte.
    # All donor active leaves subsequently alias0. Fixed wrapper/predicate
    # root and donor tree fee inferred from actual one-active query wire.
    fixed=len(rect(L,u,0,donor).wire())-1
    limit=cap-fixed+1
    R=query_rewards(L,donor,u);memo={};best=Counter();tree=None
    def go(m,h):
        k=m,h
        if k in memo:return memo[k]
        B.charge('query DP')
        A={(1,0):(constant(-8),-1)}
        if h>=2:A[(2,1)]=(fee(bag_add(*(R[i]for i in bits(m))),2),0)
        for a,b,q in L.splits(m):
            c=1+len(q.wire())
            if h<c+2:continue
            for(i,s),(x,U)in go(a,h-c-1).items():
                for(j,t),(y,V)in go(b,h-c-1).items():
                    k=i+j+c,s|t;B.charge('query joins')
                    if k[0]>h:continue
                    z=fee(bag_add(x,y),c)
                    if k not in A or cmp(z,A[k][0],B)>0:A[k]=z,(q,U,V)
        D={};last={}
        for(k,s),(z,t)in sorted(A.items()):
            if s not in last or cmp(z,last[s],B)>0:D[(k,s)]=z,t;last[s]=z
        memo[m,h]=D;B.retain(sum(len(x)for x in memo.values()));return D
    try:
        if limit>=2:
            for(k,s),(z,t)in go(L.full,limit).items():
                if not s:continue
                q=fee(z,fixed-len(old.wire())-1)
                if tree is None or cmp(q,best,B)>0:best,tree=q,t
        if tree is None:return old,dict(complete=True,states=len(memo),accepted=False)
        M=rect(L,u,tree,donor);assert len(M.wire())<=cap
        R=RoleRep(L);paid=fee(R.raw(((u,R.labels(M.heads[0][1])),)),len(M.wire()))
        if cmp(paid,L.oldpaid,B)>0:return M,dict(complete=True,states=len(memo),accepted=True,auxiliary_wire=M.wire().hex(),auxiliary_bits=tuple(map(str,enclosure(best))),paid_gain=tuple(map(str,enclosure(bag_add(paid,minus(L.oldpaid))))))
        return old,dict(complete=True,states=len(memo),accepted=False,auxiliary_wire=M.wire().hex(),auxiliary_bits=tuple(map(str,enclosure(best))))
    except (Refuse,RecursionError,MemoryError):return old,dict(complete=False,states=len(memo),accepted=False)
