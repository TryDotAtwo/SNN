"""Exact laminar-count structural mixture solver and exchange certificate."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from math import prod
from mixture_global import AdditiveWire,factor,insert,pareto

def laminar(M):
    """Actual row pairs (numerator,denominator) partition components in <=2
    classes, oriented by one common reference component. Constant ratio rows
    ignored regardless number of distinct proportional pairs.
    """
    root=frozenset(range(M.J));R=defaultdict(list);const=F(1)
    for n,d,w in M.R:
        p=tuple(a/b for a,b in zip(n,d))
        if all(a==p[0]for a in p):
            const*=p[0]**w;continue
        pairs=set(zip(n,d))
        if len(pairs)!=2:return None
        ref=(n[0],d[0]);S=frozenset(j for j in root if (n[j],d[j])!=ref)
        j=min(S);R[S].append((n[j],n[0],d[j],d[0],w))
    G=set(R)|{root}|{frozenset((j,))for j in root}
    for a in G:
        for b in G:
            if a&b and not (a<=b or b<=a):return None
    children={a:[]for a in G}
    for a in G:
        if a==root:continue
        b=min((b for b in G if a<b),key=len);children[b].append(a)
    for a in G:
        children[a].sort(key=lambda s:tuple(sorted(s)))
        if len(a)>1:assert frozenset().union(*children[a])==a
    return root,dict(R),children,const
def range_sum(S,l,u,D):
    a=sum(l[j]for j in S);b=sum(u[j]for j in S)
    return max(a,D-(sum(u)-b)),min(b,D-(sum(l)-a))
def local(M,T,S,t):
    root,R,ch,const=T;D=M.D
    return (const if S==root else F(1))*prod(
        ((a*t+b*(D-t))/(c*t+d*(D-t)))**w for a,b,c,d,w in R.get(S,()))
def logconcave(P):
    yes=[i for i,x in enumerate(P)if x>0]
    if not yes:return False
    if len(yes)!=yes[-1]-yes[0]+1:return False
    return all(P[i]**2>=P[i-1]*P[i+1]for i in range(1,len(P)-1))
def exchange_certificate(M,T,wire,l,u,cap=None):
    """Sufficient exact global 1-ticket local criterion.
    Hard-cap knapsack and variable shared header excluded from this proof.
    """
    if cap is not None:return False
    root,R,ch,const=T
    if wire.header:
        # Constant active header or identically absent header is harmless.
        mandatory=any(a and l[j]>0 for j,a in enumerate(wire.native))or sum(
            u[j]for j,a in enumerate(wire.native)if not a)<M.D
        absent=all(not a or not u[j]for j,a in enumerate(wire.native))
        if not (mandatory or absent):return False
    for S in ch:
        a,b=range_sum(S,l,u,M.D)
        seq=[local(M,T,S,t)*(
             factor(wire.c[next(iter(S))][t])if len(S)==1 else F(1))
             for t in range(a,b+1)]
        if not logconcave(seq):return False
    return True

def solve_laminar(M,T,wire,l,u,cap,max_pairs):
    """Exact raw-score Pareto plus real wire, hard cap optional.
    Abort on declared pair/leaf-entry attempts, leaving general solver fallback.
    """
    root,R,ch,const=T;log=Counter();work=0
    def tick():
        nonlocal work
        if work>=max_pairs:raise StopIteration
        work+=1
    def feasible_prefix(bits,active):
        return cap is None or bits+wire.common+wire.header*active<=cap
    def walk(S):
        a,b=range_sum(S,l,u,M.D)
        if len(S)==1:
            j=next(iter(S));A={}
            for t in range(a,b+1):
                tick();c=wire.c[j][t];h=bool(wire.native[j]and t)
                if feasible_prefix(c,h):A[t,h]={c:(local(M,T,S,t),((j,t),))}
            return A
        A={(0,False):{0:(F(1),())}}
        for T0 in ch[S]:
            B=walk(T0);C={}
            for (t,h),V in A.items():
                for (s,g),W in B.items():
                    if t+s>b:continue
                    Q=C.setdefault((t+s,h or g),{})
                    for c,(p,x)in V.items():
                        for e,(q,y)in W.items():
                            tick()
                            if feasible_prefix(c+e,h or g):insert(Q,c+e,(p*q,x+y))
            A={k:pareto(v)for k,v in C.items()if v}
        D={}
        for (t,h),V in A.items():
            if t<a or t>b:continue
            z=local(M,T,S,t)
            D[t,h]=pareto({c:(p*z,x)for c,(p,x)in V.items()})
        return D
    try:A=walk(root)
    except StopIteration:
        return False,None,None,dict(laminar_pairs=work,laminar_aborted=1)
    ans=None;best=None;log['laminar_pairs']=work
    for (t,h),V in A.items():
        assert t==M.D
        for c,(p,x)in V.items():
            k=tuple(z for j,z in sorted(x));assert M.valid(k,l,u)
            b=c+wire.common+wire.header*h;assert b==wire.cost(k)
            assert M.likelihood(k)==p
            q=p*factor(b)
            if best is None or q>best:best,ans=q,k
    log['laminar_complete']=1;log['laminar_groups']=len(ch)
    log['exchange_global_certificate']=int(exchange_certificate(M,T,wire,l,u,cap))
    return True,ans,best,dict(log)
