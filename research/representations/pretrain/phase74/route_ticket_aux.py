"""Exact all-use ticket auxiliary coordinate on arbitrary choice sets.

This is Luce/Bradley--Terry likelihood with posterior (rational) counts,
not independent categorical rows. Fixed-support EM is a lower certificate,
never a raw-likelihood upper, and cannot discover zero support in general.
The auxiliary coordinate is globally optimized over the *ratio* t/s,
including all primitive integer widths up to the declared T. Actual
dictionary collisions are explicitly included.
"""
from shared_route_tickets import *
from ctw_quant_row import predecessor
from gcd_product_compare import compare

class Aux:
    def __init__(self,counts,t):
        self.t=tuple(t);self.C={tuple(S):Counter({j:F(n)for j,n in V.items()if n})for S,V in counts.items()}
        if any(not S or len(set(S))!=len(S)or any(not 0<=j<len(t)for j in S)or any(j not in S or n<0 for j,n in V.items())for S,V in self.C.items()):raise ValueError('auxiliary choice-set counts')
        if any(any(not p and V[j]>0 for j,p in zip(S,law(t,S)))for S,V in self.C.items()):raise ValueError('posterior outside old support')
        self.d=lcm(*(n.denominator for V in self.C.values()for n in V.values()))
        self.N=sum(sum(V.values())for V in self.C.values())
    def bag(self,t,fee):
        D=Counter({2:-8*fee*self.d})
        for S,V in self.C.items():
            for j,p in zip(S,law(t,S)):
                n=int(V[j]*self.d)
                if not n:continue
                if not p:return None
                D[p.numerator]+=n;D[p.denominator]-=n
        return tuple((p,n)for p,n in D.items()if p>1 and n)
    def cmp(self,t,fee,u,oldfee,deadline=None):
        A=self.bag(t,fee);B=self.bag(u,oldfee)
        if A is None:return -1 if B is not None else 0
        if B is None:return 1
        c,_=compare(A,B,deadline=deadline)
        if c is None:raise Refuse('auxiliary exact log comparison')
        return c
    def gauge(self,t=None):
        """Positive-support EM hypergraph components, based on actual
        expected invocation masses (FIT gauge only, unlike codec gauge).
        """
        t=self.t if t is None else t;P={j:j for j,x in enumerate(t)if x}
        def find(i):
            while P[i]!=i:i=P[i]
            return i
        for S,V in self.C.items():
            A=[j for j in S if t[j]]
            if A and sum(V.values()):
                h=find(A[0])
                for j in A[1:]:P[find(j)]=h
        Q=defaultdict(list)
        for j in P:Q[find(j)].append(j)
        return tuple(map(tuple,Q.values()))

def coordinate_family(t,j,T):
    # All other positive tickets retain relative ratios; s rescales
    # them jointly. t_j/s is the one projective coordinate.
    U=list(t);U[j]=0;d=gcd(*U)
    if not d:return tuple(U),0
    U=tuple(x//d for x in U);return U,T//max(U)

def size_caps(U,S,T,j):
    """Nested rectangles for EVERY actual row encoding fee. Each point
    in the primitive domain lies in a rectangle whose chosen-mode
    payload is no dearer than that point; reduction can only help.
    """
    if S<1 or T<1:return ()
    A={S};B={T};w=7
    while 1<<w<=T:
        B.add((1<<w)-1);w+=7
    for u in U:
        if u:
            w=7
            while 1<<w<=S*u:
                A.add(((1<<w)-1)//u);w+=7
    Q={(a,b)for a in A if a>=1 for b in B if b>=1}
    for w in range(1,T.bit_length()+1):
        m=(1<<w)-1;a=min(S,m//max(U));b=min(T,m)
        if a and b:Q.add((a,b))
    return tuple(sorted(Q))

def coord_candidates(A,t,j,T,deadline=float('inf')):
    """Exact row payload Pareto candidates on fixed positive support,
    using rational nearest-neighbor in rectangular ticket lattices.
    Cost counting by named rectangle/root queries, not limbs/wall.
    """
    t=tuple(t)
    if not t[j] or max(t)>T:raise ValueError('positive coordinate in declared cube')
    U,S=coordinate_family(t,j,T)
    if S==0:return (t,),dict(rectangles=0,derivatives=0)
    D=[]
    for R,V in A.C.items():
        if j in R and sum(V.values()):D.append((V[j],sum(V.values()),sum(U[k]for k in R)))
    stats=Counter()
    def derivative(r):
        stats['derivatives']+=1
        return sum((c-n*r/(r+d)for c,n,d in D),F(0))
    lo=F(1,S);hi=F(T)
    if derivative(lo)<=0:hi=lo
    elif derivative(hi)>=0:lo=hi
    else:
        while hi-lo>=F(1,S*S):
            if perf_counter()>=deadline:raise Refuse('auxiliary root bracket deadline')
            m=(lo+hi)/2;d=derivative(m)
            if d==0:lo=hi=m;break
            if d>0:lo=m
            else:hi=m
    Q={t};rect=size_caps(U,S,T,j);stats['rectangles']=len(rect)
    for a,b in rect:
        if perf_counter()>=deadline:raise Refuse('auxiliary lattice deadline')
        for v in (lo,hi):
            pair=predecessor(a,b,v,1,stats)
            if pair is not None:
                s,x=pair;V=[s*u for u in U];V[j]=x;Q.add(tuple(V))
            pair=predecessor(b,a,1/v,1,stats)
            if pair is not None:
                x,s=pair;V=[s*u for u in U];V[j]=x;Q.add(tuple(V))
    return tuple(sorted(Q)),dict(stats,root_interval=(lo,hi),candidates=len(Q))

def same_family(t,U,j,t0,active,T):
    """Canonical existing-row collision; uniform row has a positive
    representative iff original fixed others permit equal active tickets.
    """
    if max(t)>T:return False
    if not any(t):
        return set(i for i,v in enumerate(t0)if v)==set(active) and len({U[i]for i in active if i!=j})<=1
    if not t[j]:return False
    V=list(t);V[j]=0;d=gcd(*V)
    return bool(d and tuple(v//d for v in V)==U and {i for i,v in enumerate(t)if v}=={i for i,v in enumerate(t0)if v})

def exact_aux_coordinate(M,contexts,counts,j,T,deadline=float('inf')):
    """Global actual-paid auxiliary optimum in one projective coordinate,
    fixed chosen operator support, gate and affected context set. Other
    dictionary rows fixed. All collisions (including uniform fallback)
    compared explicitly. On cap/refusal, return best exact feasible offer
    and mark incomplete. Not a global raw optimum.
    """
    I=tuple(sorted(set(contexts)));active={i for i,x in enumerate(M.ops)if x}
    if not I or any(M.rows[i]!=M.rows[I[0]]for i in I)or j not in active:raise ValueError('shared coordinate users')
    old=M.rows[I[0]];t=old if any(old)else tuple(int(i in active)for i in range(len(old)))
    if not t[j] or max(t)>T:raise ValueError('positive support and cap')
    A=Aux(counts,t);BM=M;row=old;fee=len(M.wire());stats=Counter();complete=True;reason=None;U,S=coordinate_family(t,j,T)
    if not S:return M,dict(complete=True,candidates=1,strict=False,reason='one positive ticket, scale only')
    def evaluate(v):
        nonlocal BM,row,fee
        R=list(M.rows)
        for i in I:R[i]=v
        X=Model.make(M.base,M.ops,R,M.gate);w=X.rows[I[0]];f=len(X.wire());stats['scored']+=1
        if A.cmp(w,f,row,fee,deadline if deadline!=float('inf')else None)>0:
            BM=X;row=w;fee=f;stats['accepted']+=1
    try:
        # Dictionary collisions can lower actual global fee beyond the
        # monotone per-row payload strata. Test each exact collision.
        for v in set(M.rows)|{(0,)*len(t)}:
            if same_family(v,U,j,t,active,T):evaluate(v)
        W,Z=coord_candidates(A,t,j,T,deadline)
        stats.update({k:v for k,v in Z.items()if isinstance(v,int)})
        # Constant reference count/width and other row terms for every
        # noncollision: the row payload order suffices for its Pareto set.
        seen=set()
        for v in W:
            if perf_counter()>=deadline:raise Refuse('auxiliary decoded candidate deadline')
            w=primitive(v,active)
            if w not in seen:seen.add(w);evaluate(w)
    except Refuse as e:complete=False;reason=str(e)
    if BM!=M and Model.read(BM.wire(),M.base,len(M.ops),len(M.rows))!=BM:raise AssertionError('route codec')
    return BM,dict(stats,complete=complete,reason=reason,strict=BM!=M,old_bytes=len(M.wire()),new_bytes=fee)

def paid_em_step(charts,M,contexts,j,T,replay=None,deadline=float('inf')):
    """Compute exact full raw route posterior; proposal is exact
    conditional global ratio-coordinate auxiliary optimization; actual
    decoded whole raw score remains the authority. All-zero fallback
    rows lifted to equivalent uniform positives by coordinate routine.
    """
    I=tuple(contexts);C,D,S=posterior(charts,M)
    V=defaultdict(Counter)
    for (i,A),w in C.items():
        if i in I:V[A].update(w)
    X,m=exact_aux_coordinate(M,I,V,j,T,deadline);old=corpus_value(charts,M)/F(1<<(8*(len(M.wire())-len(M.base))));new=corpus_value(charts,X)/F(1<<(8*(len(X.wire())-len(X.base))))
    if new>old:
        Y=Model.read(X.wire(),M.base,len(M.ops),len(M.rows))
        if replay is not None and replay(Y)!=new:raise AssertionError('independent raw EM replay')
        return Y,new,dict(m,raw_accept=True,posterior=S)
    return M,old,dict(m,raw_accept=False,posterior=S)
