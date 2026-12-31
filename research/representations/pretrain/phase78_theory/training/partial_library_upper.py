"""Certified partial executable-library likelihood upper.

General theorem: relax remaining program to a union of proper local
one-symbol transition kernels. At any observed prefix actual latent
support is contained in union reachability; predictive law lies in convex
hull of all offered row laws. Coordinate box relaxation plus exact
water-filling gives an all-history product upper (binary hull exact).
No observed future supplied to the program, no arbitrary target labels.

Concrete MEM1 abstract completion compiler uses lower critical-path
instruction bytes (max child cost, NOT sum) to preserve shared DAGs.
Local value projection relaxes cross-environment ties. Actual joint
output-root birth minimum charges one distinct missing typed value
once. Incomplete/cap always falls back to saturated causal oracle.
"""
from reusable_memory_kernel import *
from semantic_library_synthesis import Prefix,SemanticSearch
from time import perf_counter

class Meter:
    def __init__(self,work=None,records=None,deadline=float('inf')):
        self.work_cap=work;self.record_cap=records;self.end=deadline;self.S=Counter();self.peak=0
    def charge(self,k,n=1):
        if perf_counter()>=self.end:raise Refuse('partial bound deadline')
        if self.work_cap is not None and self.S['work']+n>self.work_cap:raise Refuse('partial bound work')
        self.S['work']+=n;self.S[k]+=n
    def retained(self,n):
        if self.record_cap is not None and n>self.record_cap:raise Refuse('partial bound retained records')
        self.peak=max(self.peak,n)

def box_row(C,L,U):
    """Exact maximum loglikelihood independent proper row inside
    coordinate intervals. Positive-count row uses p_i=clip(c_i/lambda)
    with exact breakpoint search; zero-count slack allocated afterwards.
    Returns None for impossible positive likelihood.
    """
    C=tuple(map(F,C));L=tuple(map(F,L));U=tuple(map(F,U));K=len(C)
    if len(L)!=K or len(U)!=K or any(c<0 for c in C)or any(not 0<=a<=b<=1 for a,b in zip(L,U))or not sum(L)<=1<=sum(U):raise ValueError('proper categorical box')
    A=[j for j,c in enumerate(C)if c];Z=[j for j,c in enumerate(C)if not c];p=list(L)
    if any(not U[j]for j in A):return None
    R=1-sum(L[j]for j in Z)
    if sum(U[j]for j in A)<=R:
        for j in A:p[j]=U[j]
    elif sum(L[j]for j in A)==R:
        for j in A:p[j]=L[j]
    else:
        D=sorted({C[j]/U[j]for j in A}|{C[j]/L[j]for j in A if L[j]})
        def row(t):return tuple(max(L[j],min(U[j],C[j]/t))for j in A)
        B=None
        for t in D:
            W=row(t)
            if sum(W)==R:B=W;break
        if B is None:
            for a,b in zip(D,D[1:]+[None]):
                # At lambda in (a,b), each active set fixed.
                x=(a+b)/2 if b is not None else a+1;fixed=F(0);n=F(0)
                for j in A:
                    r=C[j]/x
                    if r<L[j]:fixed+=L[j]
                    elif r>U[j]:fixed+=U[j]
                    else:n+=C[j]
                if n and R>fixed:
                    t=n/(R-fixed)
                    if t>=a and (b is None or t<=b):
                        W=row(t)
                        if sum(W)==R:B=W;break
        if B is None:raise AssertionError('categorical waterfill bracket')
        for j,v in zip(A,B):p[j]=v
    r=1-sum(p)
    for j in Z:
        d=min(r,U[j]-p[j]);p[j]+=d;r-=d
    if r or sum(p)!=1 or any(not L[j]<=p[j]<=U[j]for j in range(K)):raise AssertionError('proper waterfill')
    if any(not p[j]for j in A):return None
    return tuple(p)

def causal_hull(counts,alphabet,base,initial,options,meter,bit_cap=None):
    """Generic causal hidden transition ambiguity-set upper.
    options(h,s) yields whole proper kernels tuple(symbol,next_hidden,p).
    Every actual candidate local row must appear or lie in convex hull
    of offerings. No assumed correspondence of hidden labels across
    hypotheses beyond abstract state overapprox.
    """
    A=tuple(alphabet);J={a:i for i,a in enumerate(A)};S={b'':{initial}};ret=1;Q=[];Vrows={};pending=0
    for h,C in sorted(counts.items(),key=lambda z:(len(z[0]),z[0])):
        states=S.pop(h,set());ret-=len(states);meter.charge('prefixes')
        if not states:
            # No completion can make this observed prefix positive.
            return F(0),dict(rows=Vrows,impossible_prefix=True)
        L=[F(1)]*len(A);U=[F(0)]*len(A);anyrow=False
        for s in states:
            meter.charge('latent_states')
            for K in options(h,s):
                meter.charge('kernel_atoms',len(K));p=[F(0)]*len(A)
                for a,t,z in K:
                    if a not in J or z<0:raise ValueError('proper abstract kernel')
                    p[J[a]]+=z
                    if not z or not C.get(a,0):continue
                    y=h+bytes([a])
                    if y in counts:
                        W=S.setdefault(y,set())
                        if t not in W:W.add(t);ret+=1;meter.retained(ret)
                if sum(p)!=1:raise ValueError('kernel normalization')
                L=[min(x,y)for x,y in zip(L,p)];U=[max(x,y)for x,y in zip(U,p)];anyrow=True
        if not anyrow:return F(0),dict(rows=Vrows,impossible_prefix=True)
        p=box_row(tuple(C.get(a,0)for a in A),L,U);Vrows[h]=tuple(zip(L,U))
        if p is None:return F(0),dict(rows=Vrows,impossible_prefix=True)
        for a in A:
            if C.get(a,0):
                b=F(base(h,a))
                if b<=0:raise ValueError('positive reference')
                Q.append((p[J[a]]/b,C.get(a,0)))
    return checked_product(Q,bit_cap),dict(rows=Vrows,impossible_prefix=False)

def local_values(A,V,e,budget,w,meter):
    """Exact minimum critical-path-cost abstraction in MEM1 pointwise
    local value domain. Constants dominate other bit-only constructors
    locally; selection cannot create a new pointwise word value. Neither
    assertion is a semantic-program pruning claim.
    """
    B={x[1][e]:0 for x in V if x[0]==BIT};W={x[1][e]:0 for x in V if x[0]==WORD};oldB=set(B);oldW=set(W);meter.retained(len(B)+len(W))
    def offer(D,v,c):
        if c>budget or c>=D.get(v,budget+1):return False
        D[v]=c;meter.retained(len(B)+len(W));return True
    if budget>=1:
        offer(B,0,1);offer(B,1,1);offer(W,None,1)
    for v,d in B.items():
        meter.charge('value_offers');offer(W,bytes([v]),d+1+w)
    changed=True
    while changed:
        changed=False;X=tuple((v,c)for v,c in W.items()if v is not None)
        for k in range(2,min(A.W,(budget-2)//w)+1):
            fee=1+len(put(k))+k*w
            if fee>budget:continue
            for R in product(X,repeat=k):
                meter.charge('value_offers')
                n=sum(len(v)for v,c in R)
                if n>A.W:continue
                u=b''.join(v for v,c in R);c=fee+max(d for v,d in R)
                if offer(W,u,c):changed=True
    # Actual multiple roots need one distinct missing local typed value
    # per new instruction at least. Critical paths may overlap, so don't
    # sum those costs; only sum minimum individual record births.
    Q=[];M=A.M
    if None in W:Q.append((None,0)) # old fallback ignores writes
    for u,c in W.items():
        if u is None:continue
        for m in range(M):
            meter.charge('effect_offers')
            bits={(m>>j)&1 for j in range(A.s)}
            if not bits<=set(B):continue
            minbirth=(0 if u in oldW else 1+w)+sum(b not in oldB for b in bits)
            if minbirth>budget:continue
            Q.append((u,m));meter.retained(len(B)+len(W)+len(Q))
    return tuple(Q)

def partial_upper(A,V,budget,w,*,work_cap=None,record_cap=None,deadline=float('inf'),oracle_value=None):
    """Observed partial-library completion bound, exact or fallback.
    Named record cap bounds each local/cache/frontier store, not total RAM.
    budget is actual remaining instruction record bytes of all-live
    extensions at fixed pointer-width tier; header growth only narrows.
    """
    st=perf_counter();M=Meter(work_cap,record_cap,deadline);cache={};ret=0
    # Cheap deterministic certificate before any corpus preparation.
    if budget<1+w and not any(x[0]==WORD and any(v is not None for v in x[1])for x in V):
        return F(1),dict(complete=True,cheap_no_word=True,work=0,retained=0,seconds=perf_counter()-st)
    try:
        if oracle_value is None:O,C=oracle(A.docs,A.base,A.bit_cap)
        else:
            O=F(oracle_value);C=getattr(A,'_partial_counts',None)
            if C is None:
                C=defaultdict(Counter)
                for doc,n in A.docs:
                    for i,y in enumerate(doc):C[doc[:i]][y]+=n
                A._partial_counts=C
    except Refuse as e:return None,dict(complete=False,reason=str(e),work=0,seconds=perf_counter()-st)
    queried=set()
    def effect(h,m):
        nonlocal ret
        e=A.index[h,m];queried.add(e);M.charge('environment_projections',len(V)+1)
        # Local literals dominate input/memory reads; only the existing
        # pointwise value sets matter, not environment identity. Cache
        # exact equal seeds across all causal environments.
        key=frozenset((t,v[e])for t,v in V)
        if key not in cache:
            R=local_values(A,V,e,budget,w,M);ret+=len(R)+1;M.retained(ret);cache[key]=R
        return cache[key]
    G=tuple(F(b,a+b)for a,b in A.gates);gl=min(G);gh=max(G);G=(gl,gh)if gl!=gh else(gl,)
    def options(h,s):
        m,pending,nxt=s
        if pending:
            r=pending[1:];yield ((pending[0],(0,r,nxt)if r else(nxt,b'',0),F(1)),);return
        B=tuple(F(A.base(h,a))for a in(0,1));old=tuple((a,(m,b'',0),p)for a,p in enumerate(B));E=effect(h,m)
        # Empty output-root completion set: no model through this local
        # env; old row is conservative fallback for upper.
        if not E:yield old
        for u,n in E:
            if u is None:yield old;continue
            r=u[1:];t=(0,r,n)if r else(n,b'',0)
            for g in G:
                yield tuple((a,s,(1-g)*p)for a,s,p in old)+((u[0],t,g),)
    try:
        U,S=causal_hull(C,(0,1),A.base,(0,b'',0),options,M,A.bit_cap)
        if U>O:raise AssertionError('causal hull no stronger than saturated oracle')
        return U,dict(M.S,complete=True,retained=M.peak,abstract_environments=len(queried),distinct_local_seeds=len(cache),effect_records=ret,seconds=perf_counter()-st,**S)
    except Refuse as e:return O,dict(M.S,complete=False,reason=str(e),retained=M.peak,abstract_environments=len(queried),distinct_local_seeds=len(cache),effect_records=ret,seconds=perf_counter()-st)

class BoundedSearch(SemanticSearch):
    """Optional explicitly bounded proof probe. No change to reference
    solver default. Per named bound-work budget across all push probes;
    exhausted/unresolved falls back to ordinary exact search. Cheap
    no-word certificate attempted automatically even without budget.
    """
    def __init__(self,*args,bound_work=0,bound_records=None,**kwargs):
        super().__init__(*args,**kwargs);self.bound_work=bound_work;self.bound_records=bound_records;self.bound_used=0;self.bound_seconds=0.
    def push(self,k,width,P):
        A=self.A[k];fee=A.lower_fee(len(P.order),P.cost,width);remaining=self.cap()-fee
        if remaining<0 or len(P.order)>1<<(8*width):return
        key=k,width,frozenset(P.order);old=self.seen.get(key)
        if old is not None and old<=P.cost:return super().push(k,width,P)
        V=tuple(self.signatures[k][j]for j in P.order)
        cheap=remaining<1+width and not any(x[0]==WORD and any(v is not None for v in x[1])for x in V)
        if cheap or self.bound_used<self.bound_work:
            U,Z=partial_upper(A,V,remaining,width,work_cap=max(0,self.bound_work-self.bound_used),record_cap=self.bound_records,deadline=self.end,oracle_value=self.oracle)
            self.bound_used+=Z.get('work',0);self.bound_seconds+=Z['seconds'];self.S['bound_probes']+=1
            if not Z['complete']:self.S['bound_refusals']+=1
            if U<=self.best*F(1<<(8*fee)):
                self.check(1 if old is None else 0);self.seen[key]=P.cost;self.S['bound_pruned']+=1;return
        return super().push(k,width,P)
    def run(self):
        M,z,S=super().run();return M,z,dict(S,bound_named_work=self.bound_used,bound_seconds=self.bound_seconds)
