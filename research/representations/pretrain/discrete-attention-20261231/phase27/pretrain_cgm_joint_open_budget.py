"""Exact hard wire-cap extension of cgm_groups.
Sparse resource Pareto frontiers; full likelihood and real price, no corpus.
Reference stores witnesses explicitly; no physical memory or speed claim.
"""
from fractions import Fraction as F
from itertools import product
from collections import Counter
from heapq import heappush,heappop
from math import prod
from cgm_groups import cost,allocated,modes,factor,prefer

def put(D,c,r):
    if c in D:D[c]=prefer(D[c],r)
    else:D[c]=r
def pareto(D):
    # Higher cost and no larger raw likelihood never helps future independent
    # multiplicative evidence, nonnegative resource extension, or price.
    out={};best=None
    for c,r in sorted(D.items()):
        if best is None or r[0]>best:out[c]=r;best=r[0]
    return out
def combine(A,B,cap,log):
    C={}
    for a,(x,r)in A.items():
        for b,(y,s)in B.items():
            log['knapsack_pairs']+=1
            if a+b<=cap:put(C,a+b,(x*y,r+s))
    return pareto(C)

def top2_add(row,h,r):
    """Two best records from different current axis label IDs, exact tie."""
    if h in row:row[h]=prefer(row[h],r)
    else:row[h]=r
    if len(row)>2:
        # Keep best score, then smallest witness, then smallest ID.
        k=max(row,key=lambda k:(-row[k][0],row[k][1],k))
        # max(-score, witness) selects WORST score / lex-largest tie.
        # Last field k breaks equal witnesses, harmless.
        del row[k]

def transform_budget(values,sizes,lines,cap,log):
    """Each mode affine Hamming cost = intercept + slope * count.
    Separately transform each label axis, with exact shifted-cost exclusion.
    Top-two distinct labels avoid paying a slope for unchanged label.
    """
    out={x:{}for x in values}
    for a,lam in lines:
        if a>cap:continue
        D=cap-a
        T={x:{c:r for c,r in z.items()if c<=D}for x,z in values.items()}
        for h,q in enumerate(sizes):
            if q==1 or lam>D:continue
            group={}
            for x,z in T.items():
                K=group.setdefault(x[:h]+x[h+1:],{})
                for c,r in z.items():
                    if c+lam<=D:
                        top2_add(K.setdefault(c,{}),x[h],r);log['top2_records']+=1
            U={}
            for x,z in T.items():
                C=dict(z)
                for c,R in group[x[:h]+x[h+1:]].items():
                    k=[r for j,r in R.items()if j!=x[h]]
                    if k:
                        r=k[0]
                        for s in k[1:]:r=prefer(r,s)
                        put(C,c+lam,r);log['axis_shift_records']+=1
                U[x]=pareto(C)
            T=U;log['axis_states']+=len(T)
            log['transient_frontier_records']=max(log['transient_frontier_records'],
                 sum(map(len,T.values()))+sum(sum(len(v)for v in r.values())for r in group.values()))
        for x,z in T.items():
            for c,r in z.items():put(out[x],c+a,r);log['mode_union_records']+=1
    return {x:pareto(z)for x,z in out.items()}

def block(P,b,S,fixed,cap):
    A=[tuple(h for h in b if h in a)for a in P.A]
    V=[None]*P.N;M=[None]*P.N;log=Counter()
    K={v:tuple(A[P.parents[v]].index(h)for h in A[v])for v in range(1,P.N)}
    for v in range(P.N-1,-1,-1):
        T={}
        for x in product(*(range(P.sizes[h])for h in A[v])):
            w=F(1)
            for h,q in zip(A[v],x):
                if h in P.U[v]:w*=P.U[v][h][q]
            z={0:(w,tuple((v,h,q)for h,q in zip(A[v],x)))}
            for u in P.ch[v]:
                y=tuple(x[i]for i in K[u]);z=combine(z,M[u][y],cap,log)
            T[x]=z
        V[v]=T
        log['label_states']+=len(T);log['retained_records']+=sum(map(len,T.values()))
        if v:
            if v in fixed:lines=((0,fixed[v][1]),)
            else:lines=modes(P.C[v],sum(S[v].get(h,0)for h in b))
            M[v]=transform_budget(T,tuple(P.sizes[h]for h in A[v]),lines,cap,log)
            log['retained_records']+=sum(map(len,M[v].values()))
    z={}
    for x,R in V[0].items():
        for c,r in R.items():put(z,c,r)
    return pareto(z),log

def witness(P,R):
    x=[{}for _ in range(P.N)]
    for v,h,q in R:
        assert h not in x[v];x[v][h]=q
    Y=[]
    for v,a in enumerate(x):
        r=[0]*P.H if not v else list(Y[P.parents[v]])
        for h,q in a.items():r[h]=q
        Y.append(tuple(r))
    return tuple(Y)
def raw(P,Y):
    return prod(u[Y[v][h]]for v,r in enumerate(P.U)for h,u in r.items())
def priced(p,b,charge):return p*factor(b)if charge else p
def constant_labels(P):
    a=[]
    for h,Q in enumerate(P.domains):
        z=[prod(r[h][q]for r in P.U if h in r)for q in range(len(Q))]
        a.append(max(range(len(z)),key=lambda q:(z[q],-q)))
    return tuple(tuple(a)for _ in range(P.N))

def relaxed_budget(P,partition,S,fixed,B,charge=True):
    P.validate_partition(partition);P.validate_shares(S)
    assert all(1<=v<P.N and m in modes(P.C[v])for v,m in fixed.items())
    intercept=sum(a for a,lam in fixed.values());cap=B-intercept
    log=Counter()
    if cap<0:return F(0),None,None,None,{},log
    z={0:(F(1),())}
    for b in partition:
        q,L=block(P,b,S,fixed,cap);log.update(L)
        z=combine(z,q,cap,log)
        if not z:return F(0),None,None,None,{},log
    if not z:return F(0),None,None,None,{},log
    c,(prob,R)=max(z.items(),key=lambda cr:(priced(cr[1][0],cr[0]+intercept,charge),-cr[0]))
    Y=witness(P,R);assert prob==raw(P,Y)
    U=priced(prob,c+intercept,charge)
    _,actual=P.evaluate(Y);T=priced(prob,actual,charge)if actual<=B else None
    # Validate exact relaxed cost against reconstructed labels. Any overpriced
    # auxiliary mode for unknown node has a cheaper representation and is dominated.
    def rc(v):
        p,q=Y[P.parents[v]],Y[v]
        if v in fixed:
            a,b=fixed[v];return a+b*sum(x!=y for x,y in zip(p,q))
        return sum(allocated(P.C[v],sum(S[v].get(h,0)for h in b),
                             sum(p[h]!=q[h]for h in b))for b in partition)
    assert c+intercept==sum(rc(v)for v in range(1,P.N))
    slack={}
    for v in range(1,P.N):
        if v in fixed:continue
        p,q=Y[P.parents[v]],Y[v]
        s=cost(P.C[v],sum(x!=y for x,y in zip(p,q)))-rc(v)
        assert s>=0
        if s:slack[v]=s
    return U,T,Y,actual,slack,log

def solve_budget(P,B,max_cells,max_relaxations,partition=None,shares=None,charge=True):
    """Exact cap in variable wire BITS (subtract all mandatory common framing).
    max_cells counts label-state cells, max_relaxations solver batches. Each
    frontier has <=B+1 exact-bit slots; witness/limb RAM and operations extra.
    Return rigorous likelihood (or priced MDL) interval at a work cut.
    """
    assert isinstance(B,int) and B>=0 and isinstance(max_relaxations,int) and max_relaxations>=1
    A=P.partition(max_cells)if partition is None else tuple(map(tuple,partition))
    P.validate_partition(A);assert P.cells(A)<=max_cells
    S=P.default_shares()if shares is None else shares;P.validate_shares(S)
    Y=constant_labels(P);incumbent=raw(P,Y);ans=Y;bits=0
    log=Counter();queued=[];calls=serial=0
    def attempt(fixed):
        nonlocal incumbent,ans,bits,calls,serial
        U,T,Y,wire,slack,L=relaxed_budget(P,A,S,fixed,B,charge);calls+=1;log.update(L)
        if T is not None and T>incumbent:
            incumbent=T;ans=Y;bits=wire
        if T is None and Y is not None:log['relaxation_infeasible_true_witness']+=1
        if U>incumbent:
            assert slack
            heappush(queued,(-U,serial,fixed,slack));serial+=1;log['peak_open']=max(log['peak_open'],len(queued))
    attempt({})
    while queued and -queued[0][0]>incumbent:
        neg,i,fixed,slack=heappop(queued);v=max(slack,key=lambda v:(slack[v],-v))
        L=modes(P.C[v]);L=L[:1]if len(P.A[v])<=1 else L
        if calls+len(L)>max_relaxations:
            heappush(queued,(neg,i,fixed,slack));break
        for m in L:
            f=fixed.copy();f[v]=m;attempt(f)
        log['branched']+=1
    U=max(incumbent,-queued[0][0])if queued else incumbent
    assert P.evaluate(ans)[1]==bits<=B
    log.update(relaxations=calls,partition_blocks=len(A),abstract_label_cells=P.cells(A))
    return dict(lower=incumbent,upper=U,certified=U==incumbent,labels=ans,wire_bits=bits,
                partition=A,cap_bits=B,charge=charge,ledger=dict(log))
