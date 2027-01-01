"""Exact local anonymous-label quotient for persistent latent bindings.

Only an actual label-renaming invariant observer may use this route.
Global identity variables remain in the positive circuit: a local
partition is NOT a fresh draw, independent posterior or global label
gauge choice. This applies to actual equality-only DCL Boolean/count
responses. Projected raw outputs or label-sensitive operations require
their owner exact direct semantics.
"""
from collections import defaultdict
from math import comb
from latent_identity_registry import IDENTITY,_identity
from bayesian_marked_forest import Refused,u

def _mask_cells(m):return 2+(m.bit_length()+7)//8
def _pow2_cap(n,cap):return cap if n>=cap.bit_length()else min(cap,1<<n)
def _route(K,b,work):
    # Conservative actual-domain work forecasts, saturated at available
    # work+1. Sparse execution can still fit even when both forecasts
    # exceed it. No hypothesis rejection from these cost estimates.
    cap=work+1
    a=min(cap,K*max(1,b)*_pow2_cap(b,cap))
    t=0
    for j in range(min(K,b)+1):
        t+=comb(K,j)
        if t>=cap:break
    z=min(cap,max(1,K)*t)
    return "labels"if a<=z else "blocks"

def partition_indicator(D,blocks):
    """Positive polynomial equal to 1 iff actual key labels induce these
    blocks (within independent declared carrier). Sum injective block
    assignments. The permanent contraction chooses the smaller named
    work forecast, exact sparse DP, no factorial label enumeration.
    """
    B=tuple(tuple(x)for x in blocks);L=D.L
    R=tuple(r for b in B for r in b)
    if any(not b for b in B)or len(set(R))!=len(R):raise ValueError("actual nonempty disjoint identity blocks")
    for r in R:_identity(D,r)
    if not B:return D.one
    names={D.templates[D.rows[r][0]].identity for r in R}
    if len(names)!=1:raise ValueError("one actual semantic carrier per partition")
    held=3+sum(len(D.active[r])+2 for r in R);L.take(held)
    P={};pheld=0
    def put(X,m,v):
        if v==D.zero:return 0
        if m in X:X[m]=D.add(X[m],v);return 0
        n=_mask_cells(m);L.take(n)
        try:X[m]=v
        except BaseException:L.release(n);raise
        return n
    try:
        F=[];U=set()
        for b in B:
            S=set(D.active[b[0]])
            for r in b[1:]:S.intersection_update(D.active[r]);L.charge(len(D.active[r]))
            if not S:return D.zero
            n=2+2*len(S);L.take(n);held+=n
            F.append({j:D.product(D.var(r,D.index[r][j])for r in b)for j in sorted(S)})
            U.update(S)
        U=tuple(sorted(U));K=len(U);b=len(B)
        if b>K:return D.zero
        route=_route(K,b,max(0,L.work-L.used))
        pheld=put(P,0,D.one)
        if route=="labels":
            # Process each label once, choose at most one unfilled block
            # or skip. Every injection has exactly one such path.
            for j in U:
                Q={};qheld=0
                try:
                    for m,v in P.items():
                        L.charge();qheld+=put(Q,m,v)
                        for i,f in enumerate(F):
                            L.charge()
                            if not(m>>i&1)and j in f:
                                qheld+=put(Q,m|(1<<i),D.mul(v,f[j]))
                except BaseException:L.release(qheld);raise
                L.release(pheld);P=Q;pheld=qheld
            return P.get((1<<b)-1,D.zero)
        # Process one block at a time, choose an unused label.
        J={j:i for i,j in enumerate(U)}
        for f in F:
            Q={};qheld=0
            try:
                for m,v in P.items():
                    for j,w in f.items():
                        L.charge();i=J[j]
                        if not m>>i&1:qheld+=put(Q,m|(1<<i),D.mul(v,w))
            except BaseException:L.release(qheld);raise
            L.release(pheld);P=Q;pheld=qheld
            if not P:return D.zero
        z=D.zero
        for v in P.values():z=D.add(z,v)
        return z
    finally:L.release(held+pheld)

def partitions(D,rows):
    """Restricted-growth partitions of actual local keys. No fixed
    depth, labels or unused dummy entities. A common-label support
    check prunes impossible blocks; actual injection DP rejects the
    remaining Hall conflicts. Streaming DFS, not a materialized list.
    Returns canonical class-ID mapping and actual indicator root.
    """
    R=tuple(rows);L=D.L;n=len(R)
    if len(set(R))!=n:raise ValueError("unique actual local identity rows")
    if not n:
        yield (),D.one;return
    for r in R:_identity(D,r)
    if len({D.templates[D.rows[r][0]].identity for r in R})!=1:raise ValueError("one actual semantic carrier per partition")
    # Every support stored at a level is a subset of a real row support;
    # keep old support references only along actual DFS path.
    held=6*n+sum(2*len(D.active[r])for r in R);L.take(held)
    try:
        A=[frozenset(D.active[r])for r in R];K=len(set().union(*A))
        B=[];S=[];choice=[0]*n;hist=[];i=0
        while i>=0:
            L.charge()
            if i==n:
                f=partition_indicator(D,B)
                if f!=D.zero:yield tuple((r,j)for j,b in enumerate(B)for r in b),f
            elif choice[i]<=len(B):
                j=choice[i];choice[i]+=1
                if j==len(B):
                    if j>=K:continue
                    B.append([R[i]]);S.append(A[i]);hist.append((j,None))
                else:
                    t=S[j]&A[i];L.charge(min(len(S[j]),len(A[i])))
                    if not t:continue
                    hist.append((j,S[j]));S[j]=t;B[j].append(R[i])
                i+=1
                if i<n:choice[i]=0
                continue
            i-=1
            if i>=0:
                j,t=hist.pop()
                if t is None:B.pop();S.pop()
                else:B[j].pop();S[j]=t
    finally:L.release(held)

def product_partitions(D,groups):
    """Streaming Cartesian product of local semantic partitions,
    retaining only current iterator stack (actual global variable IDs).
    """
    G=tuple(groups);L=D.L
    if not G:
        yield {},D.one;return
    held=4*len(G)+2*sum(map(len,G));L.take(held)
    I=[];X=[]
    try:
        I.append(iter(partitions(D,G[0])))
        while I:
            try:v=next(I[-1])
            except StopIteration:
                I.pop()
                if X:X.pop()
                continue
            if len(I)==len(G):
                Y=X+[v];H={}
                for x,_ in Y:H.update(x)
                yield H,D.product(q for _,q in Y)
            else:X.append(v);I.append(iter(partitions(D,G[len(I)])))
    finally:
        for i in I:i.close()
        L.release(held)

def dcl_response(D,M,C,Q,provider,*,owner_certified=False):
    """Actual pure resolved GroundClause/Goal bundle -> positive response
    factor per Boolean/count signature. Owner's decoded provider maps
    semantic (sort, raw bytes) to (template ID, canonical typed key)
    or None for fixed raw value. The actual candidate treats raw and
    latent names as DISJOINT value categories; anchored cross-category
    equality needs owner explicit direct semantics. Calls only AFTER raw binding effects,
    never changing span addresses, parser or source/query probability.
    The model MUST ensure this transform is the actual intended semantic
    law and complete observer/head is label-renaming invariant.
    """
    if not owner_certified or any(x.mode not in (0,1)for x in M.queries):
        raise ValueError("actual complete Boolean/count renaming-invariant observer certificate")
    from dynamic_clause_memory import GroundAtom,GroundClause,GroundGoal
    C=tuple(C);Q=tuple(Q);L=D.L;V={};G={};held=0
    def key(s,w):
        nonlocal held
        k=(s,w)
        if k in V:return
        x=provider(s,w)
        r=None
        if x is not None:
            t,v=x;r=D.row(t,v);_identity(D,r)
            T=D.templates[t].identity
            if T not in G:
                n=2+len(T);L.take(n);held+=n;G[T]=set()
            if r not in G[T]:
                L.take(1);held+=1;G[T].add(r)
        n=3+len(w);L.take(n);held+=n;V[k]=r
    def atom(a):
        s,w,S=a.key;key(s,w)
        for t,x in zip(S,a.args):
            if type(x)is bytes:key(t,x)
    try:
        for c in C:
            for a in (c.head,)+c.body:atom(a)
        for q in Q:
            for a in q.body:atom(a)
        if not G:return ((M.observe_instantiated(C,Q,L),D.one),)
        T=tuple(sorted(G));I={k:i for i,k in enumerate(T)}
        G=tuple(tuple(sorted(G[k]))for k in T)
        def value(s,w,H):
            r=V[s,w]
            if r is None:return b'\0'+w
            x=D.templates[D.rows[r][0]].identity
            return b'\1'+u(I[x])+u(H[r])
        def repl(a,H):
            s,w,S=a.key
            return GroundAtom((s,value(s,w,H),S),tuple(value(t,x,H)if type(x)is bytes else x for t,x in zip(S,a.args)))
        Z={}
        for H,f in product_partitions(D,G):
            # All local anonymous classes use disjoint canonical byte
            # encoding, fixed raw symbols separate; no accidental alias.
            c=tuple(GroundClause(repl(x.head,H),tuple(repl(a,H)for a in x.body))for x in C)
            q=tuple(GroundGoal(x.group,tuple(repl(a,H)for a in x.body),x.project)for x in Q)
            n=sum(x.cells for x in c)+sum(x.cells for x in q);L.take(n)
            try:z=M.observe_instantiated(c,q,L)
            finally:L.release(n)
            if z not in Z:
                n=2+sum(1+len(x)for x in z);L.take(n);held+=n;Z[z]=f
            else:Z[z]=D.add(Z[z],f)
        if not Z:raise ArithmeticError("complete actual identity assignments have no response")
        return tuple(sorted(Z.items()))
    finally:L.release(held)
