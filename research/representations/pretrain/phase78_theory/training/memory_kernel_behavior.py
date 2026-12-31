"""Exact all-prefix law equivalence for finite MEM1 (+ finite causal base).

The supplied base must depend only on its declared finite suffix state;
arbitrary adaptive/unbounded base is outside this equivalence theorem.
Pending deterministic emission and next-memory commit are explicit.
Sparse weighted automata reachable row-span proof, no sampled test data.
"""
from reusable_memory_kernel import *
from collections import deque
from time import perf_counter

def compile(M,base,base_order,*,state_cap=None,deadline=float('inf')):
    if type(base_order)is not int or base_order<0:raise ValueError('finite base suffix contract')
    L=max([base_order]+[I.arg for I in M.instructions if I.tag==2]);Q=[];U={};E=[]
    def intern(x):
        if x not in U:
            if perf_counter()>=deadline:raise Refuse('behavior state compiler deadline')
            if state_cap is not None and len(Q)>=state_cap:raise Refuse('behavior reachable state cap')
            U[x]=len(Q);Q.append(x)
        return U[x]
    intern((b'',0,b'',0));i=0
    while i<len(Q):
        if perf_counter()>=deadline:raise Refuse('behavior compiler deadline')
        h,m,pending,nxt=Q[i];R=(defaultdict(F),defaultdict(F))
        def emit(y,z,state):
            if z:
                v=(h+bytes([y]))[-L:]if L else b'';j=intern((v,)+state);R[y][j]+=z
        if pending:
            y=pending[0];r=pending[1:];emit(y,F(1),(0,r,nxt)if r else(nxt,b'',0))
        else:
            u,n=M.call(h,m);a=M.g if u is not None else F(0);B=tuple(F(base(h,y))for y in(0,1))
            if sum(B)!=1 or min(B)<=0:raise ValueError('positive finite base')
            for y,z in enumerate(B):emit(y,(1-a)*z,(m,b'',0))
            if u is not None:
                r=u[1:];emit(u[0],a,(0,r,n)if r else(n,b'',0))
        if sum(sum(V.values())for V in R)!=1:raise AssertionError('proper transition rows')
        E.append(tuple(dict(V)for V in R));i+=1
    return tuple(E),dict(states=len(Q),history_bound=L,edges=sum(len(V)for R in E for V in R))

def prefix(E,w):
    V={0:F(1)}
    for y in w:
        Q=defaultdict(F)
        for i,z in V.items():
            for j,p in E[i][y].items():Q[j]+=z*p
        V=Q
    return sum(V.values(),F(0))

def equivalence(A,B,*,basis_cap=None,work_cap=None,record_cap=None,deadline=float('inf')):
    """Exact finite weighted realisation equivalence, sparse rational
    reachable row span. Any witness is shortest raw symbol length.
    On resource refusal, unknown (not equivalent or inequivalent).
    """
    st=perf_counter();n=len(A);N=n+len(B);D={};Q=deque([(b'',{0:F(1),n:F(-1)})]);work=0;generated=0;records=0;reason=None
    def charge(k):
        nonlocal work
        if perf_counter()>=deadline:raise Refuse('behavior span deadline')
        if work_cap is not None and work+k>work_cap:raise Refuse('behavior named arithmetic cap')
        work+=k
    def cap(k):
        if record_cap is not None and k>record_cap:raise Refuse('behavior named sparse records')
    try:
        while Q:
            w,v=Q.popleft();records-=len(v);generated+=1;charge(len(v))
            if sum(v.values()):
                # Independent weighted automata re-evaluation.
                p=prefix(A,w);q=prefix(B,w)
                if p==q:raise AssertionError('raw distinguishing witness')
                return False,w,dict(basis=len(D),dimension=N,generated=generated,work=work,probabilities=(p,q),seconds=perf_counter()-st)
            r=v.copy()
            for j,V in sorted(D.items()):
                z=r.get(j,0)
                if not z:continue
                charge(len(V))
                for i,p in V.items():
                    q=r.get(i,0)-z*p
                    if q:r[i]=q
                    else:r.pop(i,None)
            if not r:continue
            if basis_cap is not None and len(D)>=basis_cap:raise Refuse('behavior basis cap')
            j=min(r);z=r[j];charge(len(r));cap(records+len(r));D[j]={i:p/z for i,p in r.items()};records+=len(r)
            for y in(0,1):
                T=defaultdict(F)
                for i,z in v.items():
                    E=A[i][y]if i<n else B[i-n][y];charge(len(E))
                    for j,p in E.items():T[j+(n if i>=n else 0)]+=z*p
                T={i:p for i,p in T.items()if p};cap(records+len(T));records+=len(T);Q.append((w+bytes([y]),T))
        return True,None,dict(basis=len(D),dimension=N,generated=generated,work=work,seconds=perf_counter()-st)
    except Refuse as e:reason=str(e)
    return None,None,dict(basis=len(D),dimension=N,generated=generated,work=work,reason=reason,seconds=perf_counter()-st)
