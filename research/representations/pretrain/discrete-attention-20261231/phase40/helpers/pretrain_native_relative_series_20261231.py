"""Exact positive rational-series realization/decomposition for all
polynomial-growth nonnegative integer observable kernels.
Term (q,k,a,periods,c) = c z^a / product(1−z^period).
No fixed mask family; graph and factor encodings interchangeable.
"""
from collections import defaultdict,Counter
from time import perf_counter
import pretrain_native_relative_kernel_20261231 as C
import pretrain_native_fresh_lexical_20261231 as L

def canonical(terms,K,Q):
    D=defaultdict(int)
    for q,k,a,p,c in terms:
        p=tuple(sorted(p))
        if type(q) is not int or not 0<=q<Q or type(k) is not int or not 0<=k<K or type(a) is not int or a<0 or type(c) is not int or c<=0 or any(type(x) is not int or x<=0 for x in p):raise ValueError('positive rational series term')
        D[q,k,a,p]+=c
    return tuple((*key,c) for key,c in sorted(D.items()))

def compile_series(terms,K,Q,prior,max_states=None,max_edges=None):
    """Compact realization of EACH delayed product even when a=0 and
    many periods. Choose first positive factor at insertion; each
    selected cycle completes ≥one full-period cost including outgoing
    edge and exits to any later factor (zero-factor skip) or terminal.
    All-zero repetition chooses terminal immediately. One path per
    repetition tuple, no epsilon transitions.
    """
    T=canonical(terms,K,Q);n=0;e=0
    for q,k,a,p,c in T:
        n+=1+a+sum(p);r=len(p);e+=sum(p)+r*(r+1)//2+(a+r if a else 0)
    if max_states is not None and n>max_states or max_edges is not None and e>max_edges:raise L.Limit('series graph cap')
    P=[];U=[[] for _ in range(K)];R=[[] for _ in range(Q)]
    def node():
        i=len(P);P.append([]);return i
    for q,k,a,p,c in T:
        Z=node();cyc=[]
        for l in p:
            V=tuple(node() for _ in range(l));cyc.append(V)
            for i,j in zip(V,V[1:]+V[:1]):P[i].append((j,1))
        E=[V[0] for V in cyc]+[Z]
        for i,V in enumerate(cyc):
            for j in E[i+1:]:P[V[-1]].append((j,1))
        if a:
            A=tuple(node() for _ in range(a));U[k].append((A[0],1))
            for i,j in zip(A,A[1:]):P[i].append((j,1))
            for j in E:P[A[-1]].append((j,1))
        else:U[k].extend((j,1) for j in E)
        R[q].append((Z,c))
    M=C.Model(tuple(map(tuple,P)),tuple(map(tuple,U)),tuple(map(tuple,R)),tuple(prior))
    assert M.n==n and sum(map(len,M.P))==e
    return M,dict(states=n,edges=e,terms=len(T),series=T)

def decompose(M,max_term_records=None,max_term_products=None):
    """Exact positive series via SCC condensation routes. Potentially
    exponential term support; explicit resource cap or retain graph.
    Inputs/outputs arbitrary shared finite dictionaries.
    """
    t=perf_counter();M,S=C.trim(M);G=C.Growth(M)
    if not G.polynomial:raise ValueError('observable exponential integer graph')
    out=defaultdict(int);records=ops=peak=0
    def add(D,key,x):
        nonlocal records,peak
        if key not in D:
            if max_term_records is not None and records>=max_term_records:raise L.Limit('series term records')
            records+=1;peak=max(peak,records)
        D[key]+=x
    def times():
        nonlocal ops
        if max_term_products is not None and ops>=max_term_products:raise L.Limit('series term products')
        ops+=1
    for k,u in enumerate(M.U):
        V=[defaultdict(int) for _ in range(M.n)]
        for i,w in u:add(V[i],(0,()),w)
        for g,Q in enumerate(G.cycle_order):
            if G.unit[g]:
                l=len(Q);B=[V[i] for i in Q]
                # Snapshot all entering paths, then close cycle exactly.
                for i in Q:V[i]=defaultdict(int)
                for a,D in enumerate(B):
                    for (d,p),c in D.items():
                        q=tuple(sorted(p+(l,)))
                        for b,j in enumerate(Q):
                            times();add(V[j],(d+(b-a)%l,q),c)
                records-=sum(map(len,B))
            for i in Q:
                for j,w in M.P[i]:
                    if G.where[j]==g:continue
                    for (a,p),c in V[i].items():times();add(V[j],(a+1,p),c*w)
        for q,r in enumerate(M.R):
            for i,w in r:
                for (a,p),c in V[i].items():times();add(out,(q,k,a,p),c*w)
        records-=sum(map(len,V))
    T=tuple((*key,c) for key,c in sorted(out.items()) if c)
    return T,dict(terms=len(T),peak_term_records=peak,term_products=ops,seconds=perf_counter()-t)

def series_wire(terms,K,Q,prior):
    """Portable positive factor expression; actual decoder instantiates
    declared finite integer operator. Materialization price not free."""
    T=canonical(terms,K,Q);A=len(prior[0]);out=bytearray(b'RPF1'+b''.join(C.uint(x) for x in (K,Q,A,len(T))))
    for q,k,a,p,c in T:
        out+=b''.join(C.uint(x) for x in (q,k,a,c,len(p),*p))
    for r in prior:
        out+=b''.join(C.uint(x) for x in r)
    return bytes(out)
def read_series(w,max_states=None,max_edges=None):
    r=C.Reader(w)
    if r.get(4)!=b'RPF1':raise ValueError('series wire')
    K,Q,A,n=(r.u() for _ in range(4));T=[]
    for i in range(n):
        q,k,a,c,m=(r.u() for _ in range(5));T.append((q,k,a,tuple(r.u() for _ in range(m)),c))
    P=tuple(tuple(r.u() for _ in range(A)) for _ in range(Q))
    if r.i!=len(w) or tuple(T)!=canonical(T,K,Q) or series_wire(T,K,Q,P)!=w:raise ValueError('noncanonical series')
    return compile_series(T,K,Q,P,max_states,max_edges)[0]

def equal(A,B,K,Q,max_poly_records=None,max_poly_ops=None):
    """All-lag exact equality of positive rational kernel expressions.
    Clear common product denominator (may exceed minimal LCM) with
    sparse signed integer polynomial, no finite lag extrapolation."""
    A=canonical(A,K,Q);B=canonical(B,K,Q);groups=defaultdict(list)
    for v,sgn in ((A,1),(B,-1)):
        for q,k,a,p,c in v:groups[q,k].append((a,p,sgn*c))
    ops=peak=0
    for pair,V in groups.items():
        D=Counter()
        for a,p,c in V:
            for x,n in Counter(p).items():D[x]=max(D[x],n)
        Z=defaultdict(int)
        for a,p,c in V:
            T={a:c};diff=D-Counter(p)
            for l,n in sorted(diff.items()):
                for _ in range(n):
                    if max_poly_ops is not None and ops+len(T)>max_poly_ops:raise L.Limit('series equality work cap')
                    U=dict(T)
                    for j,w in T.items():U[j+l]=U.get(j+l,0)-w;ops+=1
                    T={j:w for j,w in U.items() if w}
                    if max_poly_records is not None and len(T)+len(Z)>max_poly_records:raise L.Limit('series equality records')
                    peak=max(peak,len(T)+len(Z))
            for j,w in T.items():
                Z[j]+=w
                if not Z[j]:del Z[j]
            if max_poly_records is not None and len(Z)>max_poly_records:raise L.Limit('series equality records')
        if Z:return dict(equal=False,witness_pair=pair,numerator=dict(Z),poly_ops=ops,peak_records=peak)
    return dict(equal=True,poly_ops=ops,peak_records=peak)
