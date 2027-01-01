"""Local JBM1 exact transient exchangeability elimination.
The physical map redraws at each declared frame; bucket/answer rows
remain shared across frames. No persistent raw key rows are created.
Count identical full donor/inverse incidence within actual prior
bucket. Multinomial factor conditional on shared eta, not a plug-in
mean. Positive global polynomial then uses existing exact Bank.
"""
from fractions import Fraction as F
from collections import defaultdict
from bayesian_marked_forest import ONE,ZERO,Refused,guard,add,mul,div,pair,pbytes
from bayesian_map_head import Pending
from jbm_exchangeability_geometry import _profiles,constant_kind
from jbm_exchangeable_state import histograms,_multi,_iv,_ib,_scalar

def _table_put(T,key,w,L):
    if not w:return 0
    a=T.get(key)
    if a is not None:
        z=a+w;guard(L,z);n=pbytes((z,z))-pbytes((a,a))
        if n>0:L.take(n)
        try:T[key]=z
        except BaseException:
            if n>0:L.release(n)
            raise
        if n<0:L.release(-n)
        return n
    n=4+sum(1+(x.bit_length()+7)//8 for x in key)+pbytes((w,w))
    L.take(n)
    try:T[key]=w
    except BaseException:L.release(n);raise
    return n

def _coefficient(M,h,L):
    n=_multi(L,h)
    if M.buckets:return F(n)
    d=1
    for _ in range(sum(h)):d=_iv(L,d,M.K)
    a=F(n,d);guard(L,a);return a

def _frame_table(M,G,W,k,m,L):
    """Positive occupancy convolution over actual incidence vectors.
    Coordinates: per-class per-role N/H plus per-class bucket counts.
    Coefficients are exact multinomial multiplicities, or uniform mass
    if no shared bucket. Equal aggregate count tensors are combined.
    No global posterior Cartesian product, no prior-history replay.
    """
    K=M.K;d=k*m;z=K*(d+len(W));T={};held=_table_put(T,(0,)*z,F(1),L);peak=1
    try:
        for (bucket,v),n in sorted(G.items(),key=lambda a:(a[0][0]is not None,a[0][0]or b'',a[0][1])):
            j=None if bucket is None else W[bucket];Q={};qh=0
            try:
                # Actual histogram support; evaluate each local
                # block allocation once then combine all prefix states.
                for h in histograms(n,(n,)*K,L):
                    c=_coefficient(M,h,L)
                    for a,w in T.items():
                        L.charge(z);r=list(a)
                        for i,x in enumerate(h):
                            if not x:continue
                            at=i*d
                            for e,b in enumerate(v):
                                if b:r[at+e]=_ib(L,r[at+e]+_iv(L,x,b))
                            if j is not None:
                                at=K*d+i*len(W)+j;r[at]=_ib(L,r[at]+x)
                        b=w*c;guard(L,b);qh+=_table_put(Q,tuple(r),b,L)
            except BaseException:L.release(qh);raise
            L.release(held);T=Q;held=qh;peak=max(peak,len(T))
        return T,held,peak
    except BaseException:L.release(held);raise

def _products(a,K,k,m,L):
    def product(v):
        z=1
        for x in v:z=_iv(L,z,x)
        return z
    N=[];H=[];d=k*m
    for i in range(K):
        r=a[i*d:(i+1)*d]
        n=product(r[j*k]for j in range(m))
        h=_ib(L,sum(product(r[j*k+e]for j in range(m))for e in range(1,k)))
        if h>n:raise ValueError("actual disjoint inverse count certificate")
        N.append(n);H.append(h)
    return _ib(L,sum(N)),tuple(H)

def local_roots(M,D,G,W,rows,k,m,*,owner_certified=False):
    """Pure positive local occupancy roots in actual shared bucket rows.
    G maps (actual bucket or None, complete flattened role N/H profile)
    to number of distinct physical keys. W maps bucket bytes->index;
    rows same ordered actual registered global Dir rows. Returns empty
    indicator mass, per-class rendered target mass, named geometry.
    No State epoch, suffix cut, or posterior mutation.
    """
    if not owner_certified or not M.local or D.parameter_token!=M.binding()or D.templates!=M.templates()or type(k)is not int or k<1 or type(m)is not int or m<2 or len(W)!=len(rows)or set(W.values())!=set(range(len(rows)))or any(type(r)is not int or not 0<=r<len(D.rows)for r in rows)or any(D.rows[rows[j]]!=(1,b)for b,j in W.items()):
        raise ValueError("actual full local prior geometry and same registered bucket rows")
    L=D.L;B=tuple(rows);held=0
    def constant(x):return D.constant(_scalar(x,L))
    if any(type(n)is not int or n<=0 or len(v)!=k*m or any(type(x)is not int or x<0 for x in v)or any(v[i*k+j]>v[i*k]for i in range(m)for j in range(1,k))or (b is None)!= (not M.buckets)or b is not None and b not in W for (b,v),n in G.items()):
        raise ValueError("actual distinct local incidence block counts")
    T,held,peak=_frame_table(M,G,W,k,m,L)
    try:
        K=M.K;z=K*k*m;empty=D.zero;H=[D.zero]*K
        Z={};zh=0
        try:
            for q,w in T.items():
                d,h=_products(q,K,k,m,L);e=q[z:]
                if not d:zh+=_table_put(Z,e+(0,),w,L)
                else:
                    for j,c in enumerate(h):
                        if c:
                            v=w*F(c,d);guard(L,v);zh+=_table_put(Z,e+(j+1,),v,L)
            if not B and any(Z.get((j+1,),F(0))!=Z.get((1,),F(0))for j in range(K)):
                raise ArithmeticError("actual symmetric independent local class masses")
            for key,w in Z.items():
                c=key[-1];q=key[:-1];v=D.constant((w,w))
                if B:
                    e=tuple((r,tuple(q[i*len(B)+j]for i in range(K)))for j,r in enumerate(rows))
                    v=D.mul(v,D.monomial(e))
                if c==0:empty=D.add(empty,v)
                else:H[c-1]=D.add(H[c-1],v)
            return empty,tuple(H),dict(peak_occupancy=peak,final_occupancy=len(T),global_terms=len(Z))
        finally:L.release(zh)
    finally:L.release(held)

def prepare(S,f,scope,*,owner_certified=False):
    """Same Pending ABI as bayesian_map_head.prepare. Exact local
    marginal on full legal stopped query, no hidden key rows retained.
    Old/general direct local projection is semantic fallback if resource
    selector judges it cheaper. Owner supplies current causal chart and
    actual distinct reset scope; no future-dependent grouping.
    """
    M=S.M;D=S.D;L=S.L
    if not owner_certified or not M.local or type(scope)is not bytes:raise ValueError("actual complete local source chart and independent scope")
    p=pair(f.current,L);o=pair(f.old,L);a=M.rate
    if not 0<p[0]<=p[1]<=1 or not 0<o[0]<=o[1]<=1:raise ValueError("actual old/current stopped query")
    def constant(x):return D.constant(_scalar(x,L))
    # Parameter-free no-hit/empty factors. Current latent keys never
    # become observable; integrating their conditional births is 1.
    kind=constant_kind(f,M,L);S.bound={};S.birth=D.one
    if kind is not None:
        S.node_cut=D.snapshot();S.row_cut=len(D.rows);S.serial+=1
        old=constant(1-a)
        if kind==0:old=D.add(old,D.constant(mul((a,a),div(o,p,L),L)))
        return Pending(S,S.B.epoch,D.revision,S.serial,old,old,(),frozenset())
    m=len(f.roles);k=f.k;n=sum(map(len,f.roles))
    scratch=(8+4*m*k)*n+sum(len(c[1])for R in f.roles for c in R);L.take(scratch)
    try:
        G=defaultdict(int);B=set();P=_profiles(f,L)
        for c,v in P.items():
            if c[0]not in M.P.groups:raise ValueError("actual same typed raw feature group")
            b=M.bucket(c,L);G[b,v]+=1
            if b is not None:B.add(b)
        B=tuple(sorted(B));W={b:i for i,b in enumerate(B)}
        rows=tuple(D.row(1,b)for b in B)
        # New global prior rows are registered before temporary suffix.
        S.row_cut=len(D.rows);S.node_cut=D.snapshot();S.serial+=1
        empty,H,_=local_roots(M,D,G,W,rows,k,m,owner_certified=True)
        old=D.add(constant(1-a),D.mul(empty,D.constant(mul((a,a),div(o,p,L),L))))
        g=D.constant(div((a,a),p,L))
        C=tuple((j,D.mul(v,g))for j,v in enumerate(H)if v!=D.zero)
        x=old
        for _,v in C:x=D.add(x,v)
        return Pending(S,S.B.epoch,D.revision,S.serial,x,old,C,frozenset())
    finally:L.release(scratch)
