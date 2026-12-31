"""Source-only exact shared typed formal operation controls."""
from typed_binding_operation import *
from typed_binding_latent import *
from typed_binding_independent import fit_independent,same_law_independent
from random import Random
from math import lcm,log2
import json,resource
BASE=b'B'
def base(h,y):return F(1,2)
def bitslog(p):return log2(p.numerator)-log2(p.denominator)

def partition_controls():
    r=Random(7);n=0;pairs=0
    for _ in range(30):
        R=1+r.randrange(4);S=Schema((2,3),tuple(tuple([0,1]+[r.randrange(2)for _ in range(r.randrange(3))])for c in range(R)),(None,b'0'))
        E=tuple(sorted(set((c,tuple(r.randrange(S.sizes[t])for t in C))for c,C in enumerate(S.contexts)for k in range(4))))
        A=S.slots();Q=[Column(t,I)for t,V in A.items()for I in product(*V)];U=universal_partition(S,E);P=partition(tuple(tuple(c.at(e)for c in Q)for e in E));assert U==P
        for i,j in product(range(len(E)),repeat=2):
            C=cheapest_separating(S,E,i,j);O=[c for c in Q if c.at(E[i])!=c.at(E[j])]
            assert (C is None)==(not O)
            if O:assert len(C.wire())==min(len(c.wire())for c in O)
            pairs+=1
        n+=1
    S=Schema((2,),((0,0),)*32,(None,b'0'));E=tuple((c,x)for c in range(32)for x in product(range(2),repeat=2));U=universal_partition(S,E)
    assert len(set(U))==66 and U[0]==U[4] and U[3]==U[7]
    # Genuine set-valued conflict: all pair intersections nonempty,
    # triple is empty. This is an abstract support control, not raw
    # sample evidence for these scores.
    L=object.__new__(PointLedger);L.U=(0,1,2);L.opt=(frozenset((0,1)),frozenset((1,2)),frozenset((0,2)));assert len(L.compatible((0,0,0)))==3
    return dict(small_universal_controls=n,pair_min_fee_checks=pairs,large_contexts=32,large_column_product=2**32,large_exact_universal_fibers=66,three_way_conflict=True)

def point_extract(h):
    c=h[0]if h else 0;a,b,d=(h[-k]if len(h)>=k else 0 for k in (1,2,3));v=len(h)%3
    return (0,(a,b,d,v))if c==0 else(1,(b,v,d,a))

def full_env(S):return tuple((c,x)for c,C in enumerate(S.contexts)for x in product(*(range(S.sizes[t])for t in C)))

def point_control():
    t=perf_counter();S=Schema((2,3),((0,0,0,1),(0,1,0,0)),(None,b'\0',b'\1'));C=tuple(sorted((Column(0,(0,3)),Column(0,(1,0)))));H=Model(BASE,S,C,1,(((0,1),2),((1,0),2)),(1,1))
    def mass(w,M):
        z=F(1)
        for i,y in enumerate(w):
            u=M.call(point_extract(w[:i]));g=F(M.gate[1],sum(M.gate))if u is not None else F(0);z*=(1-g)*base(w[:i],y)+g*(u is not None and u[0]==y)
        return z
    W=tuple(bytes(v)for v in product((0,1),repeat=5));Q=tuple(mass(w,H)for w in W);assert sum(Q)==1;d=lcm(*(q.denominator for q in Q));D0=tuple(zip(W,(int(q*d)for q in Q)));L0=PointLedger(S,D0,base,point_extract,(1,1));assert L0.raw(H)==L0.oracle
    r=1
    while L0.oracle**r<=2**(8*(len(H.wire())-len(BASE))):r+=1
    D=tuple((w,n*r)for w,n in D0);L=PointLedger(S,D,base,point_extract,(1,1));M=Meter(1000000,100000);V,Q=columns(S,L.E,M);assert Q['complete']
    X,q,A=projection_search(BASE,L,V,M);assert A['complete']and q>1 and X is not None and L.raw(X)==L.oracle and len(X.wire())==len(H.wire())
    E=full_env(S);assert all(X.output(e)==H.output(e)for e in E)
    # Exact independent all-subset reference at known actual optimum:
    # any more expensive model cannot beat saturated oracle/fee.
    st=perf_counter();n=0;cap=strict_fee_cap(L.oracle,q)
    for b in range(1<<len(V)):
        J=tuple(j for j in range(len(V))if b>>j&1);C=tuple(sorted(V[j][0]for j in J))
        if len(Model(BASE,S,C,0,(),L.gate).wire())-len(BASE)>cap:continue
        P=partition(tuple(tuple(c.at(e)for c in C)for e in L.E));Y,z,_=best_rows(BASE,L,C,P,cap);assert z<=q;n+=1
    dt=perf_counter()-st
    Y,Z=max_profile_seed(BASE,L,V,M);assert Z['complete']and Y is not None and len(Y.wire())==len(X.wire())and L.raw(Y)==L.oracle
    I,v,R=fit_independent(BASE,L);assert L.raw(X)==R['raw'] and all(I.output(e)==X.output(e)for e in E)
    # Independent causal exact raw replay for selected model.
    raw=checked_prod(((mass(w,X)/F(1,2**len(w)))**n for w,n in D));assert raw==L.raw(X)
    local=Q['actual_local_product_count'];T=Meter(100000,10000);VV,G=columns(S,L.E,T,column_cap=1);_,_,F0=projection_search(BASE,L,VV,T,complete_columns=G['complete']);assert not F0['complete']and F0['upper']==L.oracle
    return dict(documents=len(W),observations=d*r,observed_histories=L.histories,environments=len(L.E),universal_fibers=len(set(L.U)),all_schema_env_equivalence=len(E),hidden_bytes=len(H.wire()),selected_bytes=len(X.wire()),columns=[(c.typ,c.selectors)for c in X.columns],selected_rows=X.rows,paid_gain_bits=bitslog(q),raw_oracle_saturated=True,code_hex=X.wire().hex(),column_generation=Q,search={k:v for k,v in A.items()if k!='upper'},independent_direct_subsets=n,direct_reference_seconds=dt,max_raw_profile_min_code=Z,independent_pointwise=dict(selected_bytes=len(I.wire()),paid_gain_bits=bitslog(v),shared_paid_advantage_bits=bitslog(q/v),same_raw=True,local_projection_solves=R['local_projection_solves'],seconds=R['seconds']),partial_column_refusal=True,seconds=perf_counter()-t)

def latent_extract(h):
    c=len(h)%2;a=h[-1]if h else 0;b=h[-2]if len(h)>=2 else 0
    return(c,(a,b)if c==0 else(b,a))

def latent_control():
    t=perf_counter();S=Schema((2,),((0,0),(0,0)),(None,)+tuple(bytes(v)for n in (1,2)for v in product((0,1),repeat=n)));H=Model(BASE,S,(Column(0,(0,1)),),1,(((1,),S.outputs.index(b'\1\0')),),(1,1))
    def mass(w,M):
        Q={b'':F(1)};g=F(M.gate[1],sum(M.gate))
        for i,y in enumerate(w):
            T=defaultdict(F);h=w[:i]
            for u,v in Q.items():
                if u:
                    if u[0]==y:T[u[1:]]+=v
                else:
                    x=M.call(latent_extract(h));a=g if x is not None else F(0);T[b'']+=v*(1-a)*base(h,y)
                    if x is not None and x[0]==y:T[x[1:]]+=v*a
            Q=T
        return sum(Q.values(),F(0))
    W=tuple(bytes(v)for v in product((0,1),repeat=4));Q=tuple(mass(w,H)for w in W);assert sum(Q)==1;d=lcm(*(p.denominator for p in Q));D0=tuple(zip(W,(int(p*d)for p in Q)));L0=renewal_ledger(S,D0,base,latent_extract,(1,1));assert L0.raw(H)==L0.oracle;r=1
    while L0.raw(H)**r<=2**(8*(len(H.wire())-len(BASE))):r+=1
    D=tuple((w,n*r)for w,n in D0);L=renewal_ledger(S,D,base,latent_extract,(1,1));M=Meter(2000000,100000);V,Q=columns(S,L.E,M);X,q,A=projection_search_latent(BASE,L,V,M)
    assert A['complete']and q>1 and X==H and L.raw(X)==L.oracle
    # Complete direct projected-table reference for all possible strict
    # improvements, actual oracle-derived fee cap after selection.
    st=perf_counter();count=0;models=0;cap=strict_fee_cap(L.oracle,q)
    for b in range(1<<len(V)):
        J=tuple(j for j in range(len(V))if b>>j&1);C=tuple(sorted(V[j][0]for j in J))
        if len(Model(BASE,S,C,0,(),L.gate).wire())-len(BASE)>cap:continue
        P=partition(tuple(tuple(c.at(e)for c in C)for e in L.E));G=groups(P);K=tuple(tuple(c.at(L.E[I[0]])for c in C)for I in G);count+=1
        for R in product(range(len(S.outputs)),repeat=len(K)):
            # Raw same for each table default. Actual minimum code.
            Y=[Model(BASE,S,C,d,tuple((k,y)for k,y in sorted(zip(K,R))if y!=d),L.gate)for d in range(len(S.outputs))]
            X0=min(Y,key=lambda x:len(x.wire()));f=len(X0.wire())-len(BASE)
            if f>cap:continue
            z=L.replay(X0)/F(1<<(8*f));assert z<=q;models+=1
    dt=perf_counter()-st
    E=full_env(S);I=same_law_independent(X,E);assert all(I.output(e)==X.output(e)for e in E)
    # All raw words generated by selected and hidden full schema
    # semantics identical, no heldout. Same-law independent fee only.
    return dict(documents=len(W),observations=d*r,environments=len(L.E),all_schema_env_equivalence=len(E),hidden_bytes=len(H.wire()),selected_bytes=len(X.wire()),columns=[(c.typ,c.selectors)for c in X.columns],selected_rows=X.rows,paid_gain_bits=bitslog(q),raw_oracle_saturated=True,code_hex=X.wire().hex(),column_generation=Q,search={k:v for k,v in A.items()if k!='upper'},named_work=M.S,direct_projection_reference=count,direct_actual_models=models,direct_reference_seconds=dt,same_law_independent_bytes=len(I.wire()),same_law_independent_not_fitted=True,seconds=perf_counter()-t)

if __name__=='__main__':
    st=perf_counter();J=dict(partitions=partition_controls(),pointwise=point_control(),latent=latent_control(),seconds=perf_counter()-st,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='source-only raw population constructed; no external corpus or labels')
    print(json.dumps(J,default=str,indent=2))
