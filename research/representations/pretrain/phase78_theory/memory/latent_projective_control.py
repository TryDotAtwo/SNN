"""One source-only variable-arity shared latent type/capture model.
A released type remains an auxiliary factor separator, preserving
correlation among actual semantic captures. No raw corpus or fit."""
from fractions import Fraction as F
from itertools import product
from hashlib import sha256
from base64 import b64encode
from time import perf_counter
from latent_symbolic_decision import Arena
from latent_symbolic_factor import Table
from latent_symbolic_filter import scalar
from latent_projective_graph import Graph,Effect
from latent_projective_filter import Filter
from latent_projective_eliminate import query_forecast
from latent_capture_factor import Work,STOP
import json,resource
N=7 # same prior capture horizon; not a family sweep
def fixture():
    A=Arena((2,)*N);W=Work();P={}
    for i in range(N):
        for z,x in product((0,1),repeat=2):
            P[i,z,x]=A.leaf(i,(F(1,2),F(2,3)if z==x else F(1,3)))
    # Private type chosen ONCE, not per capture. Each local row
    # conditional on it and globally tied operation parameter.
    f=Table((1,),(((0,),A.const(F(1,2))),((1,),A.const(F(1,2)))))
    R=Graph.create(A,{1:1},(f,),A.one,W)
    first,last=2,N+1;release=4;alias=N+2
    def provider(h,ctrl,R,selected):
        t=len(h)
        if t<N:
            y=ord('a')
            if selected is not None and selected!=y:return
            i=t;k=i+2
            T=Table((1,k),tuple(((z,x),P[i,z,x])for z,x in product((0,1),repeat=2)))
            yield Effect(y,0,T,(k,))
        elif t==N:
            y=ord('r')
            if selected is None or selected==y:
                # Release semantic type and one unused capture;
                # remaining captured values retain their correlation.
                yield Effect(y,0,scalar(A,A.one),(),(1,release),(),((alias,first),))
        elif t in(N+1,N+2):
            # First is the same physical capture through two logical
            # aliases; second different captures share hidden type.
            s=tuple(sorted((first,alias)if t==N+1 else(last,alias)))
            for y in(ord('x'),ord('y')):
                if selected is not None and selected!=y:continue
                D={x:A.one for x in product((0,1),repeat=2)if(x[0]==x[1])==(y==ord('x'))}
                yield Effect(y,0,Table.make(A,s,D))
        elif selected is None or selected==STOP:yield Effect(STOP,0,scalar(A,A.one))
    return A,Filter(A,0,R,provider,W),P,(first,last,release,alias)
def run():
    t=perf_counter();A,F0,P,(first,last,release,alias)=fixture();progress=[]
    for y in b'a'*N:
        L=F0.law();assert L[y]==A.one and F0.observe(y)==A.one
        R=F0.T[0].graph;progress.append(R.report())
    R=F0.T[0].graph;z0=R.live[1];v0=R.live[release]
    r=ord('r');assert F0.law()[r]==A.one and F0.observe(r)==A.one
    R=F0.T[0].graph;assert set(R.aux())=={z0,v0}and R.live[alias]==R.live[first]
    before=R.report();query_before=query_forecast(R,(first,last))
    # Leaf dead variable elimination can shrink actual wire. Then
    # star separator removal has exponential-in-number-of-live-slots
    # support lower and is refused BEFORE Cartesian materialization.
    leaf=F0.compact_aux(0,v0,queries=((first,last),))
    assert leaf['adopted'];R=F0.T[0].graph;assert len(R.aux())==1;z=R.aux()[0]
    star=F0.compact_aux(0,z)
    assert not star['probed']and star['replacement_row_lower']==2**(N-1)and star['replacement_wire_lower']>=star['original_wire_bytes']
    R=F0.T[0].graph;after=R.report();query_after=query_forecast(R,(first,last));w=R.wire();L=Graph.load(w);assert L.wire()==w
    # Full downstream exact symbolic marginals; no complete joint
    # state materialization. Analytical conditional-type mixture.
    T=R.event_marginal((first,last),F0.W);D=dict(T.rows);M={}
    for x,y in product((0,1),repeat=2):
        p=A.sum(A.mul(A.const(FractionHalf),A.mul(P[0,z,x],P[N-1,z,y]))for z in(0,1));M[x,y]=p
    assert D==M
    Q=R.event_marginal((first,alias),F0.W);assert tuple(x for x,p in Q.rows)==((0,0),(1,1))and all(p==A.const(FractionHalf)for x,p in Q.rows)
    # Actual proper byte law and selected semantic evidence.
    x=ord('x');assert F0.law()[x]==A.one and F0.observe(x)==A.one
    eq=A.sum(p for (a,b),p in M.items()if a==b);assert F0.law()[x]==eq and F0.observe(x)==eq
    censor=F0.Z;assert F0.law()[STOP]==censor and F0.observe(STOP)==censor
    d=(1,)*N;assert A.eval(censor,d)==F(5,9)
    result=dict(scope="SOURCE ONLY shared latent type/alias auxiliary retention",parameter_domain=A.D,full_assignments=A.suffix[0],
        prefix_progress=progress,released_before=before,retained_after=after,leaf_elimination=leaf,star_elimination=star,
        query_forecast_before=query_before,query_forecast_after=query_after,pointwise_pair_rows=len(M),aliased_diagonal_rows=len(Q.rows),
        all_biased_semantic_mass=A.eval(censor,d),graph_wire_bytes=len(w),graph_wire_sha=sha256(w).hexdigest(),graph_wire_b64=b64encode(w).decode(),
        restore=L.report(),filter=F0.report(),seconds=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(result,default=str))
FractionHalf=F(1,2)
