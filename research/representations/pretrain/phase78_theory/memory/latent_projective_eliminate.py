"""Exact semantic-dead auxiliary retention versus explicit local
variable elimination. Certified lower for no storage improvement in
the declared one-factor replacement representation, not all codecs."""
from collections import Counter
from math import prod
from latent_projective_graph import Graph,Component,table_wire,normalized_group
from latent_symbolic_filter import contract,rename
from latent_capture_factor import Work,make_plan,cap
from stack_condition_core import uv,Refused
def star_support_lower(R,v,F):
    """At one actual positive parameter assignment, disjoint
    neighbor scopes conditional on v yield Cartesian support lower.
    No enumeration of Cartesian neighbor combinations."""
    A=R.A;S=set()
    for f in F:
        s=set(f.scope)-{v}
        if S&s:return 0,dict(star=False,assignment=None,rows_scanned=0)
        S|=s
    d=A.witness(R.Z,A.zero)
    if d is None:return 0,dict(star=True,assignment=None,rows_scanned=0)
    C={};D=[];n=0
    for f in F:
        k=f.scope.index(v);Q=Counter()
        for x,p in f.rows:
            n+=1
            if A.eval(p,d,C)>0:Q[x[k]]+=1
        D.append(Q)
    V=set.intersection(*(set(q)for q in D))
    if not V:raise RuntimeError("positive term/no incident support")
    L=max(prod(q[x]for q in D)for x in V)
    return L,dict(star=True,assignment=d,rows_scanned=n,conditional_values=len(V))
def replacement_lower(R,c,v,I,S,L):
    """All unaffected factor/node roots and unchanged component
    normalizer functions mandatory; anticipated dense renumber.
    Additional replacement nodes can only increase sorted arena
    indices. Each row at least one value varint per neighbor and
    one root varint. Full current LSG1 scope."""
    A=R.A;M={x:i+1 for i,x in enumerate(y for y in R.scope if y!=v)}
    roots=[R.W,R.Z]+[q.norm for q in R.C]
    for q in R.C:
        for f in q.factors:
            if q is c and f in I:continue
            roots.extend(i for x,i in f.rows)
    b,at,n=A.arena_wire(roots)
    z=4+len(b)+len(uv(at[R.W]))+len(uv(at[R.Z]))+len(uv(len(R.live)))+sum(len(uv(k))+len(uv(M[p]))for k,p in R.live.items())+len(uv(len(R.C)))
    for q in R.C:
        F=tuple(f for f in q.factors if not(q is c and f in I))
        z+=len(uv(at[q.norm]))+len(uv(len(F)+int(q is c)))+sum(len(table_wire(f,at,M))for f in F)
    z+=len(uv(len(S)))+sum(len(uv(M[p]))for p in S)+len(uv(L))+L*(len(S)+1)
    return z
def query_forecast(R,names):
    """Named matching-pair upper of actual local read contraction
    (not wall/physical limb guarantee). Aliased reads dedup."""
    V={R.live[v]for v in names};out=[];cost=peak=0
    for c in R.C:
        s=V&set(c.scope)
        if not s:continue
        D={}
        for f in c.factors:
            for j,v in enumerate(f.scope):D.setdefault(v,set()).update(x[j]for x,p in f.rows)
        dom={v:len(x)for v,x in D.items()};m=tuple(sorted(s))
        P=make_plan(c.factors,m,dom,False);Q=make_plan(c.factors,m,dom,True)
        J=min((P,Q),key=lambda p:(p['pair_upper'],p['peak_upper']));cost+=J['pair_upper'];peak=max(peak,J['peak_upper'])
        out.append(prod(dom[v]for v in m))
    # Conservative combine all read component marginals (disjoint).
    r=1
    for n in out:cost+=r*n;r*=n;peak=max(peak,r)
    return dict(pair_upper=cost,peak_records_upper=peak)
def eliminate_aux(R,v,W,*,max_wire=None,queries=(),max_query_pairs=None,query_first=False,probe=True):
    """Exact local explicit elimination candidate. Storage-only
    lower gate, or actual named future query contract. No arbitrary
    tradeoff weights; full proof/candidate work separately charged.
    """
    cap(max_wire);cap(max_query_pairs)
    if v not in R.aux():raise ValueError("not semantic-dead auxiliary")
    Q=tuple(tuple(x)for x in queries);c=next(c for c in R.C if v in c.scope)
    I=tuple(f for f in c.factors if v in f.scope);S=tuple(sorted(set().union(*(set(f.scope)for f in I))-{v}))
    if not S:raise RuntimeError("connected live comp has auxiliary neighbor")
    old=len(R.wire());before=tuple(query_forecast(R,x)for x in Q);bq=sum(x['pair_upper']for x in before)
    L,proof=star_support_lower(R,v,I);lower=replacement_lower(R,c,v,I,S,L);out=dict(original_wire_bytes=old,replacement_row_lower=L,replacement_wire_lower=lower,support_proof=proof,
        query_pairs_upper_before=bq,adopted=False,probed=False,reason=None)
    # A storage lower is NOT proof of no query-work improvement.
    if not query_first and max_query_pairs is None and(lower>old or lower==old and not Q):
        out['reason']="explicit replacement cannot improve this wire";return R,out
    if max_wire is not None and lower>max_wire:
        out['reason']="explicit replacement cannot meet wire contract";return R,out
    if not probe:
        out['reason']="no elimination probe budget";return R,out
    out['probed']=True
    try:
        A=R.A;G=contract(A,I,S,W);Fs=tuple(f for f in c.factors if v not in f.scope)+(G,)
        # Marginalization preserves exact ENTIRE component normalizer.
        # One replacement factor over all neighbors preserves
        # structural connectivity; no recomputation of N.
        T=Graph(A,R.live,R.W,tuple(Component(Fs,c.norm)if z is c else z for z in R.C)).canonical()
        if T.Z!=R.Z:raise RuntimeError("unchanged event mass")
        if len(G.rows)<L:raise RuntimeError("certified support lower")
        new=len(T.wire());after=tuple(query_forecast(T,x)for x in Q);aq=sum(x['pair_upper']for x in after)
        admissible=(max_wire is None or new<=max_wire)and(max_query_pairs is None or aq<=max_query_pairs)
        oldok=(max_wire is None or old<=max_wire)and(max_query_pairs is None or bq<=max_query_pairs)
        better=(aq,new)<(bq,old)if query_first else(new,aq)<(old,bq)
        adopt=admissible and(not oldok or better)
        out.update(candidate_wire_bytes=new,candidate_rows=len(G.rows),query_pairs_upper_after=aq,adopted=adopt,
            reason="actual candidate selected"if adopt else"exact candidate not better/admissible")
        return(T if adopt else R),out
    except Refused as e:out['reason']=str(e);return R,out
