"""Exact canonical nonadditive-code optimizer with hard byte budget.
Positive-support restrictions only on positive search; zero optimum
requires original-domain code feasibility, never a locally cheap fake."""
from itertools import product
from math import prod
from time import perf_counter
from fractions import Fraction as F
from latent_capture_factor import cap,Refused
from latent_independence_compare import Compare
from parameter_map_ve import Score,inspect,replay
from lazy_projective_support import Care
from global_row_code import Book,Policy,offered_modes,read
from global_code_frontier import Prep,mode_solve
def score_value(powers,fee,d):return Score(tuple(powers),fee,tuple(enumerate(d)))
def choose(a,b,C):
    if b is None:return a
    if a is None:return b
    if a['positive']!=b['positive']:return a if a['positive']else b
    if a['positive']:
        p=score_value(a['powers'],a['fee_bytes'],a['assignment']);q=score_value(b['powers'],b['fee_bytes'],b['assignment']);z=C.compare(p.objective(),q.objective())
        if z:return a if z>0 else b
    return a if(a['fee_bytes'],a['assignment'])<(b['fee_bytes'],b['assignment'])else b
def candidate(B,d,powers,positive,budget):
    w=B.wire(d)
    if budget is not None and len(w)>budget:return None
    return dict(assignment=tuple(d),powers=tuple(powers),positive=bool(positive),fee_bytes=len(w),wire=w)
def enumerate_exact(A,R,B,D,budget,max_enum,C):
    n=prod(map(len,D));cap(max_enum);t=perf_counter()
    if max_enum is not None and n>max_enum:return dict(certified=False,best=None,visited=0,reason="original assignment cap",volume=n)
    best=None;vis=priced=0;Z=tuple((0,)*k for k in A.D)
    try:
        for d in product(*D):
            vis+=1;w=B.wire(d)
            if budget is not None and len(w)>budget:continue
            priced+=1;p=replay(A,R,d,0,Z);z=dict(assignment=d,powers=()if p is None else p.powers,positive=p is not None,fee_bytes=len(w),wire=w)
            best=choose(z,best,C)
        return dict(certified=True,best=best,visited=vis,priced=priced,volume=n,seconds=perf_counter()-t)
    except Refused as e:return dict(certified=False,best=best,visited=vis,priced=priced,volume=n,reason=str(e),seconds=perf_counter()-t)
def solve(A,events,B,budget=None,allowed=None,*,max_cells=None,max_raw_payload=None,max_support_edges=None,
          max_enum=0,compare=None,limits=None):
    """Max exact raw likelihood*2^-canonical actual bytes under budget.
    If all law scores zero, exact minimum feasible code via code-only
    resource elimination over original choices. All refused modes explicit."""
    if A.D!=B.domains:raise ValueError("actual row domain")
    cap(budget);cap(max_enum);C=Compare()if compare is None else compare;t=perf_counter();limits={}if limits is None else dict(limits)
    R,D,_,meta=inspect(A,tuple(events),allowed);E=tuple((r,n)for r,n,s in R);D=B.allowed(D);Z=tuple((0,)*k for k in A.D)
    S=Care(A,max_support_edges);S.allowed=D
    for r,n in E:S.add(r)
    results=[];preps=[];best=None;known=False;raw_zero=False;reason=None
    def run(D0,E0,label):
        P=Prep(A,E0,D0,max_cells,max_raw_payload);preps.append((label,P.report()))
        if P.refused is not None:return None,False
        c=None;ok=True
        for m in offered_modes(B,D0):
            r=mode_solve(P,B,D0,m,budget,C,limits);results.append((label,r));ok=ok and r['certified']
            if r['positive']:
                z=candidate(B,r['assignment'],r['powers'],True,budget)
                if z is None:raise RuntimeError("canonical code no larger than mode")
                try:c=choose(z,c,C)
                except Refused:return (z if c is None else c),False
        return c,ok
    try:
        if S.dead:raw_zero=True;all_positive=True
        else:
            best,all_positive=run(S.allowed,E,"positive")
            if all_positive and best is not None:known=True
            elif all_positive:raw_zero=True
        if not known and raw_zero:
            # Code-only feasibility includes choices excluded by zero
            # likelihood, since all feasible scores are zero now.
            z,all_code=run(D,(),"zero_code")
            if z is not None:best=dict(z,positive=False,powers=())
            known=all_code
        enum=None
        if not known and max_enum!=0:
            enum=enumerate_exact(A,R,B,D,budget,max_enum,C)
            best=choose(enum['best'],best,C)
            if enum['certified']:known=True;best=enum['best']
        if not known and best is None:
            # Known feasible direct-cheap seed if actual canonical wire
            # fits; not a proof of global feasibility/zero optimum.
            d=tuple(min(v,key=lambda j:(len(B.choices[g][j]),j))for g,v in enumerate(D));p=replay(A,R,d,0,Z)
            best=candidate(B,d,()if p is None else p.powers,p is not None,budget)
        if best is not None and read(best['wire'])[:2]!=(B.prefix,B.rows(best['assignment'])):raise RuntimeError("actual canonical code replay")
    except Refused as e:known=False;reason=str(e);enum=None
    return dict(certified=known,feasible=True if best is not None else False if known else None,best=best,budget=budget,book=B.identity(),
        allowed=D,positive_support=S.report(),mode_results=tuple(results),preparations=tuple(preps),direct_fallback=enum,
        comparison=C.report(),reason=reason,seconds=perf_counter()-t)
def lower(B,D=None):
    D=tuple(tuple(range(n))for n in B.domains)if D is None else B.allowed(D)
    return min(P.lower(P.zero(),frozenset(),True)for P in (Policy(B,D,m)for m in offered_modes(B,D)))
