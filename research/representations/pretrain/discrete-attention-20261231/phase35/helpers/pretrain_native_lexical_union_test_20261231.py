from fractions import Fraction as F
from random import Random
from itertools import product
import json
import pretrain_native_fresh_lexical_20261231 as L
import pretrain_native_lexical_union_20261231 as U
r=Random(33);controls=0;union_cases=0;support_birth=0;potential_empty=0
def source(rows,alpha=None):
    n=len(rows);return L.Source(tuple(alpha) if alpha is not None else (F(1),)+(F(0),)*(n-1),
        tuple(x[0] for x in rows),tuple(tuple(x[1]) for x in rows))
def row(n):
    # finite dyadic proper source rows, arbitrary support
    a=r.randrange(4);b=r.randrange(4-a);c=4-a-b
    R=[]
    if a:R.append((97,r.randrange(n),F(a,4)))
    if b:R.append((98,r.randrange(n),F(b,4)))
    return F(c,4),tuple(R)
for trial in range(14):
    dims=(2,2) if trial%2 else (3,);base_rows=[tuple(row(n) for _ in range(n)) for n in dims];M=[tuple(source(x) for x in base_rows)]
    for j in range(3):
        A=[]
        for t,n in enumerate(dims):
            z=list(base_rows[t]);z[r.randrange(n)]=row(n)
            if trial%3==0:z[r.randrange(n)]=row(n)
            al=[F(0)]*n;al[r.randrange(n)]=F(1)
            A.append(source(z,al if j==1 else None))
        M.append(tuple(A))
    a=(2,1) if len(dims)==2 else (3,)
    obs,_,_,_=L.next_observer((b'',b'a',b'ab')[trial%3]);Q=U.UnionDegree(M,a,obs)
    D,ds=Q.solve_all('direct');E,es=Q.solve_all('boundary');A,ast=Q.solve_all()
    Z=tuple(L.moment(S,a,obs)[0] for S in M)
    assert D==E==A==Z
    controls+=len(M);union_cases+=1
    support_birth+=sum(any(set(Q.patches[j][i][0])-set(Q.base_rows[i]) for i in Q.patches[j]) for j in range(len(M)))
    potential_empty+=sum(len(p)<len(Q.A) for p in Q.patches)

# Base unreachable nonproductive state, actual within-shape support birth.
base=source(((F(1,2),((97,0,F(1,2)),)),(F(0),((98,1,F(1)),)),(F(1),())))
new=source(((F(1,2),((97,1,F(1,2)),)),(F(1,2),((98,1,F(1,2)),)),(F(1),())))
alt=source(((F(1,2),((97,0,F(1,2)),)),(F(0),((98,1,F(1)),)),(F(1),())),(F(0),F(0),F(1)))
M=[(base,),(new,),(alt,)]
obs,_,_,_=L.next_observer(b'a');Q=U.UnionDegree(M,(2,),obs)
D,ds=Q.solve_all('boundary');Z=tuple(L.moment(S,(2,),obs)[0] for S in M);assert D==Z
print(json.dumps(dict(random_union_cases=union_cases,exact_candidate_moment_controls=controls,within_shape_support_birth_candidates=support_birth,potential_actual_difference_candidates=potential_empty,explicit_unreachable_closed_source_birth=True,explicit_union_states=ds['union_states'])))
