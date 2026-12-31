from fractions import Fraction as F
from random import Random
import json
import pretrain_native_fresh_lexical_20261231 as L
import pretrain_native_lexical_resolvent_20261231 as R
import pretrain_native_lexical_symbolic_price_20261231 as Y
r=Random(42);lu=0
for n in range(1,8):
    for _ in range(8):
        A=[[F(r.randrange(-4,5),r.randrange(1,5)) for j in range(n)] for i in range(n)]
        b=[F(r.randrange(-5,6)) for i in range(n)]
        try:q=R.LU(A)
        except ArithmeticError:continue
        x=q.solve(b);y=q.solve(b,True)
        assert x==L.gauss(A,b) and y==L.gauss(list(zip(*A)),b)
        lu+=2
cases=100;edits=0;singular=0;support=0;boundcheck=0
for c in range(cases):
    n=r.randrange(1,10);A=tuple(i for i in range(n) if r.randrange(3)==0)
    def row():
        # finite random substochastic with possible closed/nonproductive rows.
        a=[r.randrange(4) if r.randrange(3)==0 else 0 for j in range(n)]
        f=r.randrange(4) if r.randrange(3)==0 else 0
        total=sum(a)+f+r.randrange(4)
        if not total:return {},F(0)
        return {j:F(x,total) for j,x in enumerate(a) if x},F(f,total)
    raw=[row() for i in range(n)];rows=tuple(x for x,y in raw);stop=tuple(y for x,y in raw)
    p=r.randrange(n);alpha=tuple(F(int(i==p)) for i in range(n));colors=tuple(r.randrange(4) for i in range(n))
    R.validate_chain(rows,stop,alpha,colors);S=R.BoundaryStructure(rows,stop,A);B=R.Boundary(S)
    assert B.prep_stats['factor_ops']+B.prep_stats['solve_ops']<=S.prep_bound
    for k in range(4):
        raw1=list(raw)
        for i in A:raw1[i]=row()
        R1=tuple(x for x,y in raw1);f1=tuple(y for x,y in raw1);p=r.randrange(n);a1=tuple(F(int(i==p)) for i in range(n))
        M=S.reduced_shape(R1,f1,a1);v=B.evaluate(R1,f1,a1,colors,suffix=True,structure=M)
        d=R.direct(R1,f1,a1,colors,suffix=True)
        z=Y.direct_price(R1,f1,a1);assert z['ops']==d['stats']['factor_ops']+d['stats']['solve_ops']
        zz=Y.boundary_price(S,((R1,f1,a1),),(M,))
        assert zz['prep']==B.prep_stats['factor_ops']+B.prep_stats['solve_ops']
        assert zz['candidates'][0]['ops']==v['candidate_ops']+v['stats']['factor_ops']+v['stats']['solve_ops']+v['fixed_transpose_ops']
        assert v['colors']==d['colors'] and v['suffix']==d['suffix']
        assert v['candidate_ops']+v['stats']['factor_ops']+v['stats']['solve_ops']+v['fixed_transpose_ops']<=M['work_upper']
        edits+=1;boundcheck+=1
        singular+=len(R.productive(R1,f1))<n
        support+=any(set(R1[i])-set(rows[i]) for i in A)
# Explicit singular base: row 1 is closed/no stop; candidate activates
# path to it after editing and gives it positive stop, row 2 remains dead.
rows=({0:F(1,2)},{1:F(1)},{2:F(1)},{});stop=(F(1,2),F(0),F(0),F(1))
a=(F(1),F(0),F(0),F(0));cols=(0,1,2,3);S=R.BoundaryStructure(rows,stop,(0,1));B=R.Boundary(S)
assert S.dead_count==1
new=({1:F(1)},{1:F(1,2),3:F(1,4)},{2:F(1)},{});f=(F(0),F(1,4),F(0),F(1))
assert B.evaluate(new,f,a,cols,suffix=True)['colors']==R.direct(new,f,a,cols,suffix=True)['colors']=={1:F(1,2),3:F(1,2)}
print(json.dumps(dict(lu_transpose_controls=lu,random_chain_cases=cases,exact_boundary_edits=edits,nonproductive_union_cases=singular,support_birth_edits=support,work_bound_controls=boundcheck,explicit_singular_birth=True)))
