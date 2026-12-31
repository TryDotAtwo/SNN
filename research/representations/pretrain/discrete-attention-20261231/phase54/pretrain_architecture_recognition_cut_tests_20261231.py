from pretrain_architecture_recognition_cut_20261231 import *

from itertools import product
from time import perf_counter
import json
start=perf_counter();checks=0
def base(n):
    assert n&(n-1)==0;D=2*n;b=D.bit_length()-1;pi=[2]*n
    T=[[[1]*n for _ in range(n)],[[1]*n for _ in range(n)],[[0]*n for _ in range(n)]]
    return Model(b'ab',b,pi,T)
def corr(y,s,t,a):
    want=a^(s&1)^(t&1);return (3,1) if want==0 else (1,3)
# Arbitrary signed balanced orientation, compare exact cut and full grid.
old=base(2);Q,parent=binary_extension(old,corr);docs=Counter({b'ab':2,b'ba':1})
R=Recognition(old,docs,parent);z=graph_recognition(R,Q,2,commit=False)
assert z['status']=='exact_cut'
dp=exact_recognition_dp(R,Q,2,commit=False);assert sign(termdiff(z['paid'],dp['paid']))==0;checks+=1
assert graph_recognition(R,Q,2,max_arcs=z['plan']['arc_upper']-1,commit=False)['status']=='unresolved_cap';checks+=1
# Zero-support hard implications and unary propagation, preserving typed law.
# Some parent transitions deterministic, others proper stochastic.
def forced_corr(y,s,t,a):
    want=a^(s&1)^(t&1)
    if y==0:return (4,0) if want==0 else (0,4)
    return (3,1) if want==0 else (1,3)
Q,parent=binary_extension(old,forced_corr,lambda s:(4,0) if s==0 else (2,2))
r=Recognition(old,docs,parent);x=graph_recognition(r,Q,2,commit=False);y=exact_recognition_dp(r,Q,2,commit=False)
assert x['status']=='exact_cut' and y['status']=='exact_grid' and sign(termdiff(x['paid'],y['paid']))==0;checks+=1
# One-cell-offdiag forbidden with both diagonals positive: finite fake
# completion is used only at forbidden zero product.
old1=base(1)
def partial(y,s,t,a):return (4,0) if a==0 else (1,3)
Q1,par1=binary_extension(old1,partial)
rr=Recognition(old1,Counter({b'aa':1}),par1)
x=graph_recognition(rr,Q1,3,commit=False);y=exact_recognition_dp(rr,Q1,3,commit=False)
assert x['status']=='exact_cut' and sign(termdiff(x['paid'],y['paid']))==0;checks+=1
# Heterogeneous training-only recognition grid, exhaustive comparison.
old1=base(1);Q1,par1=binary_extension(old1,corr)
rr=Recognition(old1,Counter({b'ab':1}),par1);Ds={k:i+1 for i,k in enumerate(rr.keys)}
x=graph_recognition(rr,Q1,Ds,commit=False);best=None
for laws in product(*(grid_laws(rr.groups[k[2]],Ds[k]) for k in rr.keys)):
    v=recognition_map_score(rr,Q1,dict(zip(rr.keys,laws)))
    if v is not None and (best is None or scmp(v,best)>0):best=v
assert scmp(x['paid'],best)==0;checks+=1
# Proper dyadic MAXCUT reduction, triangle gives frustrated gauge / exact DP.
oo,qq,pp=maxcut_instance(3,[(0,1),(0,2),(1,2)]);r=Recognition(oo,Counter({b'a':1}),pp)
x=graph_recognition(r,qq,1,commit=False);assert x['status']=='unbalanced';checks+=1
plan=recognition_plan(r,1);y=choose_backend(r,qq,1,10000,10000,plan['nodes'],plan['edges'])
assert y['status']=='exact_grid';expected={2:F(-3-8*(len(qq.pack())-len(oo.pack()))),3:F(5,6)}
assert scmp(y['paid'],expected)==0 and probability(qq,b'a')==probability(oo,b'a');checks+=2
# Same shape/purpose cap but no path DP budget: monotone coordinate fallback.
r0=Recognition(oo,Counter({b'a':1}),pp);v=r0.paid(qq);z0=choose_backend(r0,qq,1,10000,10000,0,0)
assert z0['status']=='coordinate_only' and sign(termdiff(r0.paid(qq),v))>=0;checks+=1
# Stress: actual proper old/Q models with 8 binary split parents.
# One raw event, 3 recognition tickets (four possible values), all old states
# active on both layers. Exponential grid count vs cut graph.
old=base(8);Q,parent=binary_extension(old,corr);R=Recognition(old,Counter({b'a':1}),parent)
dpplan=recognition_plan(R,3);t=perf_counter();res=graph_recognition(R,Q,3,commit=True);wall=perf_counter()-t
assert res['status']=='exact_cut' and probability(old,b'a')==probability(Q,b'a');checks+=2
assert sign(res['paid'])<0;checks+=1
assert scmp(R.paid(Q),res['paid'])==0;checks+=1
# General one-step shape edit API, actual wire scored separately; optional
# exact raw replay fallback on same constructed tiny proper source only.
tiny=base(1);d=Counter({b'ab':1})
e=one_step_shape_edit(tiny,d,(0,0),lambda d,t,s,G:((t%2,F(1)),),range(1,5),2,(100,1000,100,1000),10000)
assert e['status'] in ('certified_paid','exact_replay_positive','not_improving_candidate');checks+=1
out=dict(checks=checks,total_wall=perf_counter()-start,stress_old_wire=len(old.pack()),stress_new_wire=len(Q.pack()),stress_dp_plan=dpplan,stress_cut_plan=res['plan'],stress_flow=res['flow'],stress_cut_wall=wall,
 stress_paid_ELBO=list(map(str,interval(res['paid'],24))),stress_actual_paid_bits=8*(len(old.pack())-len(Q.pack())),stress_raw_exact_equal=True,
 triangle_dp_plan=plan,triangle_expected_prime_terms={str(k):str(v) for k,v in expected.items()},one_step_status=e['status'])
print('RESULT:'+json.dumps(out),flush=True)
