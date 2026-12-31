from fractions import Fraction as F
from itertools import permutations
from random import Random
from time import perf_counter
import json,math
from rook import *

rng=Random(1801)
cases=80;checks=0;caps=0;decisions=0;zero=0;coefs=0
for j in range(cases):
    N=rng.randrange(1,7);m=rng.randrange(0,min(N,4)+1);E=[]
    for b in range(m):
        for _ in range(rng.randrange(1,4)):
            E.append(Event(b,F(rng.randrange(4),3),F(rng.randrange(4),3),tuple(z for z in range(N) if rng.randrange(3)==0)))
    B,D,touch=event_factors(m,E);G=group_columns(N,m,D)
    ans=F(0)
    for a in permutations(range(N),m):
        z=F(1)
        for e in E:z*=(1-e.gate)*e.base+e.gate*(a[e.binder] in e.names)
        ans+=z/falling(N,m)
    assert direct(B,N,D)==ans
    A=solve(B,N,G)
    assert A['exact'] and A['lo']==ans
    for force in ('occupancy','rowmask'):
        z=solve(B,N,G,force=force);assert z['exact'] and z['lo']==ans
        checks+=1
    iso,C=components(B,G)
    for c in C:
        e=estimate(c);a,wa,pa=rowmask_dp(B,c);b,wb,pb=occupancy_dp(B,c)
        l,u=bounds(B,c)
        assert a==b and wa<=e['rowmask'] and wb<=e['occupancy'] and all(x<=y<=z for x,y,z in zip(l,a,u))
        coefs+=1
    for cap in (0,3,15):
        z=solve(B,N,G,transition_cap=cap);assert z['lo']<=ans<=z['hi'] and z['work']<=cap
        caps+=1
        for q in (ans,max(F(0),ans-F(1,200)),ans+F(1,200)):
            a=solve(B,N,G,transition_cap=cap,threshold=q)
            assert a['lo']<=ans<=a['hi'] and a['work']<=cap
            if a['decision']=='above':assert ans>q
            if a['decision']=='not_above':assert ans<=q
            decisions+=1
    zero+=ans==0
print(json.dumps({'cases':cases,'forced_exact_backend_checks':checks,'coefficient_checks':coefs,'cap_checks':caps,'threshold_checks':decisions,'zero_likelihood_cases':zero}))

# Explicit repeated assignments, palette larger than any observed graph.
N=20;m=4;E=[]
for b in range(m):
    E += [Event(b,F(1,16),F(3,4),(b,)),Event(b,F(1,11),F(1,2),(b,b+1)),Event(b,F(1,18),F(3,4),(b+1,))]
t=perf_counter();B,D,touch=event_factors(m,E);G=group_columns(N,m,D);a=solve(B,N,G);t0=perf_counter()-t
t=perf_counter();x=direct(B,N,D);t1=perf_counter()-t
assert a['lo']==x and a['exact']
print(json.dumps({'structural_control':{'N':N,'binders':m,'occurrences':len(E),'observed_names':len(D),'groups':len(G),'direct_assignments':falling(N,m),'exact_dp_work':a['work'],'dp_peak_records':a['peak_dp_records'],'setup_and_quotient_s':t0,'direct_after_setup_s':t1,'answer':str(x),'iid_shared':str(iid_shared(B,N,G)),'iid_occurrence':str(iid_occurrence(N,E))}}))
