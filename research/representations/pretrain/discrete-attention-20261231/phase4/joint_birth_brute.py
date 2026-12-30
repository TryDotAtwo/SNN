import joint_birth as jb
import random,itertools,math
r=random.Random(478120)
for c in range(32):
    ng=r.randint(1,3);nv=r.randint(1,3);n=r.randint(10,50);D=r.randint(2,4);K=2
    gb,vb,head=(r.choice((0,.7,1.5)) for _ in range(3));rows=[(r.randrange(ng),r.randrange(nv),r.randrange(K),r.choice((.05,.25,.8))) for _ in range(n)]
    cp,diag=jb.fit(rows,D,gb,vb,overhead_bits=head,lp_time=2)
    best=0
    for gs in itertools.product(range(D),repeat=ng):
        for fs in itertools.product([None,0,1],repeat=nv):
            gain=math.fsum(math.log1p(gs[z]/D*(int(fs[v]==y)/p-1)) for z,v,y,p in rows if fs[v] is not None)
            cost=(head+gb*sum(g>0 for g in gs)+vb*sum(f is not None for f in fs))*math.log(2)
            best=max(best,gain-cost)
    if diag['completed_exact_finite_search']:assert abs(best-diag['feasible_net'])<1e-9
    assert diag['feasible_net']<=best+1e-9 and best<=diag['upper_net']+1e-9,(c,best,diag)
print('32 complete finite-state exhaustive bounds checked')
# A genuine joint improvement with no unilateral improving edit from offoff.
cp,d=jb.fit([(0,0,7,.05)]*20,4,3,3,overhead_bits=1,lp_time=2)
print(cp,d)
