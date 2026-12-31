"""One source-only existing seven-capture law, now actual global
row-dictionary code and disjoint option birth. Old source zero on
all old choices; fresh slab compiled once. No natural body/CP."""
from fractions import Fraction as F
from math import prod
from itertools import product,combinations
from collections import Counter
from hashlib import sha256
from time import perf_counter
import json
from latent_symbolic_decision import Arena
from latent_capture_factor import Work,STOP,uv,Refused
from lazy_projective_score import Filter
from lazy_projective_control import OPTIONS,N,pri,provider
from edge_interface_kernel import qrow
from global_row_code import Book,Policy,read,offered_modes
from global_code_solver import solve
from global_code_slab import slabs,subset,certify,transaction,narrow_budget
from latent_symbolic_mdl import ScoreCompare
class SlabArena(Arena):
    def __init__(self,box):
        self.box=tuple(tuple(v)for v in box);super().__init__(tuple(map(len,self.box)))
    def leaf(self,g,values):
        # Existing source provider offers its full two coefficient
        # options; this actual slab has only the specified choices.
        v=tuple(values)
        if len(v)!=len(OPTIONS[g]):raise ValueError("provider full row choices")
        return super().leaf(g,tuple(v[j]for j in self.box[g]))
def actual_mass(d):
    R=tuple(OPTIONS[g][j]for g,j in enumerate(d))
    def eq(i,j):return F(1,2)*sum(R[i][1+2*z+x]*R[j][1+2*z+x]for z,x in product((0,1),repeat=2))
    p=R[0][5]*R[1][5]*F(eq(0,1)+eq(0,N-1),2)
    for r in R:p*=r[0]
    return p
def best0(B):
    """Independent old code-only check by dictionary subsets, NOT
    old assignment/raw enumeration. Kmax<=256 packed dominates ULEB."""
    P=tuple(sorted({w for R in B.choices for w in R}));n=len(P);at={v:i for i,v in enumerate(P)}
    d=tuple(min(range(len(v)),key=lambda j:(len(v[j]),j))for v in B.choices);best=(len(B.wire(d)),d);scans=0
    for k in range(1,n+1):
        for U in combinations(range(n),k):
            scans+=1;S=set(U);D=[]
            for R in B.choices:
                q=next((j for j,v in enumerate(R)if at[v]in S),None)
                if q is None:break
                D.append(q)
            if len(D)==B.n:
                d=tuple(D);w=B.wire(d);best=min(best,(len(w),d))
    return best,scans
def map_old(d,box):return tuple(box[g][j]for g,j in enumerate(d))
def summarize(R):
    z=R.get('best');b={k:v for k,v in R.items()if k not in ('best','boxes')}
    if z is not None:b['best']={k:v for k,v in z.items()if k!='wire'}|{'wire_sha':sha256(z['wire']).hexdigest(),'wire_hex':z['wire'].hex()}
    if 'boxes'in R:
        b['boxes']=tuple({k:v for k,v in x.items()if k!='result'}|({'result':summarize(x['result'])}if 'result'in x else{})for x in R['boxes'])
    return b
def run():
    t0=perf_counter();raw=b's'+b'ba'*N+b'rxxp';obs=tuple(raw)+(STOP,);contract=sha256(b'FIXED-LPC1-OBSERVED-FRAME'+raw+b'\xffSTOP').hexdigest()
    B=Book(b'LPC1'+uv(N),tuple(tuple(qrow(r)for r in R)for R in OPTIONS));old_sizes=(1,)+(2,)*(N-1);oldbox,newbox=slabs(old_sizes,B.domains);old_B=subset(B,oldbox)
    # The hard budget is fixed to actual all-cheapest old canonical
    # wire before any fresh slab source evaluation (no-growth contract).
    budget=len(old_B.wire((0,)*N))
    cache={};built=[]
    def compute(box):
        A=SlabArena(box);W=Work();F0=Filter(A,0,pri(A,W),provider,strip=True,projective=True,work=W)
        for y in obs:F0.observe(y)
        E=F0.event_roots();cache[box]=(A,E,contract);built.append((box,F0.report()));return cache[box]
    Ao,Eo,_=compute(oldbox)
    old=certify(Ao,Eo,old_B,contract=contract)
    old_budget=narrow_budget(old,old_B,budget)
    assert old.result['certified']and not old.result['best']['positive']and old_budget.result['certified'];checks=1
    v,scans=best0(old_B);assert v==(old.result['best']['fee_bytes'],old.result['best']['assignment']);checks+=1
    assert old_budget.result['best']['assignment']==old.result['best']['assignment'];checks+=1
    def fresh(box):
        if box==oldbox:raise RuntimeError("old slab must never be replayed")
        return cache.get(box)or compute(box)
    T=transaction(old_B,old,B,fresh)
    Tcap=transaction(old_B,old_budget,B,fresh,budget)
    assert T['certified']and Tcap['certified']and len(built)==2 and T['new_provider_calls']==1;checks+=1
    # Independent exact source-law arithmetic only on FRESH slab
    # (64 assignments). Old optimum already independently code checked
    # and raw support0, no old model enumeration.
    C=ScoreCompare();d0=map_old(old.result['best']['assignment'],oldbox);best=(F(0),len(B.wire(d0)),d0);bc=(F(0),len(B.wire(d0)),d0)
    def take(a,b):
        z=C.cmp(a[0],a[1],b[0],b[1]);return a if z>0 or z==0 and(a[1],a[2])<(b[1],b[2])else b
    for d in product(*newbox):
        w=B.wire(d);z=(actual_mass(d),len(w),d);best=take(z,best)
        if len(w)<=budget:bc=take(z,bc)
    for R,z in ((T,best),(Tcap,bc)):
        q=R['best'];p=F(int(q['positive']))
        if p:
            for n,e in q['powers']:p*=F(n)**e
        assert (p,q['fee_bytes'],q['assignment'])==z and read(q['wire'])[:2]==(B.prefix,B.rows(q['assignment']));checks+=1
    # A genuinely unavailable new source must remain unresolved,
    # not reuse old off-care factors to fake zero/positive support.
    def absent(box):raise Refused("new-support replay unavailable")
    U=transaction(old_B,old,B,absent,prune=False)
    assert not U['certified'] and U['best']['assignment']==d0;checks+=1
    wrong=False
    try:transaction(old_B,old,B,fresh,budget)
    except ValueError:wrong=True
    assert wrong;checks+=1
    # ULEB rank-map byte arithmetic at the first potentially relevant
    # fixed-pack index boundary (257). No full optimizer/law variant.
    X=Book(b'RANK',tuple((uv(i),)for i in range(257)));D=tuple((0,)for _ in X.choices);P=Policy(X,D,'uleb');s=P.zero();F0=frozenset()
    for g in range(X.n):s=P.choose(s,F0,g,0);F0=F0|{g}
    w=X.wire((0,)*X.n,'uleb');assert P.exact(s,F0)==len(w)and read(w,canonical_only=False)[:2]==(X.prefix,X.rows((0,)*X.n));checks+=1
    print(json.dumps(dict(checks=checks,scope="source-only existing causal law exact global code/slab growth; no raw",old_domain_volume=prod(old_sizes),new_domain_volume=prod(B.domains),
       old_code_subset_checks=scans,independent_new_models=prod(map(len,newbox)),no_old_model_enumeration=True,budget=budget,
       old=summarize(old.result),unconstrained=summarize(T),budgeted=summarize(Tcap),unavailable=summarize(U),
       preparation=tuple(dict(box=b,report=r)for b,r in built),reference=dict(unconstrained=best,budgeted=bc,comparison=C.report()),
       uleb_boundary_bytes=len(w),seconds=perf_counter()-t0),default=str))
if __name__=='__main__':run()
