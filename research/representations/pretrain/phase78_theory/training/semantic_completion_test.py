"""Source-only exact producer realization control and final route cost."""
from semantic_completion import *
from reusable_memory_kernel_test import hidden,base,BASE
from math import lcm
import json,resource

def target_controls():
    D=((bytes([0,1]),2),(bytes([1,0]),3));A=Architecture(BASE,D,base,1,2,((1,1),));B=7;w=1;M=Meter(2000000,200000);C=Closure(A,(),B,w,M)
    best={};n=0;score={}
    def rec(I,V,c):
        nonlocal n
        T=[tuple(j for j,x in enumerate(V)if x[0]==t)for t in A.output_types]
        if all(T):
            for R in product(*T):
                K=tuple(C.I[V[j]]for j in R);P=A.program(I,R,(1,1));f=len(P.wire())-len(BASE);n+=1
                lo,Q=C.root_lower(K);assert lo<=sum(len(x.wire(1))for x in P.instructions)
                if K not in best or f<best[K]:best[K]=f
                S=observed_profile(A,tuple(V[j]for j in R));q=A.raw(tuple(V[j]for j in R),(1,1))
                if S in score:assert score[S]==q
                else:score[S]=q
        for x in A.offers(tuple(v[0]for v in V),1,B-c):rec(I+(x,),V+(A.evaluate(x,V),),c+len(x.wire(1)))
    rec((),(),0)
    checked=0;infeasible=0;cycles=0;nodes=0
    T=[tuple(i for i,x in enumerate(C.V)if x[0]==t)for t in A.output_types]
    for R in product(*T):
        lo,Q=C.root_lower(R)
        if lo>B:
            assert R not in best;continue
        X,S=realize(C,Prefix((),(),0),R,(1,1),B,meter=M);assert S['complete'];nodes+=S.get('nodes',0);cycles+=S.get('cycle_prunes',0)
        if X is None:assert R not in best;infeasible+=1
        else:assert len(X.wire())-len(BASE)==best[R];checked+=1
    return dict(closure=C.stats(),direct_root_offers=n,unique_achievable_targets=len(best),realized_checked=checked,relaxed_infeasible=infeasible,observed_profile_classes=len(score),realization_nodes=nodes,cycle_prunes=cycles)

def full_control():
    P=hidden();W=tuple(bytes(x)for x in product((0,1),repeat=4));Q=tuple(prefix_probability(P,w,base)for w in W);d=lcm(*(x.denominator for x in Q));D=tuple(zip(W,(2*int(x*d)for x in Q)));O,_=oracle(D,base);fee=len(P.wire())-len(BASE);A=[Architecture(BASE,D,base,s,w,((1,1),))for s in(0,1)for w in(1,2)]
    M,z,S=semantics_first(A,BASE,O,work_cap=500000,record_cap=100000,score_cap=50000)
    assert S['complete']and z==O/F(1<<(8*fee))
    # Explicit resource refusal cannot claim equivalence/global optimum.
    A=[Architecture(BASE,D,base,0,1,((1,1),))]
    X,v,T=semantics_first(A,BASE,O,work_cap=1);assert not T['complete']and T['upper']==O and v<=z
    return dict(final_code=len(M.wire()),positive=z>1,exact_known_optimum=True,solver={k:v for k,v in S.items()if k!='upper'},cap_fallback=True)

if __name__=='__main__':
    st=perf_counter();J=dict(targets=target_controls(),full=full_control(),seconds=perf_counter()-st,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='source-only constructed exact signatures and raw objective; no corpus')
    print(json.dumps(J,default=str,indent=2))
