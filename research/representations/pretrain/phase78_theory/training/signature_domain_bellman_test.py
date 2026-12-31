"""Source-only independent domain bounds and full measured consumer."""
from signature_domain_bellman import *
from reusable_memory_kernel_test import hidden,base,BASE
from random import Random
from math import lcm
import json,resource

def domain_controls():
    r=Random(42);n=0;exact=0;consensus=0;controls=0;point=0
    W=tuple(bytes(x)for x in product((0,1),repeat=2));D=tuple(zip(W,(1,2,1,4)));O,_=oracle(D,base)
    for s,w in ((0,1),(0,2),(1,1),(1,2)):
        A=Architecture(BASE,D,base,s,w,((1,1),(1,3)));M=Meter(2000000,200000);C=Closure(A,(),5,1,M);F0=Fee(C,M)
        R=tuple(mask(i for i,x in enumerate(C.V)if x[0]==t)for t in A.output_types)
        if not all(R):continue
        for g in A.gates:
            T=Tape(C,R,M,g);point+=T.point
            for k in range(30):
                d=tuple(mask(r.sample(list(bits(X)),r.randrange(1,min(7,X.bit_count())+1)))for X in R)
                z=T.evaluate(d);lo,m=F0.lower(d);best=F(0)
                for v in product(*(list(bits(X))for X in d)):
                    q=A.raw(tuple(C.V[i]for i in v),g);best=max(best,q);f,Q=C.root_lower(v)
                    assert q<=z.raw and lo<=f and m<=len(Q),(s,w,d,v,z.raw,q,lo,f)
                    controls+=1
                if all(z.witness):
                    v=tuple(first(X)for X in z.witness);assert A.raw(tuple(C.V[i]for i in v),g)==z.raw;consensus+=1
                if all(X.bit_count()==1 for X in d):assert z.raw==best;exact+=1
                if any(X.bit_count()>1 for X in d):
                    a,b=split_box(C,d,z,F0);assert all((x|y)==q for x,y,q in zip(a,b,d))and sum(x!=y for x,y in zip(a,b))==1
                n+=1
    return dict(boxes=n,exact_reference_tuples=controls,consensus_equalities=consensus,singletons=exact,pointwise_compilers=point)

def full_control():
    P=hidden();W=tuple(bytes(x)for x in product((0,1),repeat=4));Q=tuple(prefix_probability(P,w,base)for w in W);d=lcm(*(x.denominator for x in Q));D=tuple(zip(W,(2*int(x*d)for x in Q)));O,_=oracle(D,base);fee=len(P.wire())-len(BASE)
    A=[Architecture(BASE,D,base,s,w,((1,1),))for s in(0,1)for w in(1,2)]
    M,z,S=domain_search(A,BASE,O,work_cap=1000000,record_cap=200000,score_cap=50000,frontier_cap=100000)
    assert S['complete']and z==O/F(1<<(8*fee))
    A=[Architecture(BASE,D,base,0,1,((1,1),))]
    X,v,T=domain_search(A,BASE,O,work_cap=1);assert not T['complete']and T['upper']==O and v<=z
    return dict(final_code=len(M.wire()),exact_known_optimum=True,solver={k:v for k,v in S.items()if k!='upper'},cap_fallback=True)

if __name__=='__main__':
    st=perf_counter();J=dict(bounds=domain_controls(),full=full_control(),seconds=perf_counter()-st,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='source-only constructed exact raw objective; no real corpus')
    print(json.dumps(J,default=str,indent=2))
