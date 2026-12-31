"""One source-only positive mixed kernel, one necessary bad-difference
classification, exact arithmetic CDF check. No natural input/seed
sweep. Entropy transcript is SHA-expanded from the fixed control CP;
not statistical evidence. Exact distribution checked analytically."""
from fractions import Fraction as F
from itertools import product
from hashlib import sha256
from time import perf_counter
import json
from random_relative_dyadic import Entropy,Bridge,blocks,round_up,cmp,scaled,Refused
from random_relative_compile import Kernel,compile,dot,mv,extend,solve,uv
from random_relative_sampler import S,Exact,matrix,direct_bound,reservoir_bound,choose
def transcript(seed):
    i=0
    while True:
        b=sha256(seed+uv(i)).digest();i+=1
        for a in b:
            for j in range(7,-1,-1):yield (a>>j)&1
def rational(z):
    m,e=z;return F(m*(1<<e))if e>=0 else F(m,1<<(-e))
def run():
    t0=perf_counter();checks=0;M=[]
    # Common exponential mode + two parity-routed unipotent blocks:
    # w0(d)=2^d + (d if even else2), w1 reversed. Min changes with
    # finite crossing and residue. Second query sees common rank1.
    P=[[0]*5 for _ in range(5)];P[0][0]=2;J=((1,1),(0,1))
    for z in range(2):
        for i in range(2):
            for j in range(2):P[1+2*(1-z)+i][1+2*z+j]=J[i][j]
    K=Kernel(P,((1,0,1,2,0),(1,2,0,0,1)),((1,1,0,0,0),(1,0,0,0,0)),((1,1),(1,1)))
    ts=perf_counter();Q,C=compile(K);compile_time=perf_counter()-ts
    assert Q is not None and Q[1].d==1;checks+=1
    for qi,q in enumerate(Q):
        n=max(q.A+q.L+1,q.n+1);E=tuple(extend(q.p,r,n)for r in q.E);Z=q.u;X=list(K.U)
        for d in range(n):
            b=dot(q.r,Z)
            for k,u in enumerate(X):
                w=dot(K.R[qi],u);assert b==min(dot(K.R[qi],v)for v in X) and E[k][d]>=0 and w==b+E[k][d];checks+=1
            Z=mv(q.P,Z);X=[mv(K.P,u)for u in X]
    # One sparse rational CDF exact grid partition. D=3, two
    # fractional bits suffice for all sparse dyadic thresholds.
    V=((1,3,-2),(1,3,-1),(1,3,1));C0={}
    for a,b in product(range(3),range(4)):
        bits=iter(((a>>1)&1,a&1,(b>>1)&1,b&1));E=Entropy(lambda:next(bits));x=E.subprob(V);C0[x]=C0.get(x,0)+1
    assert C0=={0:1,1:2,2:8,None:1};checks+=1
    # Independent exact positive matrix powers for one actual bridge
    # per query, verify all used endpoint upper ratios and local
    # subprob telescope at finite control horizon.
    H=5;bridge_checks=0
    for q in Q:
        A=matrix(q);B=Bridge(A);p=B.precision(H);v=tuple(F(i==q.d)for i in range(len(A)));v0=v
        for t in range(1,H+1):
            v=mv(A,v);U=B.upper(t,p)
            for i,z in enumerate(v):
                h=rational(U[i][q.d]);assert h>=z>=h/2 and bool(z)==bool(h);bridge_checks+=1
            v0=v
    # Fresh independently consumed replicas. All actual append values
    # predetermined; first read of q1 is then consumed, second q0
    # after one value selected from prior output (adaptive write).
    E0=iter(transcript(K.wire()+b'fixed-random-memory-control'));E=Entropy(lambda:next(E0),True);R=S(K,Q,E,2,True);D=Exact(K,E);items=[];samples=[];weights_checks=0;peak=0;state_payload=[]
    def write(k,y):
        nonlocal weights_checks,peak
        R.write(k,y);D.write(k,y);items.append((k,y));z=R.wire();peak=max(peak,len(z));state_payload.append(len(z))
        for qi,q in enumerate(Q):
            # Independent baseline class mass recurrence and exact
            # correction state; no interpretation of one random draw
            # as a probability estimate.
            X=[tuple(F(0)for _ in range(q.d))for _ in range(K.v)]
            for k0,y0 in items:X=[tuple(a+(q.u[j]if c==y0 else 0)for j,a in enumerate(mv(q.P,v)))for c,v in enumerate(X)]
            w=tuple(a+dot(q.r,v)+(c[0]if c else 0)for a,v,c in zip(K.prior[qi],X,R.X[qi]));assert w==D.weights(qi)==K.direct(items,qi);weights_checks+=K.v
    write(0,0);write(1,1);samples.append(R.read(1));write(0,samples[-1]);write(1,0);write(0,1);samples.append(R.read(0))
    assert not R.R
    try:R.read(0);raise RuntimeError("correlated reservoir reused")
    except Refused:checks+=1
    # Necessary negative branch: exponential key difference. At
    # split3+3, older/newer subset sums give exact Cauchy rank8.
    X=Kernel(((2,),),((1,),(2,)),((1,),),((1,1),));Z,Cbad=compile(X);assert Z is None;checks+=1
    a=tuple(sum((1<<j)for j in range(3,6)if i>>(j-3)&1)for i in range(8));b=tuple(sum((1<<j)for j in range(3)if i>>j&1)for i in range(8))
    # 2+sum 2^0..2^5 fixed denominator. Cauchy rows independent.
    M=tuple(tuple(F(1,65+x+y)for y in b)for x in a);assert solve(M,(F(1),)*8)is not None
    # Exact nonsingularity independent check via all basis RHS.
    assert all(solve(M,tuple(F(i==j)for i in range(8)))is not None for j in range(8));checks+=1
    # Actual representation choice retains direct if tiny state budget
    # already satisfied; named asymptotic bounds, no performance claim.
    DD=direct_bound(K,H);RR=reservoir_bound(K,Q,H,2);selector=choose(K,H,2,max_state_bits=DD['semantic_state_bits']);assert selector['route']=='direct';checks+=1
    print(json.dumps(dict(checks=checks,bridge_endpoint_checks=bridge_checks,exact_weight_checks=weights_checks,scope="single constructed general positive+bad key difference ABI; no data",source_code_bytes=len(K.wire()),compiled_code_bytes=len(R.cp()),compiler_seconds=compile_time,certificates=C,baseline_states=tuple(q.d for q in Q),correction_lanes=tuple(q.n for q in Q),actual_state_wire_peak=peak,direct_state_wire_bytes=len(D.wire()),replicas=2,draw_outcomes=samples,entropy=E.report(),bridges=tuple(B.report()for B in R.B),bad_certificate=Cbad,cauchy_rank=8,direct_forecast=DD,reservoir_forecast=RR,selected_route=selector['route'],seconds=perf_counter()-t0),default=str))
if __name__=='__main__':run()
