"""Source-only exact structural bound controls; no corpus reads."""
from partial_library_upper import *
from random import Random
from itertools import product
from math import prod,lcm
from reusable_memory_kernel_test import hidden,base,BASE
import json,resource

def box_controls():
    r=Random(18);n=0;checks=0
    for _ in range(120):
        K=r.randrange(2,5);D=8;T=tuple(v for v in product(range(D+1),repeat=K)if sum(v)==D);a=r.choice(T);b=r.choice(T);L=tuple(F(min(x,y),D)for x,y in zip(a,b));U=tuple(F(max(x,y),D)for x,y in zip(a,b));C=tuple(r.randrange(5)for j in range(K))
        P=box_row(C,L,U);N=0 if P is None else prod(v**c for v,c in zip(P,C))
        for t in T:
            Q=tuple(F(v,D)for v in t)
            if all(x<=y<=z for x,y,z in zip(L,Q,U)):
                assert N>=prod(v**c for v,c in zip(Q,C));checks+=1
        n+=1
    return dict(boxes=n,grid_checks=checks)

def signatures_of(A,I):
    V=[]
    for x in I:V.append(A.evaluate(x,tuple(V)))
    return tuple(V)

def completion_controls():
    W=tuple(bytes(x)for x in product((0,1),repeat=2));D=tuple(zip(W,(1,2,1,4)));O,_=oracle(D,base);count=0;models=0;strict_bounds=0;probes=[]
    for s in (0,1):
      A=Architecture(BASE,D,base,s,2,((1,1),(1,3)))
      seeds=[(),(Ins(0),),(Ins(0),Ins(5,0,(0,))),(Ins(0),Ins(1),Ins(5,0,(0,)),Ins(5,0,(1,)))]
      if s:seeds.append((Ins(3,0),Ins(5,0,(0,))))
      for I in seeds:
       V=signatures_of(A,I)
       for B in (0,1,3,4):
        st=perf_counter();U,M=partial_upper(A,V,B,1,work_cap=200000,record_cap=200000,oracle_value=O);assert M['complete'];strict_bounds+=U<O;seen=set();count+=1
        def rec(J,Q,b):
            nonlocal models
            K=[tuple(j for j,x in enumerate(Q)if x[0]==t)for t in A.output_types]
            if all(K):
                for R in product(*K):
                    key=tuple(Q[j]for j in R)
                    if key in seen:continue
                    seen.add(key)
                    for g in A.gates:
                        z=A.raw(key,g);assert z<=U,(s,I,B,z,U);models+=1
            for x in A.offers(tuple(v[0]for v in Q),1,b):
                rec(J+(x,),Q+(A.evaluate(x,Q),),b-len(x.wire(1)))
        rec(I,V,B)
        probes.append(M['seconds'])
    return dict(complete_bounds=count,complete_candidate_scores=models,strict_vs_saturated_oracle=strict_bounds,total_bound_seconds=sum(probes))

def decisive_control():
    D=((bytes([1]*6),20),);A=Architecture(BASE,D,base,0,2,((1,1),));I=(Ins(0),Ins(5,0,(0,)));V=signatures_of(A,I);O,_=oracle(D,base)
    U,S=partial_upper(A,V,1,1,oracle_value=O,work_cap=10000,record_cap=10000)
    assert S['complete']and U==1 and O>2**(8*A.lower_fee(len(I),sum(len(i.wire(1))for i in I),1))
    R,Z=partial_upper(A,V,1,1,oracle_value=O,work_cap=0);assert R==O and not Z['complete']
    # Opposite word cannot be created by one extra opcode record;
    # saturated oracle allows arbitrary output probability1, true
    # partial program hull p(1)<=1/2 at all causal prefixes.
    return dict(saturated_raw_upper_bits=120,partial_raw_upper=str(U),rows=len(S['rows']),actual_p1_max=[str(q[1][1])for q in S['rows'].values()],named_work=S['work'],seconds=S['seconds'],cap_fallback=True)

def path_and_search_control():
    P=hidden();W=tuple(bytes(x)for x in product((0,1),repeat=4));Q=tuple(prefix_probability(P,w,base)for w in W);d=lcm(*(x.denominator for x in Q));D=tuple(zip(W,(2*int(x*d)for x in Q)));O,_=oracle(D,base);fee=len(P.wire())-len(BASE)
    A=Architecture(BASE,D,base,1,1,((1,1),));V=();n=0
    for i in range(len(P.instructions)+1):
        B=sum(len(x.wire(1))for x in P.instructions[i:]);U,S=partial_upper(A,V,B,1,oracle_value=O,work_cap=100000,record_cap=100000);assert U>=O and S['complete'];n+=1
        if i<len(P.instructions):V=V+(A.evaluate(P.instructions[i],V),)
    # Same already-certified optimum, new cheap structural bound
    # integration only; no repeat direct syntax reference.
    E=[Architecture(BASE,D,base,s,w,((1,1),))for s in(0,1)for w in(1,2)]
    Z=BoundedSearch(E,BASE,O,bound_work=0,record_cap=100000,work_cap=500000,score_cap=50000,root_cap=100000,frontier_cap=100000)
    X,z,S=Z.run();assert S['complete'] and z==O/F(1<<(8*fee))
    # Named optional proof work cap from prior measured instruction
    # offers 12263; no invented quality threshold. Distinct comparison
    # of added bound cost vs saved search nodes, not wall theorem.
    E=[Architecture(BASE,D,base,s,w,((1,1),))for s in(0,1)for w in(1,2)]
    Z=BoundedSearch(E,BASE,O,bound_work=12263,bound_records=100000,record_cap=100000,work_cap=500000,score_cap=50000,root_cap=100000,frontier_cap=100000)
    X,z,T=Z.run();assert T['complete'] and z==O/F(1<<(8*fee))
    return dict(true_program_prefixes=n,cheap={k:v for k,v in S.items()if k!='upper'},bounded_full_probe={k:v for k,v in T.items()if k!='upper'})

if __name__=='__main__':
    st=perf_counter();J=dict(box=box_controls(),completions=completion_controls(),decisive=decisive_control(),search=path_and_search_control(),seconds=perf_counter()-st,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='constructed source-only partial-library proof and cost; no actual corpus')
    print(json.dumps(J,default=str,indent=2))
