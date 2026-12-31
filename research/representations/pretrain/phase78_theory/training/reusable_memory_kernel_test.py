"""Exact source-only conformance and full actual syntax cost reference."""
from reusable_memory_kernel import *
from memory_kernel_behavior import compile as compile_model,equivalence,prefix
from memory_kernel_marked import *
from math import lcm,prod
from itertools import product
from time import perf_counter
import json,resource,math
BASE=b'B'
def base(h,y):return F(1,2)

def hidden():
    return Program.make(BASE,1,1,(1,1),(Ins(3,0),Ins(4,0,(0,0)),Ins(5,0,(0,))),(2,1))

def direct_reference(D,fee_cap,expected):
    """Direct syntax traversal (no semantic-set or local resulting-node
    quotient), complete under selected actual fee. Reuse only exact CP
    byte identities and root raw score cache; all syntax still generated.
    """
    st=perf_counter();stt=Counter();best=F(1);seen=set();rawcache={};A0=F(1)
    for s in range(2):
      for W in (1,2):
        A=Architecture(BASE,D,base,s,W,((1,1),),value_cap=128)
        def visit(I,V,c):
            nonlocal best,A0
            stt['syntax_prefixes']+=1;fee=A.lower_fee(len(I),c,1)
            R=[tuple(j for j,x in enumerate(V)if x[0]==t)for t in A.output_types]
            if all(R):
                for r in product(*R):
                    stt['root_offers']+=1;M=A.program(I,r,(1,1));z=M.wire();f=len(z)-len(BASE)
                    if f>fee_cap or z in seen:continue
                    seen.add(z);key=(s,W,tuple(V[j]for j in r))
                    if key not in rawcache:rawcache[key]=A.raw(key[2],(1,1));stt['raw_scores']+=1
                    q=rawcache[key]/F(1<<(8*f));best=max(best,q)
                    if not s:A0=max(A0,q)
            if fee>=fee_cap:return
            for x in A.offers(tuple(v[0]for v in V),1,fee_cap-fee):
                stt['instruction_offers']+=1;y=A.evaluate(x,V)
                visit(I+(x,),V+(y,),c+len(x.wire(1)))
        visit((),(),0)
    assert best==expected
    return dict(stt,actual_wires=len(seen),seconds=perf_counter()-st,memoryless_paid_strictly_worse=A0<best)

def fit_control():
    P=hidden();W=tuple(bytes(x)for x in product((0,1),repeat=4));Q=tuple(prefix_probability(P,w,base)for w in W);assert sum(Q)==1
    d=lcm(*(a.denominator for a in Q));N=tuple(int(a*d)for a in Q);O,_=oracle(tuple(zip(W,N)),base);fee=8*(len(P.wire())-len(BASE));r=1
    while O**r<=2**fee:r+=1
    D=tuple(zip(W,(n*r for n in N)))
    M,z,S=learn(BASE,D,base,state_cap=2,word_cap=2,gates=((1,1),),environment_cap=128,record_cap=100000,work_cap=500000,score_cap=50000,root_cap=100000,frontier_cap=100000)
    assert S['complete']and z>1 and M.memory_bits==1
    assert z==O**r/F(1<<fee) # actual population oracle saturated by selected CP
    X=Program.read(M.wire(),BASE);assert X==M and len(M.wire())==len(P.wire())
    # Independent strong direct syntax reference at actual selected fee,
    # not search depth tuned to recovering target. No raw-data rerun.
    Dr=direct_reference(D,len(M.wire())-len(BASE),z)
    A,Ameta=compile_model(M,base,0,state_cap=64);B,Bmeta=compile_model(P,base,0,state_cap=64);e,w,T=equivalence(A,B,basis_cap=64,work_cap=100000,record_cap=100000)
    assert e is True and w is None
    C=Program.make(BASE,2,1,(1,1),(Ins(3,0),Ins(4,0,(0,0)),Ins(5,0,(0,)),Ins(0)),(2,1,3))
    E,Em=compile_model(C,base,0,state_cap=64);e2,w2,T2=equivalence(A,E);assert e2 is True
    F0=Program.make(BASE,0,1,(1,1),(Ins(0),Ins(5,0,(0,))),(1,));P0,P0meta=compile_model(F0,base,0,state_cap=64)
    eq,w3,T3=equivalence(A,P0);assert eq is False and w3
    assert all(prefix(A,bytes(v))==prefix(P0,bytes(v))for n in range(len(w3))for v in product((0,1),repeat=n))
    assert equivalence(A,B,basis_cap=0)[0] is None
    return dict(documents=len(W),observations=d*r,hidden_bytes=len(P.wire()),selected_bytes=len(M.wire()),selected_memory_bits=M.memory_bits,selected_word_cap=M.word_cap,selected_wire_hex=M.wire().hex(),exact_paid_positive=z>1,paid_gain_bits=math.log2(z.numerator)-math.log2(z.denominator),exact_population_oracle_saturated=True,search={k:v for k,v in S.items()if k!='upper'},direct_reference=Dr,behavior_equivalent=dict(A=Ameta,B=Bmeta,span=T),unreachable_duplicate_register=dict(program=Em,span=T2),shortest_inequivalent=dict(word=tuple(w3),span=T3))

def variable_span_control():
    # Generic variadic arity2/3 and memory-conditioned word selection:
    # independently compare causal pending observer, finite weighted law
    # and backward relative charts on all short external-prefix cylinders.
    I=(Ins(3,0),Ins(4,0,(0,0)),Ins(5,0,(0,)),Ins(5,0,(1,)),Ins(6,0,(2,3)),Ins(6,0,(3,2,3)),Ins(7,0,(0,5,4)))
    M=Program.make(BASE,1,3,(1,1),I,(6,1));assert Program.read(M.wire(),BASE)==M
    W=tuple(bytes(x)for n in range(1,5)for x in product((0,1),repeat=n));D=tuple((w,1)for w in W);A=Architecture(BASE,D,base,1,3,((1,1),));R=signatures(A,M);Q=A.raw(R,(1,1));assert Q==A.replay(M)
    E,S=compile_model(M,base,0,state_cap=64)
    assert all(prefix(E,w)==prefix_probability(M,w,base)for w in W)
    for n in range(1,5):assert sum(prefix(E,w)for w in W if len(w)==n)==1
    n=0;work=0
    for degree in range(5):
        C,Z=coefficients(A,R,degree);work+=Z['named_state_updates']
        for g in (F(1,4),F(1,2),F(3,4)):
            a,b=envelope(C,g);q=A.raw(R,(g.denominator-g.numerator,g.numerator));assert a<=q<=b
            if degree==4:assert a==q==b
            n+=1
    return dict(actual_wire_bytes=len(M.wire()),arity=[2,3],prefix_controls=len(W),weighted_automaton=S,marked_bounds=n,marked_named_updates=work)

def neutral_memory_control():
    P=hidden();Q=Program.make(BASE,1,1,(1,1),(Ins(3,0),Ins(5,0,(0,))),(1,0));w=bytes([0,1]);A=Architecture(BASE,((w,1),),base,1,1,((1,1),))
    C,_=coefficients(A,signatures(A,P),2);D,_=coefficients(A,signatures(A,Q),2)
    assert C[0][0][1]==D[0][0][1]and C[0][0][2]!=D[0][0][2]
    return dict(toggle_coefficients=C[0][0],keep_coefficients=D[0][0],same_first_order=True,second_order_separates=True)

if __name__=='__main__':
    t=perf_counter();S=dict(fit=fit_control(),variable_span=variable_span_control(),neutral_memory=neutral_memory_control(),seconds=perf_counter()-t,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='constructed source-only, no natural fit/heldout; gate fixed in architecture control')
    print(json.dumps(S,default=str,indent=2))
