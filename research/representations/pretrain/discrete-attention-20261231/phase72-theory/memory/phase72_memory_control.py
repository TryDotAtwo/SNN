"""One necessary source-only latent endpoint/control case. Public
relation class composition and identity-sensitive repeated edge alias
in the same typed finite operator bank; no corpus or target fit."""
from fractions import Fraction as F
from itertools import product
from hashlib import sha256
from base64 import b64encode
from time import perf_counter
from phase72_memory import Bank,Kernel,coarsest,singleton,quotient_bank,Cell,Edge,Root,Forest,Compiler,quotient_forest,compare,factors,Event,certified_menu,MomentRule,resource_moments,fixed_subset_mass
import json,resource
def make(variant):
    S=(4,4,2)
    # Type0: two public relation classes, two arbitrary internal tags.
    # Type1: private edge identity matters. Type2: endpoint condition.
    leaf=Kernel((),0,((F(3,8),F(3,8),F(1,8),F(1,8)),))
    R=[]
    for x,y in product(range(4),repeat=2):
        z=(x//2)^(y//2);p=F(3,4)if variant else F(1)
        R.append(tuple((p if k//2==z else 1-p)/2 for k in range(4)))
    op=Kernel((0,0),0,tuple(R))
    ident=Kernel((),1,((F(1,4),)*4,))
    R=[]
    for x,y in product(range(4),repeat=2):
        q=(F(3,4)if x==y else F(1,4))if variant else F(x==y)
        R.append((1-q,q))
    cmp=Kernel((1,1),2,tuple(R))
    return Bank(S,(leaf,op,ident,cmp),(F(2 if variant else 1,3),F(1 if variant else 2,3)))
def forest():
    # One path posterior mixture over two/three relation compositions;
    # conditional disjoint weights sum1. Repeated cell occurrences
    # in separate slots represent independent semantic draws.
    C=(Cell(0,(Edge((),(),0),)),
       Cell(0,(Edge((0,0),(0,1),1),)),
       Cell(0,(Edge((1,0),(0,1),1),)),
       Cell(1,(Edge((),(),2),)),
       Cell(2,(Edge((3,),(0,0),3),)),  # single shared edge, diagonal
       Cell(2,(Edge((3,3),(0,1),3),)))# independent edge occurrences
    E=((Root(1,(0,0,1,1),0),Root(2,(0,0,1,1),1)),(Root(4,(0,1)),),(Root(5,(0,1)),))
    return Forest(C,E)
def run():
    t=perf_counter();moments=verify_resources();M=tuple(make(i)for i in(0,1));W=tuple(m.wire()for m in M);M=tuple(Bank.load(w)for w in W);C=forest()
    P=C.observed(M[0]);Q,ref=coarsest(M,P);assert tuple(max(p)+1 for p in Q)==(2,4,2)
    V=tuple(C.original(m)for m in M);E=tuple(x[0]for x in V)
    assert E[0][1:]==(F(1),F(1,4))and E[1][1:]==(F(3,4),F(3,8))
    # Noncongruent coarse partition: alias diagonal exact despite all
    # private values being grouped; independent pair honest uncertainty.
    A=Compiler(C,M,P);a0,L0,r0=A.evaluate(0);d1,L1,r1=A.edit(a0,1)
    b1,T1,s1=A.evaluate(1);assert L1==T1 and all(d1.get(i,a0[i])==b1[i]for i in range(len(a0)))
    assert L0[0][1]==L0[1][1]==1 and L0[0][2]==0 and L0[1][2]==1
    assert L1[0][1]==L1[1][1]==F(3,4)and L1[0][2]==F(1,4)and L1[1][2]==F(3,4)
    # Coarsest quotient preserves all declared event probabilities.
    B=Compiler(C,M,Q);v0,J0,z0=B.evaluate(0);u1,J1,z1=B.edit(v0,1)
    for p,o in zip((J0,J1),E):assert p[0]==p[1]==o and p[2]==(1,1,1)
    QM=tuple(quotient_bank(m,Q)for m in M);QF=quotient_forest(C,M[0],Q);QW=tuple(m.wire()for m in QM)
    assert tuple(QF.original(Bank.load(w))[0]for w in QW)==E
    # Only named tuple cap from actual coarse plan: zero consumes no
    # semantic combinations (all edge masses route to complete sets).
    # Full positive fallback, no lost syntax normalizer.
    H=Compiler(C,M,Q,max_tuples=0,max_row_entries=0);h=tuple(H.evaluate(i)[1]for i in range(2))
    for p,o in zip(h,E):assert all(l<=x<=u for l,x,u in zip(p[0],o,p[1]))and p[2]==(1,1,1)
    # Adjoint is only to effective varying abstract row coefficients,
    # not a derivative through minimum/union projection.
    grad,g=B.adjoint(v0.__getitem__)
    # Full actual bank price for same external source grammar/observer;
    # three events considered one finite menu. Exact compare once.
    D=tuple(Event(bytes([i]))for i in range(3))
    vals=[factors(x,D,len(w))for x,w in zip(E,QW)];sgn,bits=compare(vals[0],vals[1]);win,proof=certified_menu(tuple((x,x)for x in E),QW,(1,1,1));assert win==0 and sgn==1
    result=dict(scope="SOURCE ONLY typed relation composition+shared alias, no raw fit",prior_weights=tuple(m.W for m in M),
        concrete_mass=E,direct=tuple(x[1]for x in V),coarse_partition=P,common_partition=Q,refinement=ref,
        coarse=dict(bounds=(L0,L1),compile=A.report(),base=r0,edit=r1,full_revalue=s1),
        exact=dict(bounds=(J0,J1),compile=B.report(),base=z0,edit=z1,adjoint=g,varying_gradient_lanes=len(grad)),
        cap=dict(bounds=h,compile=H.report()),bank_bytes=tuple(map(len,W)),quotient_bank_bytes=tuple(map(len,QW)),
        bank_sha=tuple(sha256(w).hexdigest()for w in W),quotient_sha=tuple(sha256(w).hexdigest()for w in QW),
        quotient_b64=tuple(b64encode(w).decode()for w in QW),paid_order=sgn,score_ratio_width=bits,
        standalone_resource_checks=moments,certified_menu=proof,seconds=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(result,default=str))

def verify_resources():
    # Prior fixed source-only syntax rates and two operation semantics.
    # The expected number of invocations is unchanged; output width
    # moments can change radically under the same proper syntax law.
    out=[]
    for g in (1,2):
        R=(MomentRule(0,F(309,617),(),1,()),
           MomentRule(0,F(106,617),(0,0),0,(1,1)),
           MomentRule(0,F(202,617),(0,),0,(g,)))
        z=resource_moments(1,R);assert z['calls']==(F(617,203),)
        width=z['first'][0]+1
        second=z['second'] if z['second']=="infinite"else z['second'][0]+2*z['first'][0]+1
        out.append((width,second))
    assert out==[(F(512,203),F(66808142,8365427)),(F(310),"infinite")]
    # Small independent proof-witness unit for the fixed model,
    # not an input family sweep or performance experiment.
    raw=b'+*1.+*01.+*01.!Z11' # indexed weights 1,2,2, target3
    exact=fixed_subset_mass(raw)
    expected=F(2,(1<<7)*3**8)
    assert exact==(expected,expected)
    lo,hi=fixed_subset_mass(raw,2);assert lo==0 and hi>=expected
    refused=fixed_subset_mass(raw,max_states=0);assert refused==(0,expected*4)
    return dict(width_moments=out,fixed_model_correct_mass=expected,fixed_model_residue2_upper=hi,fixed_model_refusal=refused)
if __name__=='__main__':run()
