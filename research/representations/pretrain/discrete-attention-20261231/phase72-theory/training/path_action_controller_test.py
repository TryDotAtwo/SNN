"""Source-only exact joint path action/readout controls; no corpus."""
from path_action_controller import *
from random import Random
import json,resource

def bank_compare(D,allow_reset=True):
    t=perf_counter();B=Budget();A,J=action_bank(D,B,allow_reset=allow_reset,method='algebra');at=perf_counter()-t;aw=B.work
    t=perf_counter();Q=Budget();X,H=action_bank(D,Q,allow_reset=allow_reset,method='direct');dt=perf_counter()-t
    assert J['complete']and H['complete']and set(A)==set(X)
    assert all(len(A[e][0])==len(X[e][0])for e in A)
    return A,J,B,dict(algebra_seconds=at,direct_seconds=dt,algebra_named_work=aw,direct_named_work=Q.work,occupancy_classes=len(A),direct_assignments=H['direct_assignments'])

def joint_xor():
    base=b'base';f=b'f';g=b'g';u=b'long_f_'+b'x'*30;v=b'long_g_'+b'y'*30;d=b'd';h=b'h'
    M=Model(base,2,{f:1,g:1},1,(0,1));fee=len(M.wire())-len(base);n=1
    while F(3,2)**(2*n)<=1<<(8*fee):n+=1
    rows=[]
    for a,b in product((0,1),repeat=2):
        middle=((f,u)if a else())+((g,v)if b else())
        p=(d,d)+middle+(h,h);q=(h,h)+middle+(d,d)
        rows.append(((1,1),a^b,((1,p),(1,q)),n))
    D=Data(rows,2);zero=0
    for k in D.keys:
        for a in(1,2,3):
            A={k:a};e=D.occupancy(D.signature(A));u0,G=occupancy_upper(D,e,A,base,Budget());assert max(G)<=0;zero+=1
    B0,J,B,H=bank_compare(D)
    X,s,R=fit_bank(D,base,(1,),B0,J,B);assert R['complete']and s>1
    assert D.replay(Model.read(X.wire(),base,2))==s
    # Exact direct whole one-bit readout comparator for every minimum
    # occupancy representative already established by all 4^M maps.
    best=F(1)
    for e,(w,A)in B0.items():
        for T in((1,0),(0,1)):best=max(best,D.replay(Model(base,2,A,1,T)))
    assert s==best
    # Action-only and readout-only exactly base, all single-key whole
    # continuous readout gradients nonpositive, learned joint strict.
    assert Model(base,2,X.actions).wire()==base and Model(base,2,{},1,X.tickets).wire()==base
    return dict(keys=len(D.keys),distinct_paths=len(D.paths),observations=len(D.obs),repeat_count=n,derived_seed_fee=fee,single_action_zero_credit=zero,actual_wire=len(X.wire()),selected_actions={k.hex():a for k,a in X.actions.items()},tickets=X.tickets,paid_ratio_num_bits=s.numerator.bit_length(),paid_ratio_den_bits=s.denominator.bit_length(),bank_comparison=H,learner=R)

def mixed():
    q=Random(90);K=(b'a',b'b',b'c',b'd');rows=[];A={b'a':1,b'b':2,b'c':3}
    for j in range(8):
        p=tuple(q.choice(K)for _ in range(j%5+1));r=tuple(q.choice(K)for _ in range((j+2)%5+1));rows.append(((2,3),endpoint(p,A),((1,p),(2,r)),j+1))
    D=Data(rows,2);bank,J,B,H=bank_compare(D);assert any(F(1,3)in e or F(2,3)in e for e in bank)
    # Permutation-only sector exact separately, no claim other actions absent.
    P,Q,C,E=bank_compare(D,False)
    return dict(full=H,permutation=E,algebra_skeletons=J['skeletons'],shadow_pruned=J['shadow_pruned'])

def readout_control():
    base=b'B';A={b'x':1};rows=[((1,2,3),0,((1,(b'x',)),(1,(b'y',))),14),((4,2,1),1,((2,(b'x',)),(1,(b'y',))),20),((2,1,2),2,((1,(b'x',)),),11),((1,1,1),0,((1,(b'y',)),),5)]
    D=Data(rows,3);e=D.occupancy(D.signature(A));M,s,J=best_readout(D,e,A,base,(1,2,3),Budget(),F(0));assert J['complete'];best=F(0);n=0
    for b in (1,2,3):
        for T in product(range(1<<b),repeat=3):
            if not 0<sum(T)<1<<b or not any(k&1 for k in T):continue
            X=Model(base,3,A,b,T);p=D.replay(Model.read(X.wire(),base,3));best=max(best,p);n+=1
    assert s==best
    return dict(exhaustive_rows=n,selected_bits=M.bits,tickets=M.tickets,actual_bytes=len(M.wire()),dp=J)

if __name__=='__main__':
    t=perf_counter();R=dict(joint=joint_xor(),mixed=mixed(),row=readout_control());R['seconds']=perf_counter()-t;R['peak_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;print(json.dumps(R,sort_keys=True))

