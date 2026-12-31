"""Exact source-only PAC1 pair join controls, no corpus."""
from path_action_pair import *
from random import Random
import json,resource

def stationary():
    base=b'base';f=b'f';g=b'g';q=b'q';seed=Model(base,2,{f:1,g:1},1,(0,1));fee=len(seed.wire())-len(base);n=1
    while F(3,2)**(2*n)<=1<<(8*fee):n+=1
    rows=[]
    for a,b in product((0,1),repeat=2):
        p=((f,)if a else())+((g,)if b else());rows.append(((1,1),a^b,((1,p),(1,p[::-1])),n))
    # Each unrelated key has nonzero path residuals but zero marginal
    # action credit; order can encode its two labels, too little to pay.
    for i in range(50):
        k=b'd'+str(i).encode();rows.extend([((1,1),0,((1,(k,q)),),1),((1,1),1,((1,(q,k)),),1)])
    D=Data(rows,2);L=Ledger(D,Budget());assert all(v==0 for v in L.u.values())
    t=perf_counter();B=Budget();A,J=pair_bank(D,base,B,method='join');at=perf_counter()-t;aw=B.work
    t=perf_counter();Q=Budget();X,H=pair_bank(D,base,Q,method='direct');dt=perf_counter()-t
    assert J['complete']and H['complete']and set(A)==set(X) and all(len(A[e][0])==len(X[e][0])for e in A)
    M,s,R=fit_bank(D,base,(1,),A,J,B);assert R['complete']and s>1 and set(M.actions)=={f,g}
    assert D.replay(Model.read(M.wire(),base,2))==s
    return dict(keys=len(D.keys),distinct_paths=len(D.paths),obs=len(D.obs),all_single_action_gradients_zero=True,repeat_count=n,actual_wire=len(M.wire()),selected_actions={k.hex():v for k,v in M.actions.items()},tickets=M.tickets,join=J,direct=H,join_seconds=at,direct_seconds=dt,join_work=aw,direct_work=Q.work,retained_occupancies=len(A),score_positive=True,fit=R)

def random_control():
    rng=Random(91);K=(b'a',b'b',b'c',b'd');rows=[]
    for i in range(12):
        p=tuple(rng.choice(K)for _ in range(i%7+1));r=tuple(rng.choice(K)for _ in range((i+2)%5+1));rows.append(((i%3+1,2,3),i%3,((F(2,3),p),(F(1,3),r)),30+i))
    D=Data(rows,3);L=Ledger(D,Budget());n=0
    for i,j in combinations(range(len(D.keys)),2):
        f,g=D.keys[i],D.keys[j];I=tuple(sorted(set(D.last[i])&set(D.last[j])))
        for(a,b),S in L.pair(i,j,I).items():assert S==D.signature({f:a,g:b});n+=1
    A,J=pair_bank(D,b'B',Budget(),method='join');X,H=pair_bank(D,b'B',Budget(),method='direct')
    assert J['complete']and H['complete']and set(A)==set(X) and all(len(A[e][0])==len(X[e][0])for e in A)
    return dict(direct_endpoint_signatures=n,nonstationary_retained=len(A),join=J['join'])

if __name__=='__main__':
    t=perf_counter();R=dict(stationary=stationary(),random=random_control());R['seconds']=perf_counter()-t;R['peak_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;print(json.dumps(R,sort_keys=True))

