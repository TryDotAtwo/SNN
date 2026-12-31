"""Source-only exact PAC1 spike/gate and continuous certificate controls."""
from path_action_spike import *
import json,resource

def exact_spike():
    base=b'B';A={b'x':1};rows=[((1,2,3),0,((1,(b'x',)),(1,(b'y',))),14),((4,2,1),1,((2,(b'x',)),(1,(b'y',))),20),((2,1,2),2,((1,(b'x',)),),11),((1,1,1),0,((1,(b'y',)),),5)]
    D=Data(rows,3);e=D.occupancy(D.signature(A));B=Budget();M,s,raw,J=spike_fit(D,e,A,base,(1,2,3,8),B);assert J['complete'];best=F(0);n=0
    for b in(1,2,3,8):
        for j in range(3):
            for k in range(1,1<<b,2):
                T=tuple(k if i==j else 0 for i in range(3));V=Model(base,3,A,b,T);p=D.replay(Model.read(V.wire(),base,3));best=max(best,p);n+=1
    assert s==best
    U,d=tangent_upper(D,e,M,raw,B);n0=0
    for b in(1,2,3):
        for T in product(range(1<<b),repeat=3):
            if not 0<sum(T)<1<<b or not any(k&1 for k in T):continue
            X=Model(base,3,A,b,T);p=D.replay(X);assert p<=U;n0+=1
    return dict(exhaustive_spike_rows=n,all_row_tangent_checks=n0,actual_bytes=len(M.wire()),selected_bits=M.bits,tickets=M.tickets,exact_adjacent=J['adjacent_exact'],tariff_finalists=J['tariff_finalists'],named_work=B.work)

def continuous():
    base=b'B';A={b'x':1};seed=Model(base,2,A,1,(0,1));fee=len(seed.wire())-len(base);n=1
    while F(27,16)**n<=1<<(8*fee):n+=1
    D=Data([((1,1),0,((1,(b'x',)),),n),((1,1),1,((1,(b'x',)),),3*n)],2);e=D.occupancy(D.signature(A));B=Budget();M,s,raw,J=spike_fit(D,e,A,base,(1,2,3,4),B);U,d=tangent_upper(D,e,M,raw,B)
    assert s>1 and d==0 and U==s and M.bits==1 and M.tickets==(0,1)
    Q={e:(actionwire(A),A)};X,q,H=fit_spike_bank(D,base,(1,2,3,4),Q,dict(complete=True),B,full=False);assert H['full_complete']and H['continuous_certified']==1 and q==s
    return dict(repeat_count=n,actual_bytes=len(X.wire()),continuous_delta=str(d),full_width_certified=H['full_complete'],full_rows_solved=H['full_rows_solved'],precision_bound=precision_bound(D),exact_paid=True)

if __name__=='__main__':
    t=perf_counter();R=dict(spike=exact_spike(),continuous=continuous());R['seconds']=perf_counter()-t;R['peak_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;print(json.dumps(R,sort_keys=True))

