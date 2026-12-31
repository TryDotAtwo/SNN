"""Source-only compact streaming PAC acquisition controls."""
from path_action_stream import *
from compact_occupancy import CompactOccupancy
from path_action_pair import pair_bank
from random import Random
import json,resource

def fixture():
    base=b'base';f=b'f';g=b'g';q=b'q';M=Model(base,2,{f:1,g:1},1,(0,1));fee=len(M.wire())-len(base);n=1
    while F(3,2)**(2*n)<=1<<(8*fee):n+=1
    rows=[]
    for a,b in product((0,1),repeat=2):
        p=((f,)if a else())+((g,)if b else());rows.append(((1,1),a^b,((1,p),(1,p[::-1])),n))
    for i in range(50):
        k=b'd'+str(i).encode();rows.extend([((1,1),0,((1,(k,q)),),1),((1,1),1,((1,(q,k)),),1)])
    return Data(rows,2),M,n

def stream_control():
    D,M,n=fixture();C=CompactOccupancy(D);cap=len(C.key(D.signature(M.actions)))+len(actionwire(M.actions))
    X,s,J=stream_fit(D,M.base,(1,),C,bank_bytes_cap=cap,cache_bytes_cap=2*cap,pairs_first=True)
    assert J['complete']and J['full_complete'] and s==D.replay(M) and s>1 and J['peak_batch_encoded_payload_bytes']<=cap
    Q,r,H=stream_fit(D,M.base,(1,),C,bank_bytes_cap=cap,cache_bytes_cap=0,pairs_first=True,pair_cap=1)
    assert not H['complete'] and H['universal_raw_gain_bits_upper']>=0
    return dict(key_plus_action_cap=cap,exact_positive=True,stream=J,partial_positive=r>1,partial=H,compact_named=C.named)

def profile_control():
    rng=Random(91);K=(b'a',b'b',b'c',b'd');rows=[]
    for i in range(12):
        p=tuple(rng.choice(K)for _ in range(i%5+1));q=tuple(rng.choice(K)for _ in range((i+2)%5+1));rows.append(((i%3+1,2,3),i%3,((F(2,3),p),(F(1,3),q)),30+i))
    D=Data(rows,3);C=CompactOccupancy(D);B=Budget();P=ObservedProfiles(D,B);checks=0
    S0=[0,(1<<len(D.paths))-1]+[rng.randrange(1<<len(D.paths))for _ in range(25)]
    for S in S0:
        E=D.occupancy(S);T=[Counter()for _ in range(D.C)]
        for (b,y,I,n),e in zip(D.obs,E):
            if e:T[y][b[y],e]+=n
        assert P.profile(C.groups(C.key(S)),B)==T;checks+=1
    A={b'a':1,b'c':3};S=D.signature(A);T=P.profile(C.groups(C.key(S)),B);D0,E=as_data(D.C,T);X,s,J=onebit(T,D0,A,b'B',B,F(0));ref=max(D.replay(Model(b'B',D.C,A,1,tuple(int(i==j)for i in range(D.C))))for j in range(D.C));assert s==ref
    L=Ledger(D,Budget());J=pair_join(D,b'B',L);assert set(priority_pairs(J,L))==set(J.pairs());return dict(exact_profiles=checks,profile_methods=dict(P.calls),onebit_exact=True,priority_pair_set_equal=True)

if __name__=='__main__':
    t=perf_counter();R=dict(stream=stream_control(),profile=profile_control());R['seconds']=perf_counter()-t;R['peak_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;print(json.dumps(R,sort_keys=True))

