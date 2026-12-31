"""Frozen temporal CP compatibility + constructed multi-window expiry."""
from pathlib import Path
from fractions import Fraction as F
from struct import pack,unpack_from
from temporal_mixture_deploy import Decoder as Original
from temporal_deploy import Decoder
from lazy_apx_test import RAW,split_tickets
import hashlib,json,time

def multi_cp(cp):
    n,=unpack_from('<I',cp,4);m=cp[8+n:];assert m[:4]==b'APX1'
    J,=unpack_from('<H',m,4);p=6;E=[];W=[];tmp=None
    for _ in range(J):
        a,g=unpack_from('<hB',m,p);p+=3;b=None
        if g==1:b,=unpack_from('<h',m,p);p+=2
        if g in (2,3):b,=unpack_from('<I',m,p);p+=4
        k,=unpack_from('<H',m,p);p+=2
        if g==3:
            tmp=(a,g,b);b=3 # manufactured arbitrary non-dyadic expiry
        E.append((a,g,b));W.append(k)
    assert p==len(m)and tmp is not None
    E.append((tmp[0],3,11));W=split_tickets(W,255)+[1]
    z=b'APX1'+pack('<H',len(E))
    for (a,g,b),k in zip(E,W):
        z+=pack('<hB',a,g)
        if g==1:z+=pack('<h',b)
        if g in (2,3):z+=pack('<I',b)
        z+=pack('<H',k)
    return cp[:8+n]+z
def check(cp,tag):
    A=Original(cp);B=Decoder(cp,'counter');C=Decoder(cp,'postings')
    O=X=Y=0.;CHECK={0,len(RAW)//3,2*len(RAW)//3,len(RAW)-1}
    for t,y in enumerate(RAW):
        z=time.perf_counter();v,d=A.exact();k=max(range(256),key=v.__getitem__);A.observe(y);O+=time.perf_counter()-z
        z=time.perf_counter();a=B.greedy();X+=time.perf_counter()-z;assert a==k
        z=time.perf_counter();b=C.greedy();Y+=time.perf_counter()-z;assert b==k
        if t in CHECK:
            v1,d1=B.exact();v2,d2=C.exact()
            assert all(x*d1==a*d for x,a in zip(v,v1))and all(x*d2==a*d for x,a in zip(v,v2))
        z=time.perf_counter();B.observe(y);X+=time.perf_counter()-z
        z=time.perf_counter();C.observe(y);Y+=time.perf_counter()-z
        assert A.W==B.W==C.W and A.N==B.N==C.N and A.C==B.C==C.C and A.Y==B.Y==C.Y
        assert A.state==B.state==C.state
        for j,p in A.P.items():assert p.r==B.P[j].r==C.P[j].r and p.h==B.P[j].h==C.P[j].h
        for W,(n,c,h) in A.Win.items():
            assert B.age.N[1,W]=={q:i for q,i in n.items()if i}
            assert B.age.by[1,W]=={q:{z:i for z,i in a.items()if i}for q,a in c.items()if any(a.values())}
            if t in CHECK:
                for q in set(n)|set(C.age.Q):
                    a,b=C.age.hist(q,1,W);assert a==n[q] and b=={z:i for z,i in c[q].items()if i}
    return {'tag':tag,'sha256':hashlib.sha256(cp).hexdigest(),'bytes':len(cp),'experts':len(A.E),
            'windows':sorted(A.Win),'greedy_and_projective_state_checks':len(RAW),'full_law_checks':len(CHECK),
            'old_dense_sec':O,'shared_counter_sec':X,'posting_sec':Y,
            'counter_ledger':B.ledger(),'posting_ledger':C.ledger(),
            'scope':'same manufactured192B, no raw corpus; common source compilation excluded'}
def run():
    cp=Path('warpeace_temporal_full.bin').read_bytes()
    return [check(cp,'actual_frozen_temporal'),check(multi_cp(cp),'constructed_two_arbitrary_windows')]
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
