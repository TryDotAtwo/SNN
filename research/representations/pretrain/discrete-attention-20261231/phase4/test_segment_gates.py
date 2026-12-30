from fractions import Fraction as Q
from itertools import product
from segment_adapter import Online,bytes_proposed
from segment_gates import *
def test_gates():
    checks=0
    for n in range(1,7):
      for xx in product((0,1),repeat=n):
       d=bytes(xx);refs=[None if not i else (d[:i] if d[i-1] else bytes([1,0])) for i in range(n)]
       starts=[max([j for j in range(i+1) if j==0 or (j>0 and d[j-1]==1)]) for i in range(n)]
       b=[Q(2,3) if x else Q(1,3) for x in d]
       for mode in MODES:
        rows=make_events(d,b,refs,starts,mode);recs=[[(t,e,c,key(d,t,1,True,k)) for t,e,c,k in rows]]
        kp={key(d,i,1,True,starts[i]==i): (i%3)+1 for i in range(n) if i%3!=2}
        by=bytes_proposed(d,refs,starts,mode) if mode!='segment' else None;run=Online();ll=Q(1)
        for i,x in enumerate(d):
            k=key(d,i,1,True,starts[i]==i);g=Q(kp.get(k,0),4)
            r=refs[i] if by is None else None if by[i] is None else bytes([by[i]])
            ll*=run.observe(x,b[i],r,g)/b[i]
        assert abs(joint(recs,kp,4)-math.log(ll))<1e-12
        if kp:assert unpack(pack(mode,1,True,4,kp))==(mode,1,True,4,kp)
        checks+=1
    return checks
