from fractions import Fraction as R
from itertools import product
import math
from segment_adapter import Online,full_logprob
def genc(x,mode):
    if not x:return None
    if mode==0:return x[-1:]*3
    if mode==1:return x[:max(1,len(x)//2)]
    return [None, b'\0\1', b'\1\0\1'][sum(x)%3]
def test():
    n=nc=0
    for mode in range(3):
      for g in (R(0),R(1,4),R(3,4)):
       def exact(x):
        if not x:return R(1)
        def rec(s):
            if s==len(x):return R(1)
            r=genc(x[:s],mode);w=g if r else 0
            bg=(R(1,3),R(2,3)) if sum(x[:s])%2 else (R(2,3),R(1,3))
            z=(1-w)*bg[x[s]]*rec(s+1)
            if r:
                if x[s:].startswith(r):z+=w*rec(s+len(r))
                elif r.startswith(x[s:]):z+=w
            return z
        return rec(0)
       for T in range(8):
        for xx in product((0,1),repeat=T):
            x=bytes(xx);aa=Online();z=R(1);refs=[];q=[]
            for t,b in enumerate(x):
                r=genc(x[:t],mode);refs.append(r)
                bg=(R(1,3),R(2,3)) if sum(x[:t])%2 else (R(2,3),R(1,3))
                v=aa.vector(bg,r,g);assert sum(v)==1 and v[b]==aa.observe(b,bg[b],r,g)
                q.append(bg[b]);z*=v[b];nc+=1
            assert z==exact(x);got=full_logprob(x,q,refs,g)
            assert abs(got-math.log(z))<5e-14;n+=1
    return dict(independent_prefix_scores=n,exact_streaming_probability_vectors=nc)
