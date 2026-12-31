"""Direct exact rational polynomial attention vs transformed monomial recurrent state."""
from fractions import Fraction as F
from itertools import product
from math import factorial,prod
from random import Random
def permapply(x,p,s): return tuple(s[i]*x[p[i]] for i in range(len(x)))
def kernel(q,k,S,N):
    a=F(sum(x*y for x,y in zip(q,k)),S)
    return sum(a**j/factorial(j) for j in range(N+1))
def mon(x,a):return prod(v**j for v,j in zip(x,a))
def transform(a,p,s):
    b=[0]*len(a);z=1
    for i,j in enumerate(a):b[p[i]]+=j;z*=s[i]**j
    return tuple(b),z
def test():
    rng=Random(1021);checks=0
    for r in range(1,5):
      for N in (0,2,4):
        aa=[a for a in product(range(N+1),repeat=r) if sum(a)<=N]
        for _ in range(24):
          p=list(range(r));rng.shuffle(p);s=tuple(rng.choice((-1,1)) for i in range(r));S=rng.randrange(1,5)
          T=rng.randrange(1,9);keys=[];vals=[];Z={a:(0,0) for a in aa}
          for t in range(T):
            q=tuple(rng.randrange(-2,3) for _ in range(r))
            a=[sum(F(qj)*0 for qj in q),F(0)]
            for v,kv in zip(vals,keys):
                w=kernel(q,kv,S,N);assert w>0;a[0]+=w*v;a[1]+=w
            b=[F(0),F(0)]
            for e in aa:
                c=F(mon(q,e),prod(factorial(j) for j in e)*S**sum(e))
                for j in range(2):b[j]+=c*Z[e][j]
            assert a==b
            k=tuple(rng.randrange(-2,3) for _ in range(r));v=rng.randrange(-3,4);keys=[permapply(x,p,s) for x in keys+[k]];vals.append(v)
            T0={e:tuple(Z[e][j]+mon(k,e)*h for j,h in enumerate((v,1))) for e in aa}
            Z={e:tuple(z*v for v in T0[f]) for e in aa for f,z in [transform(e,p,s)]}
            checks+=1
    print({'exact_full_attention_checks':checks})
if __name__=='__main__':test()
