"""Exact finite GF(2) typed affine hull vs literal reachable-state expansion checker."""
from random import Random
from collections import deque
def addbasis(B,x):
    for k in sorted(B,reverse=True):
        if x>>k&1:x^=B[k]
    if not x:return False
    B[x.bit_length()-1]=x;return True
def lin(A,x):
    return sum(((r&x).bit_count()&1)<<i for i,r in enumerate(A))
def span(B):
    v=[0]
    for b in B.values():v+=[x^b for x in v]
    return set(v)
def hull(n,es,initial):
    H=[None]*n;work=deque()
    def put(c,x,dirs=()):
        if H[c] is None:H[c]=(x,{});changed=True
        else:changed=False
        o,B=H[c];changed|=addbasis(B,o^x)
        for d in dirs:changed|=addbasis(B,d)
        if changed:work.append(c)
    for c,x in initial:put(c,x)
    adj=[[] for _ in range(n)]
    for c,d,A,b in es:adj[c].append((d,A,b))
    while work:
        c=work.popleft();o,B=H[c]
        for d,A,b in adj[c]:put(d,lin(A,o)^b,[lin(A,u) for u in list(B.values())])
    return H
def direct(n,es,ini):
    adj=[[] for _ in range(n)]
    for c,d,A,b in es:adj[c].append((d,A,b))
    Q=list(ini);R=set(Q)
    for c,x in Q:
        for d,A,b in adj[c]:
            y=(d,lin(A,x)^b)
            if y not in R:R.add(y);Q.append(y)
    return R
def test():
    rng=Random(921);checks=0
    for r in range(1,8):
      for n in range(1,6):
       for _ in range(20):
        ed=[(rng.randrange(n),rng.randrange(n),tuple(rng.randrange(1<<r) for _ in range(r)),rng.randrange(1<<r)) for z in range(rng.randrange(n*n+1))]
        ini=[(rng.randrange(n),rng.randrange(1<<r)) for _ in range(rng.randrange(1,5))]
        H=hull(n,ed,ini);R=direct(n,ed,ini)
        for c in range(n):
            a=[x for k,x in R if k==c]
            if not a:assert H[c] is None;continue
            p=a[0];B={}
            for x in a:addbasis(B,p^x)
            o,C=H[c]
            assert {p^b for b in span(B)}=={o^b for b in span(C)}
            checks+=1
    print({'reachable_typed_hull_checks':checks})
if __name__=='__main__':test()
