import categorical as cat
import random,itertools,math,json
r=random.Random(641)
def comps(n,k):
    if k==1:
        yield (n,);return
    for i in range(n+1):
        for s in comps(n-i,k-1):yield (i,)+s
cases=0;err=0;opts=0
for trial in range(100):
    V=r.randint(2,4);den=r.randint(2,6);rows=[]
    for i in range(r.randint(1,8)):
        p=[r.randint(1,23) for _ in range(V)];q=[r.randint(1,23) for _ in range(V)];y=r.randrange(V)
        rows.append((y,p[y]/sum(p),q[y]/sum(q)))
    for use in (True,False):
        ref=-float('inf')
        for m in comps(den-1,V+1+int(use)):
            m0=m[0]+1;mq=m[1] if use else 0;ms=m[1+int(use):]
            ref=max(ref,math.fsum(math.log((m0*p+mq*q+ms[y])/den) for y,p,q in rows));opts+=1
        gain,(m0,mq,ms)=cat.optimum(rows,den,use);got=math.fsum(math.log((m0*p+mq*q+ms.get(y,0))/den) for y,p,q in rows)
        assert m0>=1 and m0+mq+sum(ms.values())==den and abs(got-ref)<1e-12
        err=max(err,abs(got-ref));cases+=1
print(json.dumps(dict(cases=cases,options=opts,worstabs=err)))