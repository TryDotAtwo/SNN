from donor_role_aux import *
from itertools import product
from random import Random
from time import perf_counter
import json,resource

def test():
    A=(0,1);base=lambda h,y:F(1,2)if y in A else F(0);r=Random(3)
    count=0;cuts=0;newknots=0;dpchecks=0;steps=0
    for j in range(10):
        docs=tuple(bytes(r.randrange(2)for _ in range(6))for i in range(3))
        old=Model(b'U2',3,(1,1))
        p=Predicate(0,1,0);q=Predicate(0,2,0)
        if j%2:old=old.add(2,(p,0,1))
        L=Ledger(docs,old,base,(p,q),weights=tuple(r.randrange(50,150)for _ in docs))
        # Two independently selected causal tests, four full-domain leaves.
        T=(p,(q,0,1),(q,2,3));query=(p,-1,0);u=r.randrange(1,4)
        X=RectangleAux(L,query,T,u)
        # Only arbitrary caller cap influences admission, not the math.
        cap=len(old.wire())+X.fixed+4
        M,S,Z=optimize_donor(X,cap)
        assert Z['complete_unrestricted']
        V=X.actual(S)
        for k in range(16):
            R={i for i in range(4)if k>>i&1}
            assert cmp(V,X.actual(R))<=0;count+=1
        cuts+=len(Z['steps']);newknots+=Z['knots']-sum(2 if t.top else 1 for t in X.terms)
        # Check exact physical fee, exact Jensen and independent observer
        # raw (only actual selected role row, no duplicate full fit).
        G=X.model(S);V0=RoleRep(L);Y=V0.raw(((u,V0.labels(G.heads[0][1])),));J=bag_add(Y,minus(L.oldraw))
        assert cmp(J,minus(bag_add(V,minus(constant(8*(len(G.wire())-len(old.wire())))))))>=0
        if M!=old:steps+=1
        donor=mask_tree(T,S)
        N,Q=optimize_query(L,donor,u,cap);assert Q['complete']
        # Independently enumerate all nonredundant causal Boolean query trees.
        z=query_rewards(L,donor,u)
        def gen(m):
            yield -1;yield 0
            for a,b,p in L.splits(m):
                for x in gen(a):
                    for y in gen(b):yield(p,x,y)
        W=None
        for t in gen(L.full):
            if 0 not in leaves(t):continue
            C=rect(L,u,t,donor)
            if len(C.wire())>L.cap(cap):continue
            Y=L.labels(t);P=fee(bag_add(*(z[i]for i,v in enumerate(Y)if v>=0)),len(C.wire())-len(old.wire()))
            if W is None or cmp(P,W)>0:W=P
            dpchecks+=1
        if W is not None:
            X=RoleModel.read(bytes.fromhex(Q['auxiliary_wire']),old);t=X.heads[0][1][1]
            Y=L.labels(t);v=fee(bag_add(*(z[i]for i,a in enumerate(Y)if a>=0)),len(X.wire())-len(old.wire()))
            assert cmp(v,W)==0
    return dict(subsets=count,cuts=cuts,new_knots=newknots,query_trees=dpchecks,accepted=steps)

if __name__=='__main__':
    s=perf_counter();q=test();print(json.dumps(dict(q,seconds=perf_counter()-s,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
