from neutral_donor_credit import *
from neutral_donor_grid_test import *
from random import Random
from time import perf_counter
import resource,json

def test():
    r=Random(95);N=0;I=0;S=0
    old=Model(b'U2',3,(2,1)).add(2,(Predicate(0,1,0),0,1))
    T=role_canonical((ROLE,(Predicate(0,1,0),0,1),(Predicate(1,1,2),0,-1)))
    for z in range(12):
        docs=tuple(bytes(r.randrange(2)for _ in range(r.randrange(2,7)))for j in range(3))
        L=Ledger(docs,old,base,weights=tuple(r.randrange(5,20)for _ in docs));P=Plan(L,2,T)
        C=neutral_credits(P,range(P.neutral.size));rows=[]
        # Coarse arc responsibilities independently reconstructed from
        # complete/censor group masses and exact old α/β. No donor posterior
        # counts fed to coarse adapter.
        for j,D in enumerate(L.D):
            V=D.suffix();a=[F(0)]*(D.n+1);a[0]=F(1);g=D.old.g
            for i,E in enumerate(D.rows):
                if not i:a[i+1]+=a[i];continue
                a[i+1]+=a[i]*(1-g);weighted=Counter();cells=defaultdict(Counter);inv={}
                q=P.q[D.pr[i]]
                for h,p,w,k,v in E:
                    weighted[k]+=w*v;cells[k][P.cell(q,p)]+=v
                A0=[]
                for k,v in weighted.items():
                    x=a[i]*g*v/D.den[i];a[k]+=x
                    # v contains common inverse span. Convert to integer
                    # matching counts using exact same observed base spans.
                    iv=2**(k-i);assert(v/iv).denominator==1
                    A0.append((int(v/iv),x*V[k]*D.weight/V[0],{c:int(b/iv)for c,b in cells[k].items()}))
                rows.append((D.den[i],{q*P.nk+k:P.count(j,i,k)for k in range(P.nk)},A0))
        R=coarse_credits(rows,range(P.neutral.size))
        assert all(a==x==y and b==u==v for c,(a,b)in C.items()for(x,y),(u,v)in[R[c]])
        N+=1
        # Deliberately widen each posterior, robust interval enclosure.
        J=[(d,Q,[(v,(x*F(9,10),x*F(11,10)),M)for v,x,M in A])for d,Q,A in rows]
        R=coarse_credits(J,range(P.neutral.size))
        assert all(x<=a<=y and u<=b<=v for c,(a,b)in C.items()for(x,y),(u,v)in[R[c]])
        I+=1
        V=direction_certificate(R)
        if V:
            G,H=priced_scale(old,T,R);assert G is not None
            d=V[0];N0=Plan(L,G.s,T);x=N0.neutral;Q=N0.posterior(x);a=N0.auxiliary(x,G,Q)
            b=F(H['certified_paid_lower'])+8*(len(G.wire())-len(old.wire()))
            # If analytic lower is positive, conversion nats→bits safely
            # improves it. A negative lower does not imply bit lower.
            if b>0:assert enclosure(a,40)[0]>=b;S+=1
    # Exact all-scale physical witness: compare against exhaustive integers
    # through derivative root and verify fee monotonic thereafter. No
    # natural data; arbitrary rational positive contrast examples.
    cases=0
    for _ in range(80):
        P={0:(F(r.randrange(1,100),r.randrange(1,8)),F(r.randrange(1,100),r.randrange(1,8))),1:(F(r.randrange(1,100),r.randrange(1,8)),F(r.randrange(1,100),r.randrange(1,8)))}
        X,Q=priced_scale(old,T,P)
        if X is None:continue
        D,G,A=direction_certificate(P);k=2 if -1 in D.values()else 1;U=Q['integer_scale_max']
        def z(s):
            M=Grid(old,s,T).replace({c:s-1+v for c,v in D.items()});v=G/s-A/(2*s*(s-k));return (v if v>=0 else 2*v)-8*(len(M.wire())-len(old.wire()))
        assert F(Q['certified_paid_lower'])==max(z(s)for s in range(k+1,U+1))
        assert z(U+1)<=z(U);cases+=1
    return dict(coarse_exact=N,interval_controls=I,certified_scales=S,scale_exhaustive=cases)
if __name__=='__main__':
    s=perf_counter();print(json.dumps(dict(test(),seconds=perf_counter()-s,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
