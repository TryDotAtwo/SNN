from normalized_ticket_offers import *
from neutral_grid_lattice_adapter import problem
from neutral_donor_grid import Plan
from neutral_donor_grid_test import base
from donor_role_key import role_canonical
from random import Random
from time import perf_counter
import resource,json

def compare(P,Q,C,t,cap):
    b=None;v=None;n=0
    # One-byte hard-cap ordinary domain; all specials evaluated separately.
    W=set(range(Q.low,128))|set(C.special)|{Q.old}
    for x in W:
        if x<Q.low or C.price(x)>cap:continue
        z=bag_add(Q.neg(x),constant(8*(C.price(x)-P.bytes)));n+=1
        if v is None or cmp(z,v)<0:b,v=x,z
    assert(t is None)==(b is None)
    if t is not None:
        z=bag_add(Q.neg(t),constant(8*(C.price(t)-P.bytes)));assert cmp(z,v)==0
    return n

def finite_controls():
    r=Random(7);N=0;n=0;far=0
    for j in range(30):
        # J=0 or strictly below exposed invocation total, no fake root cap.
        C0={0:r.randrange(1,12)};a=r.randrange(1,6);d=r.randrange(1,15);m=F(r.randrange(1,9))
        h=F(r.randrange(0,10),10);J={0:m*h}
        special=r.choice((r.randrange(0,128),128**4+3));fixed=9
        def fee0(v):return fixed+(1 if v==special else 1+ul(v))
        M=Mode(fixed,lambda c,v:fee0(v)-fixed,lambda V:0,lambda E:0,'actual ULEB + default')
        P=Problem(C0,J,((d,{0:a},m),),(M,),M.price(C0));Q=Coordinate(P,0);C=PlateauPrice(lambda v:fee0(v),(special,),fixed+1)
        cap=fixed+2;t,A,S=offer(Q,C,cap);assert S['complete']
        N+=compare(P,Q,C,t,cap);n+=1;far+=special>=128**4
    return dict(cases=n,all_ordinary_tickets=N,far_special=far)

def monotone():
    # J=N finite gain asymptote; no physical max supplied. Code charge
    # derives finite widths even though optimum raw t tends infinity.
    M=Mode(5,lambda c,v:ul(v),lambda V:0,lambda E:0);C0={0:1};cases=[]
    for m in (F(10),F(100),F(10000)):
        P=Problem(C0,{0:m},((1,{0:1},m),),(M,),M.price(C0));Q=Coordinate(P,0);C=PlateauPrice(lambda v:M.price({0:v}),(),5)
        t,S,R=offer(Q,C);assert R['complete']and R['root']is None and t>0
        # Every ordinary ULEB tier monotone raw; independently test
        # endpoints up to actual computed bound and next tier.
        z=bag_add(Q.neg(t),constant(8*(C.price(t)-P.bytes)))
        h=127;n=0;U=R['scanned_max']
        while h<=U:
            a=bag_add(Q.neg(h),constant(8*(C.price(h)-P.bytes)));assert cmp(z,a)<=0
            n+=1;h=(h+1)*128-1
        # Next fee tier excluded by asymptote+anchor physical bound.
        assert cmp(z,bag_add(minus(Q.asymptote()),constant(8*(C.price(h)-P.bytes))))<=0
        cases.append(dict(mass=str(m),selected=t,actual_fee=C.price(t),plateaus=n,ordinary_max_bits=R['ordinary_max'].bit_length(),scanned_max_bits=U.bit_length()))
    return cases

def huge_root():
    # Exact derivative root near 2^64, not enumerating ticket grid.
    a=1<<64;M=Mode(5,lambda c,v:ul(v),lambda V:0,lambda E:0)
    P=Problem({0:1},{0:F(a-1,a)},((1,{0:1},F(1)),),(M,),6)
    Q=Coordinate(P,0);C=PlateauPrice(lambda t:M.price({0:t}),(),5)
    t,A,S=offer(Q,C);assert S['complete']and S['root']==(a-2,a-1)
    return dict(root=S['root'],selected=t,offers=len(A),derivative_work=P.B.report()['by_kind']['coordinate derivative'])

def grid_actual():
    old=Model(b'U2',3,(1,1)).add(2,(Predicate(0,1,0),0,1));t=role_canonical((Predicate(0,1,0),0,1))
    docs=(b'\x00\x01\x00\x00\x01',b'\x01\x01\x00\x01',b'\x00\x00\x00\x01')
    L=Ledger(docs,old,base,weights=(120,150,110));P=Plan(L,3,t);X=P.neutral
    E=problem(P,X,P.posterior(X),range(X.size));N=0;result=[]
    for c in E.current:
        Q=Coordinate(E,c);C=grid_price(X,c);cap=C.fixed_floor+1
        T,A,S=offer(Q,C,cap);assert S['complete'];N+=compare(E,Q,C,T,cap)
        for v in A:
            Y=X.replace({c:v})
            assert C.price(v)==len(Y.wire())
            q=P.auxiliary(X,Y,P.posterior(X))
            if q is not None:assert cmp(Q.neg(v),minus(q))==0
        result.append(dict(cell=c,selected=T,offers=len(A),actual_fee=None if T is None else C.price(T)))
    return dict(direct=N,results=result)

if __name__=='__main__':
    s=perf_counter();a=finite_controls();b=monotone();c=huge_root();d=grid_actual();print(json.dumps(dict(finite=a,asymptote=b,huge=c,grid=d,total_seconds=perf_counter()-s,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
