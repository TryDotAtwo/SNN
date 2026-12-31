"""Source-only directional recurrent-context representation control."""
from donor_role_key import *
from itertools import product
from time import perf_counter
import resource,json

def run():
    s=perf_counter();A=(0,1);base=lambda h,y:F(1,2)if y in A else F(0)
    old=Model(b'U2',1,(1,1));p=Predicate(0,1,0)
    t=equality_rectangle((p,-1,0),(p,0,-1))
    true=RoleModel(old,((2,t),))
    cap=len(true.wire());h=bytes((0,1,0));y=1
    H=observer_prefix(true,h,base,A);q=observer_prefix(true,h+bytes((y,)),base,A)/H
    # With this recurrent two-profile causal vocabulary, any nonnegative
    # same-map equality bank gives w(A,A)>=w(A,B). Query A has one A
    # donor emitting1 and two B donors emitting0; hence q1>=5/12.
    assert q==F(9,28)
    delta=F(5,12)-q;assert delta==F(2,21)
    margin=2*H*delta**2;mass=8*(cap-len(old.wire()))//margin+1
    docs=tuple(map(bytes,product(A,repeat=4)))
    W=tuple(mass*observer_prefix(true,w,base,A)for w in docs);assert sum(W)==mass
    L=Ledger(docs,old,base,(p,),weights=W);R=RoleRep(L)
    start=perf_counter();M,S=fit_role(L,byte_cap=cap,head_cap=1,ticket_max=3);elapsed=perf_counter()-start
    assert S['complete']and isinstance(M,RoleModel)
    # Independent complete actual syntax family under the declared fee,
    # generic two role-profile tree and all alias/off leaves, ticket1..3.
    best=L.oldpaid;N=0
    for u in range(1,4):
        Q=[Partial((-2,)*R.count,(R.full,),b'',0,u,u)]
        while Q:
            P=Q.pop()
            if R.header(1)+ul(u)+len(P.prefix)+len(P.pending)>cap:continue
            if P.pending:Q.extend(children(R.splitter,P));continue
            X=R.make((P,));z=Counter()
            for w,m in zip(docs,W):atom(z,observer_prefix(X,w,base,A)*2**len(w),m)
            z=fee(z,len(X.wire()));N+=1
            if cmp(z,best)>0:best=z
    value=fee(R.raw(R.admitted(M)),len(M.wire()));assert cmp(best,value)==0
    T=R.raw(R.admitted(M));T0=L.oracle();assert cmp(T,T0)<=0
    for w in docs:
        if cmp(T,T0)==0:assert observer_prefix(M,w,base,A)==observer_prefix(true,w,base,A)
    # Independent raw normalization complete all words at each horizon.
    for n in range(1,5):assert sum(observer_prefix(M,bytes(x),base,A)for x in product(A,repeat=n))==1
    # Whole symmetric family certificate via the witness (any number or
    # ticket, but same *declared* recurrent context signature).
    cert=mass*margin-8*(cap-len(old.wire()));assert cert>0
    return dict(source_docs=len(docs),population_mass=int(mass),true_bytes=cap,selected_bytes=len(M.wire()),wire_hex=M.wire().hex(),head=repr(M.heads),target_q=str(q),symmetric_q_lower='5/12',witness_prefix_mass=str(H),per_mass_KL_lower=str(margin),paid_advantage_vs_all_symmetric_lower=str(cert),oracle_saturated=cmp(T,T0)==0,direct_wires=N,search_seconds=elapsed,solver=S,total_seconds=perf_counter()-s,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':print(json.dumps(run(),indent=2))
