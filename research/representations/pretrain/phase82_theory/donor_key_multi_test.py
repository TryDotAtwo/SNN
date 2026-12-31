from donor_key_multi import *
from itertools import product
from random import Random
from donor_key_test import all_models
import json,resource
from time import perf_counter

def local_control():
    r=Random(72);cases=0;charged=0;vertices=0;combos=0
    for k in range(180):
        G=r.randrange(1,6);d={p:r.randrange(1,8)for p in range(G)};N=Counter({p:F(r.randrange(8),r.randrange(1,7))for p in range(G)})
        q=r.randrange(G);den=lambda m:sum(d[p]for p in bits(m));P=[]
        for j in range(r.randrange(1,4)):
            lab=tuple(r.randrange(-2,3)for p in range(G))
            l=r.choice((1,125,127,128));h=l+r.randrange(1,4)
            P.append(Partial(lab,(),b'',3,l,h))
        # Enumerate every local allowed subset and integer ticket.
        # Width budget chosen from min/max actual offered bytes.
        W=r.randrange(sum(ul(p.lo)for p in P),sum(ul(p.hi)for p in P)+1)
        S=[]
        for p in P:
            C,U,I=scenarios(p,q);D=set()
            if I:
                for u in range(p.lo,p.hi+1):D.add((0,F(0),ul(u)))
            for m in C:
                O=U&~m
                for a in range(1<<G):
                    if a&~O:continue
                    z=m|a
                    for u in range(p.lo,p.hi+1):D.add((u*den(z),u*sum(N[i]for i in bits(z)),ul(u)))
            S.append(tuple(D))
        x=F(r.randrange(1,9),r.randrange(1,4));d0=r.randrange(1,9);v=F(0)
        for J in product(*S):
            if sum(z[2]for z in J)>W:continue
            combos+=1;v=max(v,(x+sum(z[1]for z in J))/(d0+sum(z[0]for z in J)))
        stat=Counter();w=local_joint(x,d0,P,q,N,den,W,Budget(),True,stat)
        assert v==w,(v,w,P)
        charged+=stat['charged_rows'];cases+=1
    return dict(local_cases=cases,charged=charged,enumerated_choices=combos)

def joint_control():
    A=(0,1);base=lambda h,y:F(1,2)if y in A else F(0)
    old=Model(b'U2',1,(1,1));pred=Predicate(0,1,0)
    # Two distinct class-specific boosts, no learned path supplied. Explicit
    # 2-bit candidate ticket menu (not all 1-byte ULEBs).
    true=old.add(1,(pred,0,-1)).add(2,(pred,-1,0))
    docs=tuple(map(bytes,product(A,repeat=4)))
    W=tuple(observer_prefix(true,w,base,A)for w in docs)
    assert sum(W)==1
    cap=len(true.wire())
    L=Ledger(docs,old,base,(pred,),weights=W)
    all1=tuple(X for u in range(1,4)for X,P in all_models(L,u,cap))
    # Exhaustive direct one-head raw optimum in declared low-bit menu;
    # positive population entropy gap justifies mass amplitude.
    best=L.oldraw
    for X in all1:
        R=L.raw(L.labels(X.heads[-1][1]),X.heads[-1][0])
        if cmp(R,best)>0:best=R
    delta=bag_add(L.oracle(),minus(best));lo,hi=enclosure(delta,40)
    assert lo>0
    # Exact population raw gap times mass covers the entire two-head fee.
    m=8*(cap-len(old.wire()))//lo+1
    L=Ledger(docs,old,base,(pred,),weights=tuple(z*m for z in W))
    s=perf_counter();M,st=fit_multi(L,cap,2,3);t=perf_counter()-s
    assert st['complete']
    opt=L.oldpaid;N=0
    for X in all1:
        u,U=X.heads[-1];P=(u,L.labels(U))
        z=fee(multi_raw(L,(P,)),len(X.wire()))
        N+=1
        if cmp(z,opt)>0:opt=z
        for Y in all1:
            v,T=Y.heads[-1];Q=X.add(v,T)
            if len(Q.wire())>cap:continue
            k=(v,L.labels(T));z=fee(multi_raw(L,(P,k)),len(Q.wire()))
            N+=1
            if cmp(z,opt)>0:opt=z
    q=tuple((u,L.labels(t))for u,t in M.heads[len(old.heads):])
    z=fee(multi_raw(L,q),len(M.wire()))
    assert cmp(z,opt)==0 and len(M.heads)==2
    assert cmp(multi_raw(L,q),L.oracle())==0
    for w in docs:assert observer_prefix(M,w,base,A)==observer_prefix(true,w,base,A)
    V,U=fit_multi(L,cap,2,3,boxes=1);assert F(U['upper_bits'])>=enclosure(opt)[0]
    return dict(source_documents=len(docs),population_mass=int(m),one_head_raw_gap=tuple(map(str,enclosure(delta,40))),direct_wires=N,selected_bytes=len(M.wire()),wire_hex=M.wire().hex(),heads=repr(M.heads),exact_search_seconds=t,solver=st,paid_gain=tuple(map(str,enclosure(bag_add(z,minus(L.oldpaid))))))

def expressive():
    A=tuple(range(4));base=lambda h,y:F(1,4)if y in A else F(0)
    old=Model(b'U4',1,(1,1));true=old.add(1,(Predicate(2,1,0),0,1)).add(2,(Predicate(2,1,1),0,1))
    h=bytes((0,1,2,3,0));m=observer_prefix(true,h,base,A)
    Q=[observer_prefix(true,h+bytes((y,)),base,A)/m for y in (1,2,3)]
    assert len(set(Q))==3
    # Each y=1/2/3 has exactly one eligible length-one donor. Any one
    # equality head (arbitrary key and ticket) has at most two weights;
    # after smooth base and fixed gate at least two Q'_y coincide.
    gap=min(abs(x-y)for x in Q for y in Q if x!=y)
    return dict(history=list(h),distinct_target_probs=tuple(map(str,Q)),one_head_min_TV=str(gap/2),per_mass_KL_bits_lower=str(m*gap*gap/2))

if __name__=='__main__':
    s=perf_counter();a=local_control();print('local',a,flush=True);b=joint_control();print(json.dumps(dict(local=a,joint=b,expressive=expressive(),seconds=perf_counter()-s,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
