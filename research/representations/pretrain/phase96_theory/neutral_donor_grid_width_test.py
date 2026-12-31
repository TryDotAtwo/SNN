"""Decision-changing physical sparse count-header and hard-cap control.
Many unobserved cells preserve FIT law but not future semantics; same full
actual structure charged. No corpus, no retuning prior controls."""
from neutral_donor_grid_test import *

def run():
    start=perf_counter();old=Model(b'U2',1,(1,1));p=Predicate(0,1,0);T=role_canonical((p,0,1))
    true=Grid(old,2,T).replace({0:4,3:0});docs=words(4)
    W=tuple(observer_prefix(true,w,base,A)for w in docs)
    # Preserve the two actual observed profiles but expose many legitimate
    # future distinct context classes; sparse table avoids product cost.
    U=T
    for x in range(2,40):U=(Predicate(0,1,x),U,x)
    U=role_canonical(U);L=Ledger(docs,old,base,(p,),weights=W);P=Plan(L,2,U)
    assert P.neutral.size==1600
    visible={q*P.nk+k for q in set(P.q)for k in set(P.k)}
    credit=neutral_credits(P,visible)
    positive=tuple(c for c,(a,b)in credit.items()if a>b)
    assert len(positive)==2 and len({c//P.nk for c in positive})==2
    s=max(certified_scale(credit,{c:1})[0]for c in positive)
    # Fixed unseen table exceptions at 126 cells initially, then both
    # positive candidate cells induce 127 ->128 canonical ULEB crossing.
    P=Plan(L,s,U);X=P.neutral.replace({c:P.neutral.default+1 for c in sorted(set(range(P.neutral.size))-visible)[:126]})
    assert cmp(P.raw(X),L.oldraw)==0 and len(X.changes)==126
    offers={c:(X.default,X.default+1)for c in positive}
    Y=X.replace({c:X.default+1 for c in positive})
    assert len(Y.changes)==128 and X.price(0)<X.price(1) and Y.price(0)<Y.price(1)
    assert ul(len(X.changes))==1 and ul(len(Y.changes))==2
    # Directed natural-log Taylor bound at selected common scale; queries
    # distinct so joint auxiliary sums. Mass covers whole actual code and
    # strict local record+header fee. No target choice given to optimizer.
    lo=[]
    for c in positive:
        a,b=credit[c];v=(a-b)/s-a/(2*s*(s-1));assert v>0;lo.append(v)
    m=max(8*(len(Y.wire())-len(old.wire()))//sum(lo),8*(max(ul(c)+ul(X.default+1)for c in positive)+1)//min(lo))+1
    L=Ledger(docs,old,base,(p,),weights=tuple(m*w for w in W));P=Plan(L,s,U);X=P.neutral.replace(dict(X.changes));Y=X.replace({c:X.default+1 for c in positive})
    Q=P.posterior(X);results=[]
    for cap in (len(Y.wire()),len(Y.wire())-1):
        M,Z,S=fit_block(P,X,offers,cap)
        assert S['complete']and isinstance(Z,Grid)
        best=constant(8*(len(old.wire())-len(X.wire())));bestwire=old
        for vals in product(*(offers[c]for c in offers)):
            T=X.replace(dict(zip(offers,vals)))
            if len(T.wire())>L.cap(cap):continue
            a=P.auxiliary(X,T,Q);v=bag_add(constant(8*(len(T.wire())-len(X.wire()))),minus(a))
            if cmp(v,best)<0:best,bestwire=v,T
        a=P.auxiliary(X,Z,Q);v=bag_add(constant(8*(len(Z.wire())-len(X.wire()))),minus(a));assert cmp(v,best)==0
        assert Grid.read(Z.wire(),old)==Z and len(Z.wire())<=cap
        results.append(dict(cap=cap,selected=len(Z.wire()),exception_count=len(Z.changes),boxes=S['boxes'],cuts=S['cut_calls'],raw_tests=S['raw_tests'],auxiliary_cost=S['auxiliary_cost']))
    assert results[0]['exception_count']==128 and results[0]['boxes']>2 and results[1]['exception_count']==127
    return dict(cells=P.neutral.size,visible=len(visible),mass=int(m),scale=s,base_sparse_bytes=len(X.wire()),target_sparse_bytes=len(Y.wire()),results=results,total_seconds=perf_counter()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':print(json.dumps(run(),indent=2))
