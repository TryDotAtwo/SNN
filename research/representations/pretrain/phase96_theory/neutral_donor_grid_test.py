"""Source-only exact neutral architecture / full latent credit controls."""
from neutral_donor_grid_fit import *
from itertools import product
from collections import Counter
from functools import lru_cache
from random import Random
from time import perf_counter
import resource,json

A=(0,1)
def base(h,y):return F(1,2)if y in A else F(0)
def words(n):return tuple(map(bytes,product(A,repeat=n)))

def direct(X,w):
    """Independent enumerate each proper literal/donor/latent component
    choice using actual absolute raw probabilities; exact joint moments."""
    @lru_cache(None)
    def go(i):
        if i==len(w):return F(1),Counter()
        g=X.g if i else F(0);y=w[i];z,Fut=go(i+1);m=(1-g)*base(w[:i],y)
        P=m*z;H=Counter({k:m*v for k,v in Fut.items()})
        D=sum(X.weight(w,i,p)*min(X.K,i-p)for p in range(i))
        for p in range(i):
            for l in range(1,min(X.K,i-p)+1):
                r=min(l,len(w)-i)
                if w[p:p+r]!=w[i:i+r]:continue
                q=role_key(X.tree,w,i,0);k=role_key(X.tree,w,p,1);c=X.cell(q,k)
                W=[(('uniform',0),1),(('grid',c),X.tickets(c))]
                for a,(u,t)in enumerate(X.old.heads):
                    z=key(t,w,i)
                    if z>=0 and key(t,w,p)==z:W.append((('old',a),X.s*u))
                assert sum(v for _,v in W)==X.weight(w,i,p)
                z,C=go(i+r)
                for a,v in W:
                    if not v:continue
                    m=g*v/D;P+=m*z;H[a]+=m*z;H['launch',i]+=m*z
                    for b,x in C.items():H[b]+=m*x
        return P,H
    p,H=go(0);return p,{k:v/p for k,v in H.items()}

def check_posterior(P,X):
    Q=P.posterior(X);B=Counter()
    for j,D in enumerate(P.L.D):
        p,H=direct(X,D.w);assert p==observer_prefix(X,D.w,base,A)
        for k,v in H.items():
            if k[0]=='launch':assert Q.launch[j][k[1]]==v*D.weight
            else:B[k]+=v*D.weight
    assert Q.uniform==B['uniform',0]
    for c,v in Q.grid.items():assert v==B['grid',c]
    for r,v in enumerate(Q.old):assert v==B['old',r]
    assert sum(B.values())==Q.donor_total
    return Q

def random_controls():
    r=Random(84);N=0;J=0;blocks=0;direct_models=0;mode=[0,0];refusals=0;norm=0
    for z in range(12):
        docs=tuple(bytes(r.randrange(2)for i in range(r.randrange(2,7)))for j in range(3))
        old=Model(b'U2',r.randrange(1,5),(1,1));p=Predicate(0,1,0);q=Predicate(1,1,2)
        if z%2:old=old.add(1,(p,0,1))
        L=Ledger(docs,old,base,(p,q),weights=tuple(r.randrange(50,100)for _ in docs))
        T=role_canonical((ROLE,(p,0,1),(q,0,-1)));P=Plan(L,r.randrange(2,5),T);X=P.neutral
        # Exact neutral all-history law (not just these FIT rows).
        for w in words(4):assert observer_prefix(X,w,base,A)==observer_prefix(old,w,base,A);norm+=1
        assert cmp(P.raw(X),L.oldraw)==0
        Q=check_posterior(P,X);N+=1
        # Arbitrary signed ticket moves incl zero and nonneutral source.
        Y=X.replace({c:r.randrange(0,7)for c in range(X.size)})
        Z=Grid.read(Y.wire(),old);assert Z==Y
        mode[0 if Y.price(0)<=Y.price(1)else 1]+=1
        R=check_posterior(P,Y);N+=1
        V=P.auxiliary(X,Y,Q)
        if V is not None:assert cmp(bag_add(P.raw(Y),minus(P.raw(X))),V)>=0;J+=1
        U=P.auxiliary(Y,X,R)
        if U is not None:assert cmp(bag_add(P.raw(X),minus(P.raw(Y))),U)>=0;J+=1
        # Exact arbitrary binary block and actual sparse/dense prices.
        offers={c:(X.default,r.randrange(0,7))for c in range(X.size)}
        cap=max(len(old.wire()),len(X.wire())+r.randrange(-2,6))
        M,Aux,S=fit_block(P,X,offers,cap)
        assert S['complete']
        b=constant(8*(len(old.wire())-len(X.wire())));best=old
        for vals in product(*(offers[c]for c in offers)):
            G=X.replace(dict(zip(offers,vals)))
            if len(G.wire())>L.cap(cap):continue
            q=P.auxiliary(X,G,Q)
            if q is None:continue
            v=bag_add(constant(8*(len(G.wire())-len(X.wire()))),minus(q));direct_models+=1
            if cmp(v,b)<0:b=v;best=G
        if Aux==old:v=constant(8*(len(old.wire())-len(X.wire())))
        else:v=bag_add(constant(8*(len(Aux.wire())-len(X.wire()))),minus(P.auxiliary(X,Aux,Q)))
        assert cmp(v,b)==0
        blocks+=1
        _,_,S=fit_block(P,X,offers,cap,boxes=0)
        assert F(S['auxiliary_lower'])<=enclosure(b)[1];refusals+=1
    return dict(neutral_all_prefix_controls=norm,independent_posteriors=N,jensen=J,exact_blocks=blocks,direct_models=direct_models,codec_modes=mode,refused_bounds=refusals)

def guaranteed_birth():
    # Construct one proper population source from a two-role context grid;
    # no target tickets supplied as learning offers. All source strings raw.
    old=Model(b'U2',1,(1,1));p=Predicate(0,1,0);T=role_canonical((p,0,1))
    true=Grid(old,2,T).replace({0:4,3:0});docs=words(4)
    W=tuple(observer_prefix(true,w,base,A)for w in docs);assert sum(W)==1
    L=Ledger(docs,old,base,(p,),weights=W);P=Plan(L,2,T)
    C=neutral_credits(P,range(P.neutral.size));z=certified_scale(C);assert z is not None
    s,d,lower=z;P=Plan(L,s,T);X=P.neutral;Q=P.posterior(X)
    offers={c:(X.default,X.default+v)for c,v in d.items()}
    G=X.replace({c:X.default+v for c,v in d.items()})
    a=P.auxiliary(X,G,Q);assert a is not None
    lo,hi=enclosure(a,40);assert lo>=lower
    # Exact analytic positive lower determines population mass sufficient
    # to amortize actual entire grid CP, no fitted repeat or guessed rate.
    mass=8*(len(G.wire())-len(old.wire()))//lower+1
    L=Ledger(docs,old,base,(p,),weights=tuple(mass*w for w in W));P=Plan(L,s,T);X=P.neutral
    t=perf_counter();M,Aux,S=fit_block(P,X,offers,byte_cap=None);elapsed=perf_counter()-t
    assert S['complete']and isinstance(M,Grid)and Aux!=old
    result=dict(source_docs=len(docs),population_mass=int(mass),scale=s,gradient_cells=len(d),analytic_auxiliary_bits_lower_per_mass=str(lower),candidate_bytes=len(G.wire()),selected_bytes=len(M.wire()),wire_hex=M.wire().hex(),selected_overrides=repr(M.changes),exact_search_seconds=elapsed,solver=S)
    return result

if __name__=='__main__':
    s=perf_counter();a=random_controls();print('random',a,flush=True);b=guaranteed_birth();print(json.dumps(dict(random=a,birth=b,total_seconds=perf_counter()-s,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
