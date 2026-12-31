"""Exact causal changepoint concentration with fixed state prior/router.
Global reset or independent state-local visit resets; explicit observed-path hazards.
All-candidate reset ticket polynomial vs scalar fallback by structural work.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from math import prod
import renew_poly as R
import mixture_power as P
from bayes_conc import prob,realized,predictive,flat_evidence,FlatBank,select as select_flat,select_hierarchy as select_hier

def emissions(records,B,alpha):
    """At observed t for every possible previous run start s<t:
    realized continuation p from earlier same-q counts within [s,t).
    q_t, B_q fixed before y_t. No future input to prediction.
    """
    X=list(records);D={q:prob(b)for q,b in B.items()};fresh=[];O=[]
    for t,(q,y)in enumerate(X):
        assert isinstance(y,int)and 0<=y<len(D[q])
        p=D[q][y];fresh.append(p);C=0;N=0;A=[None]*t
        for s in range(t-1,-1,-1):
            q0,y0=X[s]
            if q0==q:N+=1;C+=int(y0==y)
            A[s]=realized(p,C,N,alpha)
        O.append(tuple(A))
    return tuple(fresh),tuple(O)
def gains(fresh,strength=None):
    n=len(fresh)
    if strength is None:return [tuple(F(1)for s in range(t))for t in range(n)]
    assert len(strength)==n
    G=[tuple(map(F,z))for z in strength]
    assert all(len(z)==t and all(0<=g<=1 for g in z)for t,z in enumerate(G))
    return G

def scalar(fresh,A,G,h):
    """Global segment start latent. Reset occurs BEFORE next actual emission."""
    h=F(h);assert 0<=h<=1
    if not fresh:return F(1)
    W=[fresh[0]]
    for t in range(1,len(fresh)):
        z=F(0);V=[]
        for s,w in enumerate(W):
            p=h*G[t][s];z+=w*p*fresh[t]
            V.append(w*(1-p)*A[t][s])
        V.append(z);W=V
    return sum(W)
def polynomial(fresh,A,G):
    """Shared h in [0,1]. Positive homogeneous coefficients across latent paths.
    Branch reset probability h*g(s,t) and continuation 1-h*g(s,t).
    """
    if not fresh:return R.ONE
    W=[R.constant(fresh[0])]
    for t in range(1,len(fresh)):
        z=R.ZERO;V=[]
        for s,w in enumerate(W):
            p=G[t][s]
            z=R.add(z,R.mul(R.mul(w,R.affine(0,p)),R.constant(fresh[t])))
            V.append(R.mul(R.mul(w,R.affine(1,1-p)),R.constant(A[t][s])))
        V.append(z);W=V
    z=R.ZERO
    for w in W:z=R.add(z,w)
    return z

def split_visits(records,B,strengths=None):
    """Separate state-local sequences. Their hidden histories independent
    conditional on observed raw routing/history, provided each hazard looks
    only at own latent run and observed past, not others' latent state.
    strengths mapping q -> causal table indexed by local visit t, start s.
    """
    A=defaultdict(list)
    for q,y in records:A[q].append((q,y))
    return [(tuple(x),B,None if strengths is None else strengths[q])for q,x in A.items()]

def fit_hazards(records,B,alpha,grid,local=False,strength=None,force=None):
    """Likelihood vector over declared h grid; not selecting via test outcomes.
    local=True factorizes observed state-local streams (separate latent resets).
    otherwise one global changepoint resets all state counts together.
    """
    records=tuple(records);G=tuple(map(F,grid));assert G and all(0<=h<=1 for h in G)
    D={q:prob(b)for q,b in B.items()}
    log=Counter()
    if alpha is None:
        v=prod(D[q][y]for q,y in records);log['base_identical']=1;log['base_observations']=len(records)
        return [v]*len(G),dict(log)
    if all(h==0 for h in G):
        C={}
        for q,y in records:
            z=C.setdefault(q,[0]*len(D[q]));z[y]+=1
        v=flat_evidence(C,D,alpha);log['no_reset_histogram']=1
        return [v]*len(G),dict(log)
    X=split_visits(records,D,strength)if local else [(records,D,strength)]
    # Shared observed-state emissions for all reset h candidates.
    S=[]
    for x,b,s in X:
        f,a=emissions(x,b,alpha);g=gains(f,s);S.append((f,a,g))
        n=len(f);log['conditioned_transition_cells']+=n*(n-1)//2
    deg=0;poly=0;scalar_cost=0
    for f,a,g in S:
        n=len(f);d=max(0,n-1)
        # Counted coefficient terms for two branch products+merge, conservative
        # O(t) per active start, versus two scalar branch contributions.
        poly+=sum(6*t*(t+1)for t in range(1,n))+(deg+1)*(d+1)
        scalar_cost+=len(G)*n*(n-1)
        deg+=d
    poly+=len(G)*(deg+1)
    log['projected_poly_terms']=poly;log['projected_scalar_terms']=scalar_cost
    if force=='poly' or (force is None and poly<=scalar_cost):
        z=R.ONE
        for f,a,g in S:z=R.mul(z,polynomial(f,a,g))
        log['actual_poly_degree']=len(z)-1;log['representation_poly']=1
        return [R.evaluate(z,h)for h in G],dict(log)
    log['representation_scalar']=1
    return [prod(scalar(f,a,g,h)for f,a,g in S)for h in G],dict(log)

def joint_select(records,B,alphas,hazards,wire_bits,local_modes=(False,True),
                 strengths=None,allowed=lambda mode,key,a,hkey,h:True):
    """Finite exact model selection includes no resets and base-only endpoints.
    Actual codec provided; resource feasibility in allowed callback. No
    assumptions that reset code or nonempty memory is free.
    """
    best=None;ans=None;log=Counter()
    records=tuple(records);hazards=list(hazards);alphas=list(alphas)
    for mode in local_modes:
        for key,a in alphas:
            H=[(hk,h)for hk,h in hazards if allowed(mode,key,a,hk,h)]
            if not H:continue
            V,L=fit_hazards(records,B,a,[h for hk,h in H],mode,
                           None if strengths is None else strengths[mode])
            log.update(L)
            for (hk,h),v in zip(H,V):
                b=wire_bits(mode,key,a,hk,h);assert isinstance(b,int)and b>=0
                z=P.product(((v,1),),b);log['actual_candidates']+=1
                if best is None or z>best:best,ans=z,(mode,key,a,hk,h,b)
    return best,ans,dict(log)

def reset_predict(records,B,alpha,h,q,posterior=None,strength=None):
    """Exact proper next distribution under a global reset model.
    strength(s,next_t) supplied BEFORE next y, depends on observed past/local
    run start; history update weights from prior causal strengths separately.
    posterior is unnormalized joint observed path mass indexed by starts.
    """
    X=list(records);base=prob(B[q]);n=len(X);h=F(h);assert 0<=h<=1
    if not n:return base
    assert posterior is not None and len(posterior)==n and all(x>=0 for x in posterior)and sum(posterior)>0
    W=tuple(F(x)/sum(posterior)for x in posterior)
    G=[F(1)]*n if strength is None else tuple(map(F,strength));assert len(G)==n and all(0<=x<=1 for x in G)
    z=[F(0)]*len(base);C=[0]*len(base)
    for s in range(n-1,-1,-1):
        q0,y0=X[s]
        if q0==q:C[y0]+=1
        b=predictive(C,base,alpha);r=h*G[s]
        for y in range(len(base)):z[y]+=W[s]*((1-r)*b[y]+r*base[y])
    assert sum(z)==1
    return tuple(z)
def filter_state(records,B,alpha,h,strength=None):
    f,A=emissions(records,B,alpha);G=gains(f,strength);h=F(h);assert 0<=h<=1
    if not f:return ()
    W=[f[0]]
    for t in range(1,len(f)):
        V=[];r=F(0)
        for s,w in enumerate(W):
            p=h*G[t][s];r+=w*p*f[t]
            V.append(w*(1-p)*A[t][s])
        V.append(r);W=V
    return tuple(W)

def choose_modes(records,B,flat_menu,hierarchy,reset_modes,wire_bits,
                 allowed=lambda mode,params:True):
    """A single exact finite architecture-menu choice.
    mode ∈ {'flat','hierarchy','global_reset','local_reset'}.
    tuples params: flat(key,a), hierarchy(beta,key,a), reset(key,a,hkey,h).
    hierarchy=None or (B0,beta_menu,alpha_menu).
    reset_modes entries = (local_boolean,alpha_menu,hazard_menu,strength).
    wire_bits returns the REAL code length for full model; allowed excludes
    actual resource-infeasible coordinates. All models score the same ordered
    record path with the same exogenous/predictable routing, not a rerouted
    alternate architecture. Include flat α=∞ for the base-only action.
    """
    X=tuple(records);D={q:prob(b)for q,b in B.items()};C={}
    for q,y in X:
        assert 0<=y<len(D[q]);c=C.setdefault(q,[0]*len(D[q]));c[y]+=1
    best=None;ans=None;log={}
    def keep(mode,z,v,L):
        nonlocal best,ans
        if mode not in log:log[mode]=[]
        log[mode].append(L)
        if v is not None and (best is None or z>best):
            best,ans=z,(mode,v[:-1],v[-1])
    A=FlatBank(C,D)
    z,v,n=select_flat(A,flat_menu,
                     lambda key,a:wire_bits('flat',(key,a)),
                     lambda key,a:allowed('flat',(key,a)))
    keep('flat',z,v,dict(A.ledger,candidates=n))
    if hierarchy is not None:
        B0,U,V=hierarchy
        z,v,L=select_hier(C,B0,U,V,
                          lambda b,key,a:wire_bits('hierarchy',(b,key,a)),
                          lambda b,key,a:allowed('hierarchy',(b,key,a)))
        keep('hierarchy',z,v,L)
    for local,alpha_menu,H,strength in reset_modes:
        mode='local_reset'if local else'global_reset'
        z,v,L=joint_select(X,D,alpha_menu,H,
                          lambda m,key,a,hkey,h:wire_bits(mode,(key,a,hkey,h)),
                          local_modes=(local,),strengths={local:strength},
                          allowed=lambda m,key,a,hkey,h:allowed(mode,(key,a,hkey,h)))
        keep(mode,z,None if v is None else v[1:],L)
    return best,ans,log
