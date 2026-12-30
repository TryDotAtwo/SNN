
"""Paired signed suffix certificate for two proper raw-latent-v2 checkpoint laws.
Proof requires same complete state/branch skeleton and sound state-uniform local
evidence-row edit envelopes. Exact Fraction reference; not a speed claim.
"""
from fractions import Fraction as F
from raw_latent_certified import _prepare,_gate,generic_suffix_steps

def interval_add(a,b):return (a[0]+b[0],a[1]+b[1])
def interval_mul(a,b):
    x=[u*v for u in a for v in b];return min(x),max(x)
def interval_div(a,b):
    if b[0]<=0:raise ValueError("positive denominator")
    x=[u/v for u in a for v in b];return min(x),max(x)
def intersect(a,b):
    z=max(a[0],b[0]),min(a[1],b[1])
    if z[0]>z[1]:raise ArithmeticError("inconsistent certificate")
    return z

def generic_delta(old,new,doc,step0,step1):
    """Always valid for proper substochastic observation rows on common states."""
    return [(u0+u1,False) for (_,u0),(_,u1) in zip(step0,step1)]

def boundary_only_delta(old,new,doc,step0,step1):
    """EXTERNAL version-specific proof: raw-span-bank boundary gate occurs once
    in normalized transition mixture, features (current,prev,prevprev) are
    observed-only, never used by emitter. All other semantics same.
    Do NOT infer this contract from arbitrary checkpoint role name.
    """
    if any(old[k]!=new[k] for k in ('format','kernel','order','base','denominator','enabled')):
        raise ValueError("same model apart from boundary")
    if any(old['gates'].get(r)!=new['gates'].get(r) for r in old['gates'].keys()|new['gates'].keys() if r!='boundary'):
        raise ValueError("non-boundary change not covered")
    prev=pp=256;out=[]
    for t,x in enumerate(doc):
        use=('boundary',(x,prev,pp),1)
        d=abs(_gate(old,use)-_gate(new,use))
        # Conditional transition Q_p=(1-p)Q0+p Q1, same observation emitter.
        # L1 evidence row <= emission upper * 2|p'-p|, total row mass fixed.
        out.append((2*d*min(step0[t][1],step1[t][1]),True))
        pp,prev=prev,x
    return out

def suffixes(old,new,doc,suffix_steps,delta_provider):
    bg0=_prepare(old,doc);bg1=_prepare(new,doc)
    s0=list(suffix_steps(old,doc,bg0));s1=list(suffix_steps(new,doc,bg1))
    T=len(doc)
    if len(s0)!=T or len(s1)!=T or any(not 0<=l<=u<=1 for l,u in s0+s1):
        raise ValueError("invalid suffix")
    Ds=list(delta_provider(old,new,doc,s0,s1))
    if len(Ds)!=T or any(d<0 for d,_ in Ds):raise ValueError("invalid edit envelope")
    A=[(F(1),F(1))]*(T+1);B=A.copy();D=[(F(0),F(0))]*(T+1)
    absnext=F(0)
    for t in reversed(range(T)):
        A[t]=interval_mul(s0[t],A[t+1]);B[t]=interval_mul(s1[t],B[t+1]);d,zero=Ds[t]
        err=d*(A[t+1][1]-A[t+1][0])/2 if zero else d*A[t+1][1]
        absnext=s1[t][1]*absnext+err
        D[t]=intersect((-absnext,absnext),(B[t][0]-A[t][1],B[t][1]-A[t][0]))
        absnext=max(abs(D[t][0]),abs(D[t][1]))
    return bg0,bg1,A,B,D

def paired_term(m0,m1,t,A,B,D):
    """Contribution of one paired first-omission history set."""
    a=interval_mul((m1-m0,m1-m0),A[t]);b=interval_mul((m1,m1),D[t])
    c=interval_add(a,b)
    separate=(m1*B[t][0]-m0*A[t][1],m1*B[t][1]-m0*A[t][0])
    return intersect(c,separate)

def _weights(cps,opts,stats):
    total=[F(0),F(0)];out=[]
    for dest,uses in opts:
        p=[F(1),F(1)]
        for use in uses:
            for i in range(2):p[i]*=_gate(cps[i],use);stats['gate_uses']+=1
        for i in range(2):total[i]+=p[i]
        if any(p):out.append((dest,p))
    if total!=[1,1]:raise ValueError("non-normalized choices")
    return out

def paired_document(old,new,kernel,doc,*,union_cap,suffix_steps=generic_suffix_steps,
                    delta_provider=generic_delta):
    if type(union_cap)is not int or union_cap<1:raise ValueError("cap")
    if any(cp['format']!='raw-latent-v2' or cp['kernel']!=kernel.spec or not cp['enabled'] for cp in (old,new)):
        raise ValueError("pair requires enabled same proper kernel implementation/config")
    doc=bytes(doc);T=len(doc)
    bg0,bg1,A,B,D=suffixes(old,new,doc,suffix_steps,delta_provider)
    stats=dict(skeleton_states=0,options=0,gate_uses=0,omissions=0,
               union_peak=1,frontier_pair_mass_records_peak=2,priority_bound_checks=0,zero_difference_stop=False)
    # Declared consumer rank/strict difference only. Uniform D0=0 is exact
    # equality even if common absolute likelihood is not calculated.
    if D[0]==(0,0):
        stats['zero_difference_stop']=True;return A[0],B[0],(F(0),F(0)),stats
    kernel=kernel.fresh() if hasattr(kernel,'fresh') else kernel
    cps=[old,new];r=[F(1,cp['denominator']) for cp in cps]
    zero=(F(0),F(0));om0=om1=omD=zero
    def omit(pair,t):
        nonlocal om0,om1,omD
        m0,m1=pair
        om0=interval_add(om0,interval_mul((m0,m0),A[t]))
        om1=interval_add(om1,interval_mul((m1,m1),B[t]))
        omD=interval_add(omD,paired_term(m0,m1,t,A,B,D));stats['omissions']+=1
    def width(pair,t):
        stats['priority_bound_checks']+=1;l,u=paired_term(*pair,t,A,B,D);return u-l
    alpha={kernel.initial():(F(1),F(1))};prev=pp=256
    final=[F(0),F(0)]
    for t,x in enumerate(doc):
        ctx=(prev,pp);em={};stats['skeleton_states']+=len(alpha)
        # All predictive emissions before any transition exposing the observed byte.
        for s,pair in alpha.items():
            opts=kernel.emissions(s,ctx);stats['options']+=len(opts)
            g=[r[0]*bg0[t],r[1]*bg1[t]]
            for name,p in _weights(cps,opts,stats):
                for i,b in enumerate((bg0[t],bg1[t])):
                    if name is None:lik=b
                    elif type(name)is not int or not 0<=name<256:raise ValueError("byte")
                    else:lik=int(name==x)
                    g[i]+=(1-r[i])*p[i]*lik
            em[s]=tuple(pair[i]*g[i] for i in range(2))
        stats['frontier_pair_mass_records_peak']=max(stats['frontier_pair_mass_records_peak'],4*len(alpha))
        if t==T-1:
            for v in em.values():
                for i in range(2):final[i]+=v[i]
            break
        following={}
        for s,pair in em.items():
            opts=kernel.transitions(s,x,ctx);stats['options']+=len(opts)
            for dest,p in _weights(cps,opts,stats):
                q=tuple(pair[i]*p[i] for i in range(2))
                if not any(q):continue
                if dest in following:following[dest]=tuple(following[dest][i]+q[i] for i in range(2))
                elif len(following)<union_cap:following[dest]=q
                else:
                    worst=min(following,key=lambda k:width(following[k],t+1))
                    if width(q,t+1)>width(following[worst],t+1):
                        omit(following.pop(worst),t+1);following[dest]=q
                    else:omit(q,t+1)
                stats['frontier_pair_mass_records_peak']=max(stats['frontier_pair_mass_records_peak'],4*len(alpha)+2*len(following))
        alpha=following;stats['union_peak']=max(stats['union_peak'],len(alpha));pp,prev=prev,x
    z0=interval_add(om0,(final[0],final[0]));z1=interval_add(om1,(final[1],final[1]))
    delta=interval_add(omD,(final[1]-final[0],final[1]-final[0]))
    delta=intersect(delta,(z1[0]-z0[1],z1[1]-z0[0]))
    delta=intersect(delta,D[0])
    if hasattr(kernel,'B') and hasattr(kernel.B,'node'):stats['bank_nodes_final']=len(kernel.B.node)
    return z0,z1,delta,stats

def paired_ratio(old,new,kernel,docs,**kw):
    v=(F(1),F(1));ledger=[]
    for d in docs:
        z0,z1,D,s=paired_document(old,new,kernel,d,**kw)
        # P_old >0 by reserved background, including omitted prefix lower.
        R=interval_add((F(1),F(1)),interval_div(D,z0))
        R=intersect(R,interval_div(z1,z0))
        v=interval_mul(v,R);ledger.append(s)
    return v,ledger

def regression(fixture,RawSpanBank,independent,shared):
    import math,time,copy
    old=fixture['ck'];f=RawSpanBank(history=old['kernel']['history'],hops=old['kernel']['hops'])
    models=[];labels=[]
    # All admissible adjacent leaf edits of the role whose external support
    # contract is proven. Do not choose based on held-out scores.
    role='boundary'
    for j,n in enumerate(old['gates'][role]):
        if 'k' in n:
            for d in (-1,1):
                k=n['k']+d
                if 0<=k<=old['denominator']:
                    q=copy.deepcopy(old);q['gates'][role][j]['k']=k;models.append(q);labels.append((j,k))
    out={}
    for split in ('fit','unseen_names'):
        docs=[d.encode('ascii') for d in fixture[split]]
        a,_=independent.score_documents(old,f,docs,state_cap=64,digits=None)
        truth=[]
        for q in models:
            b,_=independent.score_documents(q,f,docs,state_cap=64,digits=None);truth.append(b[0]/a[0])
        cases=[]
        for c in [1,2,4,8,16,32,64]:
            paired=[];separate=[]
            for q,v in zip(models,truth):
                start=time.perf_counter()
                P,ps=paired_ratio(old,q,f,docs,union_cap=c,delta_provider=boundary_only_delta)
                pt=time.perf_counter()-start;assert P[0]<=v<=P[1]
                start=time.perf_counter()
                B,bs=shared.score_many([old,q],f,docs,state_cap=c,joint_pair_cap=2*c,digits=None,gate_cache_cap=None)
                st=time.perf_counter()-start
                R=interval_div(B[1],B[0]);assert R[0]<=v<=R[1]
                def test(I):return "gain" if I[0]>1 else ("no_gain" if I[1]<=1 else "unresolved")
                paired.append(dict(relation=test(P),log_bounds=[math.log(float(P[0])),math.log(float(P[1]))],
                   skeleton=sum(s['skeleton_states'] for s in ps),options=sum(s['options'] for s in ps),
                   gate_uses=sum(s['gate_uses'] for s in ps),priority=sum(s['priority_bound_checks'] for s in ps),
                   zero_stops=sum(s['zero_difference_stop'] for s in ps),seconds=pt,
                   peak=max(s['frontier_pair_mass_records_peak'] for s in ps)))
                separate.append(dict(relation=test(R),log_bounds=[math.log(float(R[0])),math.log(float(R[1]))],
                   skeleton=sum(s['union_states'] for s in bs),options=sum(s['emission_options']+s['transition_options'] for s in bs),
                   gate_uses=sum(s['gate_uses'] for s in bs),priority=sum(s['priority_comparisons'] for s in bs),
                   seconds=st,peak=max(s['frontier_pair_records_peak'] for s in bs)))
            cases.append(dict(cap=c,paired=paired,separate=separate))
        out[split]=dict(labels=labels,truth_log=[math.log(float(v)) for v in truth],cases=cases)
    return out
