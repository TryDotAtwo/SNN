
"""Independent interval verification of a proper finite-branching raw latent kernel.

State count cap is not physical memory guarantee. Every path whose prefix is
omitted is carried as a distinct missed-mass contribution to full-document
likelihood, never silently renormalized. Kernel purity and global normalization
are preconditions, including on pruned states. Precision and resource caps explicit.
"""
from fractions import Fraction
from decimal import Decimal, Context, ROUND_FLOOR, ROUND_CEILING, MAX_EMAX, MIN_EMIN, Subnormal, Underflow
from collections import defaultdict
from copy import deepcopy

class Outward:
    def __init__(self,digits):
        if digits is not None and (type(digits) is not int or digits<2):
            raise ValueError("declare decimal digits >=2 or None for exact Fraction")
        self.digits=digits
        if digits is not None:
            self.down=Context(prec=digits,rounding=ROUND_FLOOR,Emax=MAX_EMAX,Emin=MIN_EMIN)
            self.up=Context(prec=digits,rounding=ROUND_CEILING,Emax=MAX_EMAX,Emin=MIN_EMIN)
            for c in (self.down,self.up):
                c.traps[Subnormal]=True;c.traps[Underflow]=True
        self.zero=self.lift(Fraction(0));self.one=self.lift(Fraction(1))
    def lift(self,x):
        if x<0:raise ValueError("nonnegative mass required")
        if self.digits is None:return (x,x)
        n,d=Decimal(x.numerator),Decimal(x.denominator)
        return self.down.divide(n,d),self.up.divide(n,d)
    def add(self,a,b):
        if self.digits is None:return a[0]+b[0],a[1]+b[1]
        return self.down.add(a[0],b[0]),self.up.add(a[1],b[1])
    def mul(self,a,b):
        if self.digits is None:return a[0]*b[0],a[1]*b[1]
        return self.down.multiply(a[0],b[0]),self.up.multiply(a[1],b[1])

def _prepare(cp,doc):
    rows=cp['base'];cache={}
    def get(ctx):
        if ctx not in cache:
            r=rows.get(ctx,{})
            if any(type(v)is not int or v<=0 for v in r.values()):raise ValueError("count")
            cache[ctx]=(r,sum(r.values()),len(r))
        return cache[ctx]
    bg=[];r,n,_=get('')
    for t,x in enumerate(doc):
        b=Fraction(2*r.get(str(x),0)+1,2*n+256)
        for k in range(1,min(cp['order'],t)+1):
            c,N,d=get(doc[t-k:t].hex())
            if d:b=(c.get(str(x),0)+d*b)/(N+d)
        bg.append(b)
    return bg

def _gate(cp,use):
    role,features,action=use
    if action not in (0,1):raise ValueError("binary gate")
    tree=cp['gates'].get(role)
    den=cp['denominator']
    if tree is None:m=den//2
    else:
        i=0
        for _ in tree:
            n=tree[i]
            if 'k' in n:m=n['k'];break
            i=n['one'] if features[n['f']] in n['yes'] else n['zero']
        else:raise ValueError("gate cycle")
    if type(m)is not int or not 0<=m<=den:raise ValueError("gate mass")
    return Fraction(m if action else den-m,den)

def _weight(cp,opts,validate,stats):
    out=[];total=Fraction(0)
    stats["max_options"]=max(stats["max_options"],len(opts))
    for dest,uses in opts:
        p=Fraction(1)
        for use in uses:p*=_gate(cp,use);stats["gate_uses"]+=1
        total+=p
        if p:out.append((dest,p))
    if validate and total!=1:raise ValueError("choices must normalize")
    stats["max_weighted_options"]=max(stats["max_weighted_options"],len(out))
    return out

def generic_suffix_steps(cp,doc,bg):
    """State-independent proper-kernel continuation envelope."""
    if not cp['enabled']:return [(b,b) for b in bg]
    r=Fraction(1,cp['denominator'])
    return [(r*b,r*b+1-r) for b in bg]

def prior_copy_suffix_steps(cp,doc,bg):
    """Requires an EXTERNAL proof all non-bg emissions are previously consumed bytes.
    Not inferred by sampling states or from the checkpoint's string name.
    """
    if not cp['enabled']:return [(b,b) for b in bg]
    r=Fraction(1,cp['denominator']);seen=set();out=[]
    for x,b in zip(doc,bg):
        out.append((r*b,r*b+1-r if x in seen else b))
        seen.add(x)
    return out

def score_document(cp,kernel,doc,*,state_cap,digits,suffix_steps=generic_suffix_steps,
                   expand_cap=None,validate=True):
    """Return a conservative full-document likelihood interval and a charged ledger.
    state_cap bounds records in each retained frontier; source+destination and kernel
    temporaries/caches coexist. expand_cap bounds number of state emissions evaluated,
    NOT elapsed time or all branch generation. validate checks all expanded emission
    and nonterminal transition rows exactly, not unseen/final rows; global propriety
    remains a precondition. Last observation marginalizes its normalized transition
    when consumer only asks likelihood, not successor state.
    """
    if cp['format']!='raw-latent-v2' or cp['kernel']!=kernel.spec:
        raise ValueError("match exact kernel/config")
    if type(state_cap)is not int or state_cap<1:raise ValueError("state cap")
    if expand_cap is not None and (type(expand_cap)is not int or expand_cap<0):
        raise ValueError("expansion cap")
    if type(cp['denominator'])is not int or cp['denominator']<2:raise ValueError("den")
    kernel=kernel.fresh() if hasattr(kernel,'fresh') else kernel
    doc=bytes(doc);bg=_prepare(cp,doc);T=len(doc);op=Outward(digits)
    stats=dict(expanded=0,emission_options=0,transition_options=0,
               retained_peak=1,joint_frontier_peak=1,omitted_events=0,
               retained_final=0,suffix_steps=0,evictions=0,terminal_transition_skipped=0,
               frontier_mass_records_peak=1,gate_uses=0,max_options=0,max_weighted_options=0,
               priority_comparisons=0,early_sort_items=0)
    if not cp['enabled']:
        z=op.one
        for b in bg:z=op.mul(z,op.lift(b))
        return z,stats
    row_bounds=list(suffix_steps(cp,doc,bg));stats["suffix_steps"]=len(row_bounds)
    if len(row_bounds)!=T or any(not(0<=l<=u<=1) for l,u in row_bounds):
        raise ValueError("invalid suffix bound; soundness is provided by caller proof")
    suf=[op.one]*(T+1)
    for t in reversed(range(T)):
        l,u=row_bounds[t]
        step=(op.lift(l)[0],op.lift(u)[1])
        suf[t]=op.mul(step,suf[t+1])
    omitted=op.zero
    def omit(mass,t):
        nonlocal omitted
        omitted=op.add(omitted,op.mul(mass,suf[t]));stats['omitted_events']+=1
    alpha={kernel.initial():op.one};prev=pp=256
    reserve=Fraction(1,cp['denominator'])
    if T==0:return op.one,stats
    final=op.zero
    for t,x in enumerate(doc):
        if expand_cap is not None:
            remaining=expand_cap-stats['expanded']
            if remaining<len(alpha):
                stats["early_sort_items"]+=len(alpha)
                take=sorted(alpha,key=lambda s:alpha[s][1],reverse=True)[:remaining]
                keep=set(take)
                for s in alpha:
                    if s not in keep:omit(alpha[s],t)
                alpha={s:alpha[s] for s in take}
        if not alpha:break
        ctx=(prev,pp);bp=bg[t]
        # ALL selected emissions before any transition exposes current byte.
        em={}
        for s in alpha:
            opts=kernel.emissions(s,ctx);stats['emission_options']+=len(opts)
            weights=_weight(cp,opts,validate,stats)
            g=reserve*bp
            for name,p in weights:
                if name is None:g+=(1-reserve)*p*bp
                elif type(name)is not int or not 0<=name<256:raise ValueError("emission")
                elif name==x:g+=(1-reserve)*p
            if not 0<g<=1:raise ValueError("evidence row mass")
            em[s]=op.mul(alpha[s],op.lift(g));stats['expanded']+=1
            stats['frontier_mass_records_peak']=max(stats['frontier_mass_records_peak'],len(alpha)+len(em))
        if t==T-1:
            # Marginalize the final normalized transition: its sum is one.
            for p in em.values():final=op.add(final,p)
            stats['retained_final']=len(em);stats['terminal_transition_skipped']=len(em)
            alpha={};break
        following={}
        for s,mass in em.items():
            options=kernel.transitions(s,x,ctx);stats['transition_options']+=len(options)
            ed=_weight(cp,options,validate,stats)
            for dest,w in ed:
                p=op.mul(mass,op.lift(w))
                if dest in following:
                    following[dest]=op.add(following[dest],p)
                elif len(following)<state_cap:
                    following[dest]=p
                else:
                    # Streaming prefix-mass priority, no claim of globally best retained states.
                    stats["priority_comparisons"]+=len(following)
                    worst=min(following,key=lambda k:following[k][1])
                    if p[1]>following[worst][1]:
                        omit(following.pop(worst),t+1);following[dest]=p;stats['evictions']+=1
                    else:omit(p,t+1)
                stats['retained_peak']=max(stats['retained_peak'],len(following))
                stats['joint_frontier_peak']=max(stats['joint_frontier_peak'],len(alpha)+len(following))
                stats['frontier_mass_records_peak']=max(stats['frontier_mass_records_peak'],len(alpha)+len(em)+len(following))
        alpha=following;pp,prev=prev,x
    if hasattr(kernel,'B') and hasattr(kernel.B,'node'):stats['bank_nodes_final']=len(kernel.B.node)
    if hasattr(kernel,'C'):
        stats['content_raw_bytes']=len(kernel.C.raw)
        stats['content_keys']=len(kernel.C.keys)
        stats['content_index_entries']=len(kernel.C.at)+len(kernel.C.half)
    z=op.add(final,omitted)
    return z,stats

def score_documents(cp,kernel,docs,**kwargs):
    """Every doc uses fresh() or a genuinely stateless/reentrant pure kernel.
    Caller must establish global checkpoint/background propriety and reset semantics."""
    op=Outward(kwargs['digits']);z=op.one;ledger=[]
    for doc in docs:
        a,s=score_document(cp,kernel,doc,**kwargs);z=op.mul(z,a);ledger.append(s)
    return z,ledger

def fixture_regression(fixture,RawSpanBank,reference):
    import math,time
    cp=fixture['ck'];base=deepcopy(cp);base['enabled']=False
    f=RawSpanBank(history=cp['kernel']['history'],hops=cp['kernel']['hops'])
    results={}
    for key in ('fit','unseen_names'):
        docs=[d.encode('ascii') for d in fixture[key]]
        exact,refcost=reference.cross_entropy(cp,f,docs,state_cap=10000,rational=True,validate=True)
        bg,_=reference.cross_entropy(base,f,docs,state_cap=10000,rational=True,validate=True)
        z,full=score_documents(cp,f,docs,state_cap=10000,digits=None)
        assert z==(exact,exact),"independent full exact"
        cases=[]
        for mode,provider in [('generic',generic_suffix_steps),('copy',prior_copy_suffix_steps)]:
            for cap in [1,2,4,8,16,32,64,127]:
                start=time.perf_counter()
                q,stat=score_documents(cp,f,docs,state_cap=cap,digits=32,suffix_steps=provider)
                seconds=time.perf_counter()-start
                l,u=map(Fraction,q);assert l<=exact<=u
                cases.append(dict(mode=mode,cap=cap,cert_improves=l>bg,
                    log_model_to_bg=[math.log(float(l/bg)),math.log(float(u/bg))],
                    expanded=sum(s['expanded'] for s in stat),
                    option_evals=sum(s['emission_options']+s['transition_options'] for s in stat),
                    max_retained=max(s['retained_peak'] for s in stat),
                    joint_frontier=max(s['joint_frontier_peak'] for s in stat),
                    bank_nodes_final=max(s.get('bank_nodes_final',0) for s in stat),
                    frontier_mass_records_peak=max(s['frontier_mass_records_peak'] for s in stat),
                    gate_uses=sum(s['gate_uses'] for s in stat),priority_comparisons=sum(s['priority_comparisons'] for s in stat),
                    max_options=max(s['max_options'] for s in stat),
                    omitted_events=sum(s['omitted_events'] for s in stat),seconds=seconds))
        # Safe early stop by deliberately tiny state-evaluation requirements, independent of state count.
        for cap in [0,1,3,7]:
            q,_=score_documents(cp,f,docs,state_cap=128,digits=24,expand_cap=cap)
            assert Fraction(q[0])<=exact<=Fraction(q[1])
        results[key]=dict(true_log_model_to_bg=math.log(float(exact/bg)),reference_cost=refcost,
            full_exact_ledger=full,cases=cases,early_stop_bound_checks=4)
    return results
