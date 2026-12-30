"""What can any finite sequence of opaque-name probes see, given a frozen bank?
Canonical query order visits each ordered pair within the generated subalgebra once.
False means incomplete under a supplied resource cap, not indistinguishable.
"""
from collections import defaultdict,Counter
import math
def closure(h,lookup,cap_queries=None):
    ids={};names=[]
    def intern(v):
        if v not in ids:ids[v]=len(names);names.append(v)
        return ids[v]
    pat=tuple(intern(v) for v in h);arcs=[];n=0;s=0
    def take(i,j):
        nonlocal n
        if cap_queries is not None and n>=cap_queries:return False
        n+=1;a=lookup(names[i],names[j])
        if a is not None:arcs.append((i,j,intern(a)))
        return True
    while s<len(names):
        for a in range(s+1):
            if not take(s,a):return None,tuple(names),n
        for a in range(s):
            if not take(a,s):return None,tuple(names),n
        s+=1
    return (pat,len(names),tuple(arcs)),tuple(names),n
def raw_state(prefix,config):
    from orbit_source import width
    op=config['op'];ds=set(op['delimiters'])
    if any(a[0]!='h' for w in op['writes'] for a in w):raise ValueError('exogenous h writes only')
    k=max([width(op['read'])]+[width(t) for w in op['writes'] for t in w])
    st=0;h=[];bank={}
    for i,x in enumerate(prefix):
        if x in ds:
            if i>st:
                h=([prefix[st:i]]+h)[:k]
                for a,b,c in op['writes']:
                    if max(a[1],b[1],c[1])<len(h):bank[h[b[1]],h[a[1]]]=h[c[1]]
            st=i+1
    return ds,h,bank,prefix[st:]

def answer_score(x,ps,prefix,v,g):
    on=bool(v and g and v.startswith(prefix));out=0.
    for i,(b,p) in enumerate(zip(x,ps),len(prefix)):
        if on and i<len(v):
            c=v[i];out+=math.log((1-g)*p+g*int(c==b));on=c==b
        else:out+=math.log(p)
    return out
def oracle(groups,model,nextps,den=4):
    rawgroups=defaultdict(list);qsum=qmax=0;n=available=both=0;num_names=Counter()
    for quartet in groups:
      for ex in quartet:
        ds,h,bank,prefix=raw_state(ex.p,model)
        if any(any(c in ds for c in a[:-1]) for a in ex.aa):raise ValueError('need multi-block scoring, not advertised')
        sig,names,q=closure(h,lambda a,b:bank.get((a,b)))
        qsum+=q;qmax=max(qmax,q);n+=1;num_names[len(names)]+=1
        # Only in this external evaluator: benchmark declares two named spellings with terminating LF.
        if any(not c.endswith(b'\n') for c in ex.aa):raise ValueError('unknown answer representation')
        alts=[c[:-1] for c in ex.aa];true=ex.y[:-1]
        available+=true in names;both+=all(c in names for c in alts)
        rawgroups[sig].append((ex,names,prefix,[nextps(ex.p,a) for a in ex.aa],names.index(true) if true in names else -1))
    ubacc=0;bestbits=basebits=0.;baseacc=0;ubname=0;hard_mixed=0
    max_group=0
    for sig,rs in rawgroups.items():
        cnt=Counter(z[-1] for z in rs if z[-1]>=0)
        ubname+=max(cnt.values(),default=0);hard_mixed+=int(len(cnt)>1);max_group=max(max_group,len(rs))
        k=len(rs[0][1]);opts=[(-1,0)]+[(a,m) for a in range(k) for m in range(1,den)]
        maxc=0;minL=math.inf
        for slot,m in opts:
            good=0;ll=0.
            for e,names,pfx,ps,target in rs:
                v=names[slot] if slot>=0 else None
                sc=[answer_score(a,p,pfx,v,m/den) for a,p in zip(e.aa,ps)]
                margin=sc[e.aa.index(e.y)]-sc[1-e.aa.index(e.y)]
                ll+=max(0.,-margin)+math.log1p(math.exp(-abs(margin)))
                pred=e.aa[0] if sc[0]>sc[1] else e.aa[1] if sc[0]<sc[1] else min(e.aa)
                good+=pred==e.y
            if slot<0:baseacc+=good;basebits+=ll
            maxc=max(maxc,good);minL=min(minL,ll)
        ubacc+=maxc;bestbits+=minL
    return dict(train_prompts=n,distinct_signatures=len(rawgroups),max_signature_frequency=max_group,mean_legal_reads=qsum/n,max_legal_reads=qmax,closure_sizes=dict(num_names),
        true_semantic_name_accessible=available,both_semantic_names_accessible=both,
        exact_max_retrieve_true_name=ubname,groups_with_incompatible_true_accessible_indices=hard_mixed,
        baseline_correct=baseacc,oracle_max_forced_choice_correct=ubacc,
        baseline_forced_bits=basebits/n/math.log(2),oracle_min_forced_bits=bestbits/n/math.log(2),
        completed_hypotheses_exported=0,development_opened=False,final_opened=False)
