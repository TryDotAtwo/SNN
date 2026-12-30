"""Reference engine for proper latent raw-byte transducers (Python standard library).
Imports raw_register_v1's fixed Witten--Bell counts and categorical split. A kernel
is pure code/config resolved by factory; checkpoint + exact factory version suffice.
Every byte is predicted before it is passed to transitions. States reset per document.
Kernel operations must be referentially transparent apart from causally bounded
invisible interning caches; no other-state transition may change this state's law.
Floating mode is an ordinary numerical reference: tiny path masses may underflow.
Exact rational mode requires full nonnegative reachable representational support.
"""
import math
from collections import defaultdict
from copy import deepcopy
from fractions import Fraction
from raw_register_v1 import _base,_docs,_bestrow,_split,_leaf,BOS

def _lookup(cp, use, rat=False):
    role, features, action = use
    if action not in (0,1): raise ValueError("bad action")
    t=cp['gates'].get(role)
    row=_leaf(t,features) if t else 0
    m=t[row]['k'] if t else cp['denominator']//2
    k=m if action else cp['denominator']-m
    return (Fraction(k,cp['denominator']) if rat else k/cp['denominator']), (role,row,features,action)

def _bgp(cp,doc,t,x,cache,rat):
    rows=cp['base']
    def get(ctx):
        if ctx not in cache:
            r=rows.get(ctx,{})
            cache[ctx]=(r,sum(r.values()),len(r))
        return cache[ctx]
    r,n,_=get('')
    p=Fraction(2*r.get(str(x),0)+1,2*n+256) if rat else (2*r.get(str(x),0)+1)/(2*n+256)
    for k in range(1,min(cp['order'],t)+1):
        r,n,d=get(doc[t-k:t].hex())
        if d: p=(r.get(str(x),0)+d*p)/(n+d)
    return p

class CapacityError(Exception): pass

def _run(cp,kernel,doc,*,statistics=False,rational=False,state_cap,validate=False):
    if statistics and rational: raise ValueError("use separate exact replay")
    if hasattr(kernel,'fresh'): kernel=kernel.fresh()
    if state_cap<1: raise ValueError("state_cap")
    one,zero=(Fraction(1),Fraction(0)) if rational else (1.,0.)
    cap=cp['denominator']; reserve=one/cap
    alpha={kernel.initial():one}; trace=[]; probs=[]; cache={}
    peak=1; option_evals=0; stored_states=0; prev=prevprev=BOS
    for t,x in enumerate(doc):
        ctx=(prev,prevprev); bp=_bgp(cp,doc,t,x,cache,rational)
        if not cp['enabled']:
            probs.append(bp); prevprev,prev=prev,x; continue
        following=defaultdict(lambda:zero); tissue={}; zt=zero
        def weighted(options):
            out=[]
            for dest,uses in options:
                p=one; keys=[]
                for use in uses:
                    u,key=_lookup(cp,use,rational);p*=u
                    if statistics: keys.append(key)
                if p: out.append((dest,p,tuple(keys)))
            if validate:
                total=sum((e[1] for e in out),zero)
                good=(total==one) if rational else math.isclose(total,one,rel_tol=1e-12,abs_tol=1e-12)
                if not good: raise ValueError("kernel choices do not normalize")
            return out
        # Evaluate ALL predictive emissions at this cut before exposing x to any
        # transition; public mutable caches must still respect logical purity.
        all_em={s:weighted(kernel.emissions(s,ctx)) for s in alpha}
        for s,as_ in alpha.items():
            em=all_em[s]
            # Reserved positive bg mass = one unit of the denominator. The
            # remaining normalized decoder may also choose the background.
            emit=[(reserve*bp,())]
            for name,p,tags in em:
                if name is None: lik=bp
                else:
                    if type(name) is not int or not 0<=name<256: raise ValueError("emitter must output a byte or None")
                    lik=one if name==x else zero
                if lik: emit.append(((one-reserve)*p*lik,tags))
            g=sum((q for q,_ in emit),zero)
            ed=weighted(kernel.transitions(s,x,ctx))
            option_evals+=len(em)+len(ed)
            zt+=as_*g
            for nxt,tp,tags in ed:
                if tp: following[nxt]+=as_*g*tp
                if len(following)>state_cap:
                    raise CapacityError(f"exact frontier > declared cap {state_cap} at byte {t}")
            if statistics: tissue[s]=(as_,g,emit,ed)
        if not (zt>0) or (not rational and not math.isfinite(zt)): raise ArithmeticError("invalid normalized byte probability")
        following={s:p/zt for s,p in following.items() if p}
        if rational and sum(following.values(),zero)!=one: raise ValueError("transition mass")
        probs.append(zt); peak=max(peak,len(following))
        if statistics:
            trace.append((tissue,zt));stored_states+=len(tissue)
        alpha=following;prevprev,prev=prev,x
    n=defaultdict(lambda:defaultdict(lambda:[0.,0.]))
    if statistics and cp['enabled']:
        B={s:1. for s in alpha}
        def add(tags,m):
            if not math.isfinite(m) or m<0:raise ArithmeticError("posterior mass")
            for role,row,v,a in tags:
                if not v: raise ValueError("empty features: supply one constant for unsplit rows")
                for j,val in enumerate(v): n[(role,row,j)][val][a]+=m
        for tissue,zt in reversed(trace):
            prevB={}
            for s,(a,g,em,ed) in tissue.items():
                C=math.fsum(q*B.get(dest,0.) for dest,q,_ in ed)
                for q,tags in em: add(tags, a*q*C/zt)
                for dest,q,tags in ed: add(tags,a*g*q*B.get(dest,0.)/zt)
                prevB[s]=g*C/zt
            B=prevB
    return probs,n,dict(peak_states=peak,stored_states=stored_states,branches=option_evals)

def _mstep(model,counts,max_leaves):
    cp=deepcopy(model); den=cp['denominator']
    winners=[]
    for role,row in sorted({(r,i) for r,i,k in counts}):
        tr=cp['gates'].setdefault(role,[dict(k=den//2)])
        if 'k' not in tr[row]:raise ValueError("semantic row mismatch")
        c=counts[(role,row,0)]
        total=(math.fsum(z for z,o in c.values()),math.fsum(o for z,o in c.values()))
        if sum(total)==0: continue
        best,m=_bestrow(total,den,den);tr[row]={'k':int(m)}
        if sum('k' in node for node in tr)>=max_leaves:continue
        for rr,ii,j in counts:
            if (rr,ii)!=(role,row):continue
            result=_split(counts[(role,row,j)],den,den)
            if result and result[0]>best and result[2]!=result[3]:
                winners.append((result[0]-best,role,row,j,*result[1:]))
    if winners:
        _,r,i,j,yes,one,zero=max(winners,key=lambda w:w[0])
        tr=cp['gates'][r];p=len(tr)
        tr[i]={'f':j,'yes':sorted(yes),'one':p,'zero':p+1}
        tr.extend(({'k':int(one)},{'k':int(zero)}))
    return cp

def cross_entropy(checkpoint,kernel,docs,*,state_cap,rational=False,validate=False):
    # In the exact mode return product, not irrational rounded logs.
    from functools import reduce
    res=(Fraction(1) if rational else 0.); peak=0; branches=0
    for d in _docs(docs):
        ps,_,cost=_run(checkpoint,kernel,bytes(d),state_cap=state_cap,rational=rational,validate=validate)
        if rational:
            for p in ps:res*=p
        else:res-=math.fsum(math.log(p) for p in ps)
        peak=max(peak,cost['peak_states']);branches+=cost['branches']
    return res,dict(peak_states=peak,branches=branches)

def train(raw_train,kernel,*,order,denominator,max_leaves,max_rounds,state_cap):
    """kernel.spec contains serializable constructor/config; no raw future in its methods.
    max_leaves caps each primitive's learned decision tree, not total hypothesis count.
    state_cap is an explicit resource refusal, never a hidden beam or silent renormalization.
    """
    if any(type(x) is not int for x in (order,denominator,max_leaves,max_rounds,state_cap)) or order<0 or denominator<2 or min(max_leaves,state_cap)<1 or max_rounds<0:raise ValueError("invalid capacities")
    docs=[bytes(d) for d in _docs(raw_train)]
    if not any(docs):raise ValueError("no training bytes")
    m={'format':'raw-latent-v2','kernel':deepcopy(kernel.spec),'order':order,'base':_base(docs,order),'denominator':denominator,'gates':{},'enabled':False}
    top,_=cross_entropy(m,kernel,docs,state_cap=state_cap);baseline=top;winner=deepcopy(m);m['enabled']=True
    diag={'baseline_nll':top,'accepted_full_nll':[],'train_bytes':sum(map(len,docs)),'train_docs':len(docs)}
    def tally(run):
        diag['all_branches']=diag.get('all_branches',0)+run['branches']
        diag['peak_states']=max(diag.get('peak_states',0),run['peak_states'])
    try:
        orig,c=cross_entropy(m,kernel,docs,state_cap=state_cap);tally(c)
    except CapacityError as ex:
        diag['stop']=str(ex);winner['diagnostics']=diag;return winner
    diag['accepted_full_nll'].append(orig)
    if orig<top:top=orig;winner=deepcopy(m)
    for _ in range(max_rounds):
        accum=defaultdict(lambda:defaultdict(lambda:[0.,0.]))
        for d in docs:
            _,counts,c=_run(m,kernel,d,statistics=True,state_cap=state_cap);tally(c)
            diag['max_stored_state_rows_per_doc']=max(diag.get('max_stored_state_rows_per_doc',0),c['stored_states'])
            for key,vals in counts.items():
                for v,(z,o) in vals.items():
                    a=accum[key][v];a[0]+=z;a[1]+=o
        cand=_mstep(m,accum,max_leaves)
        try:new,c=cross_entropy(cand,kernel,docs,state_cap=state_cap);tally(c)
        except CapacityError as ex: diag['stop']=str(ex);break
        if not math.isfinite(new) or new>=orig:diag['stop']='no verified binary64 NLL gain';break
        diag['accepted_full_nll'].append(new); m,orig=cand,new
        if new<top:top=new;winner=deepcopy(m)
    diag['selected_nll']=top;winner['diagnostics']=diag;return winner

def logprobs(checkpoint,kernel,doc,*,state_cap):
    if checkpoint.get('format')!='raw-latent-v2' or checkpoint['kernel']!=kernel.spec:
        raise ValueError("instantiate the exact kernel/config in the checkpoint")
    return [math.log(p) for p in _run(checkpoint,kernel,bytes(doc),state_cap=state_cap)[0]]
