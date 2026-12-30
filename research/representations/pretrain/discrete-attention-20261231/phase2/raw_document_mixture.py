"""Finite mixture of learned deterministic parser/memory programs on proper raw-byte likelihood.
No grammar label is provided. Deploys at most K programs, fixed ex ante by resource cap.
A different explicit predictive model, not unbiased log or universal approximation of an HMM.
"""
import math,json
from copy import deepcopy
from raw_register_v1 import _base,_base_stream,_docs
import raw_synthesis as synth

def _lse(xs):
    if not xs:return -math.inf
    m=max(xs)
    return m+math.log(math.fsum(math.exp(x-m) for x in xs)) if m!=-math.inf else m

def logprobs(cp,doc):
    doc=bytes(doc);bg=list(_base_stream(cp['base'],cp['order'],doc))
    comps=cp['components'];out=[]
    if not comps:raise ValueError('no programs')
    q=[synth.logprobs(c['program'],doc,bg) for c in comps]
    D=cp['mixture_denominator']
    if sum(c['tickets'] for c in comps)!=D or any(c['tickets']<=0 for c in comps):raise ValueError('bad probability lattice')
    w=[math.log(c['tickets']/D) for c in comps]
    for t in range(len(doc)):
        joint=[l+v[t] for l,v in zip(w,q)];z=_lse(joint)
        out.append(z);w=[l-z for l in joint]
    return out

def _cost(ns,ell,D):
    active=[(math.log(v/D),r) for v,r in zip(ns,ell) if v]
    return -math.fsum(_lse([w+row[t] for w,row in active]) for t in range(len(ell[0])))

def _fit_weights(ns,ell,D,K):
    # On a fixed learned atlas, exact finite line search for one discrete ticket
    # transfer, including complete swap. Stop only at its local optimum, not global.
    cur=_cost(ns,ell,D); checked=0
    while True:
        best=cur;move=None;live=sum(n>0 for n in ns)
        for i,ni in enumerate(ns):
            if not ni:continue
            for j,nj in enumerate(ns):
                if j==i:continue
                for u in range(1,ni+1):
                    if live+int(nj==0)-int(u==ni)>K:continue
                    ns[i]-=u;ns[j]+=u;val=_cost(ns,ell,D);checked+=1
                    ns[i]+=u;ns[j]-=u
                    if val<best:best=val;move=(i,j,u)
        if move is None:return cur,checked
        i,j,u=move;ns[i]-=u;ns[j]+=u;cur=best

def train(raw_train,*,order,slots,native_tags,max_reads,max_fronts,denominator,
          max_components,mixture_denominator,probe_docs,em_rounds):
    docs=[bytes(d) for d in _docs(raw_train)]
    if not docs or not all(docs):raise ValueError('nonempty raw documents required')
    if min(max_components,mixture_denominator)<1 or min(probe_docs,em_rounds)<0:raise ValueError('resource budget')
    rows=_base(docs,order);bgs=[list(_base_stream(rows,order,d)) for d in docs]
    ell=[];progs=[];keys={};diag={'synthesis_calls':0,'raw_bytes_in_synthesis_calls':0,'estimated_sweep_pairs':0,'numeric_candidate_document_scores':0,'weight_move_scores':0,'weighted_m_steps':0}
    opts=dict(slots=slots,native_tags=native_tags,max_reads=max_reads,max_fronts=max_fronts,denominator=denominator)
    D=mixture_denominator;K=min(max_components,D)
    def add(p):
        k=json.dumps(p,sort_keys=True,separators=(',',':'))
        if k not in keys:
            keys[k]=len(progs);progs.append(p)
            ell.append([math.fsum(synth.logprobs(p,d,bg)) for d,bg in zip(docs,bgs)])
            diag['numeric_candidate_document_scores']+=len(docs)
        return keys[k]
    def fit(ids,weights=None):
        dr=[docs[i] for i in ids];bg=[bgs[i] for i in ids]
        p,det=synth.fit(dr,bg,**opts,doc_weights=weights)
        diag['synthesis_calls']+=1;diag['raw_bytes_in_synthesis_calls']+=sum(map(len,dr))
        diag['estimated_sweep_pairs']+=det['active_expr_front_pairs']
        return add(p)
    i0=add({'denominator':denominator,'weight':0,'off':True})
    allids=list(range(len(docs)));fit(allids);ns=[0]*len(progs);ns[0]=D
    curr,checks=_fit_weights(ns,ell,D,K);diag['weight_move_scores']+=checks
    best1=min(-sum(row) for row in ell)
    # Large current per-byte surprise prioritizes a probe; not a certificate that
    # any unsampled document lacks a useful parser. Its full price is reported.
    def surprise(t):return -_lse([math.log(n/D)+r[t] for n,r in zip(ns,ell) if n])/len(docs[t])
    ids=sorted(allids,key=lambda t:(-surprise(t),t))[:probe_docs]
    for t in ids:fit([t])
    ns.extend([0]*(len(progs)-len(ns)))
    curr,checks=_fit_weights(ns,ell,D,K);diag['weight_move_scores']+=checks
    for rd in range(em_rounds):
        active=[j for j,n in enumerate(ns) if n]
        resp=[]
        for j in active:
            w=[]
            for i in allids:
                lse=_lse([math.log(ns[u]/D)+ell[u][i] for u in active])
                w.append(math.exp(math.log(ns[j]/D)+ell[j][i]-lse))
            resp.append(w)
        before=curr
        oldns=ns[:]
        # Unlike internal parser EM, structure and latent traces of each component
        # may change arbitrarily here; likelihood inside the component is evaluated.
        candns=[0]*len(progs)
        for j,r in zip(active,resp):
            v=fit(allids,r);diag['weighted_m_steps']+=1
            # Keep old endpoint if its own weighted complete-document score wins.
            if math.fsum(a*(x-y) for a,x,y in zip(r,ell[v],ell[j]))<=0:v=j
            if len(candns)<len(progs):candns.extend([0]*(len(progs)-len(candns)))
            candns[v]+=oldns[j]
        ns=oldns+[0]*(len(progs)-len(oldns))
        if _cost(candns,ell,D)<_cost(ns,ell,D):ns=candns
        curr,checks=_fit_weights(ns,ell,D,K);diag['weight_move_scores']+=checks
        if curr>=before:break
    diag.update(train_nll=curr,background_nll=-math.fsum(ell[0]),
        best_single_atlas_nll=min(-math.fsum(e) for e in ell),global_seed_nll=best1,
        unique_programs=len(progs),training_bytes=sum(map(len,docs)),states_at_deployment=sum(n>0 for n in ns))
    return {'format':'raw-document-mixture-v1','order':order,'base':rows,'mixture_denominator':D,
            'components':[{'tickets':n,'program':p} for n,p in zip(ns,progs) if n],
            'diagnostics':diag}
