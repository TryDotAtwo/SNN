"""Raw write-gated operation induction, finite search scope with sound support envelope.
Imports raw_synthesis + raw_selective_writes. Fixed history width, read-node budget,
single projected write schema and ≤1 suppressed equality class (or no suppression).
No assumption that expressions reachable with all writes are reachable after an edit.
"""
import math,collections
import raw_synthesis as syn
from raw_selective_writes import _proj,all_flips,common_anchors,replay,category

def candidates(docs,bgs,weights,ds,w,slots,tags,hops):
    atoms=[('h',j) for j in range(slots)]+[('t',j) for j in range(tags)]
    ub=collections.defaultdict(float);nc=0
    for doc,bg,wt in zip(docs,bgs,weights):
        if not wt:continue
        h=[];bank=collections.defaultdict(set)
        for lo,hi,closed in syn.segments(doc,ds):
            tab=[collections.defaultdict(set)];block=doc[lo:hi]
            for a in atoms:
                v=_proj(a,h)
                if v is not None:tab[0][v].add(a)
            for c in range(1,hops+1):
                out=collections.defaultdict(set)
                for i in range(c):
                    left,right=tab[i],tab[c-i-1]
                    if len(left)*len(right)<len(bank):
                        it=((r,s,bank[(r,s)]) for r in left for s in right if (r,s) in bank)
                    else:it=((r,s,vals) for (r,s),vals in bank.items() if r in left and s in right)
                    for r,s,vals in it:
                        expr={('g',a,b) for a in left[r] for b in right[s]}
                        for v in vals:out[v].update(expr)
                tab.append(out)
            # Relax to a different best copied span per expression at each block;
            # ignore all negative events and optimize mixing up to probability 1.
            match={}
            for d in tab:
                for v,expr in d.items():
                    if not isinstance(v,bytes) or not v or v[0]!=block[0]:continue
                    z=syn.lcp(block,v)
                    for a in expr:match[a]=max(z,match.get(a,0))
            upper=[0.]
            for i in range(max(match.values(),default=0)):upper.append(upper[-1]-math.log(bg[lo+i]))
            for a,z in match.items():ub[a]+=wt*upper[z]
            if closed:
                h=([closed]+h)[:slots]
                s,r,v=(_proj(a,h) for a in w)
                if min(int(x is not None) for x in (s,r,v)):bank[r,s].add(v);nc+=1
    return ub,nc

def fit(raw,base,*,slots,native_tags,max_reads,max_fronts,denominator,doc_weights=None,
        supplied_masks=None,supplied_writes=None,candidate_cap=None):
    docs=[bytes(d) for d in raw];base=list(base)
    ww=([1.]*len(docs) if doc_weights is None else list(doc_weights))
    if len(ww)!=len(docs) or len(base)!=len(docs) or any(w<0 or not math.isfinite(w) for w in ww):raise ValueError("bad evidence weights")
    masks=syn.masks(docs,base,denominator,supplied=supplied_masks,doc_weights=ww)
    cand=[];fronts=0;placements=0;ac={}
    for mu,ds in masks[:max_fronts]:
        if mu<=0:continue
        # Features are data-derived; empty + maximal globally shared literal set.
        # If no anchor is shared they coalesce; dictionary bytes count in checkpoint.
        core=common_anchors([d for d,w in zip(docs,ww) if w>0],ds)
        ac[ds]=[()] + ([tuple(core)] if core else [])
        for w in supplied_writes or syn.native_writes(slots,native_tags):
            u,nc=candidates(docs,base,ww,ds,w,slots,native_tags,max_reads);placements+=nc;fronts+=1
            cand.extend((v,ds,w,e) for e,v in u.items() if v>0)
    # Deterministic tie order by semantic code, not hash/random iteration.
    cand.sort(key=lambda z:(-z[0],z[1],repr(z[2]),repr(z[3])))
    best=0.;win={'denominator':denominator,'weight':0,'off':True}; evaluated=0;positive=0;events=0;unseen=0.
    for up,ds,w,e in cand:
        if up<=best:break
        if candidate_cap is not None and evaluated>=candidate_cap:unseen=up;break
        cfg={'delimiters':list(ds),'writes':[w],'read':e,'mix_gate':'relation-copy'}
        for anchors in ac[ds]:
            basegain,alts,info=all_flips(docs,base,cfg=cfg,slots=slots,denominator=denominator,anchors=anchors,doc_weights=ww)
            events+=info['flip_queries'];positive+=len(alts)
            for c,curve in [(None,basegain),*sorted(alts.items())]:
                j,v=max(enumerate(curve,1),key=lambda p:p[1])
                if v>best:
                    best=v
                    # Without a gate, the learned decoder and parameter are the old ordinary program.
                    win={'denominator':denominator,'weight':j,'off':False,'op':cfg}
                    if c is not None:win.update(gate={'anchors':[s.hex() for s in anchors],'slots':slots,'suppressed':[list(c)]})
        evaluated+=1
    return win,dict(train_gain_nats=best,evaluated_write_fronts=fronts,active_expr_front_pairs=evaluated,
        pooled_bound_candidates=len(cand),relaxed_native_writes=placements,changed_nested_reads=events,
        distinct_candidate_gate_scores_by_program=positive,candidate_unsearched_bound_nats=unseen,
        omitted_mask_gain_upper_nats=max([0]+[u for u,_ in masks[max_fronts:]]))

def logprobs(cp,doc,bg):
    if 'gate' not in cp:return syn.logprobs(cp,doc,bg)
    g=cp['gate']
    return replay(doc,bg,cfg=cp['op'],slots=g['slots'],denominator=cp['denominator'],
        anchors=[bytes.fromhex(s) for s in g['anchors']],suppressed=g['suppressed'],ticket=cp['weight'])
