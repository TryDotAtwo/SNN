
"""Shared structural evaluation for raw-latent-v2 gate candidates.

Proof preconditions: identical exact kernel implementation/config, complete
canonical state identities in one common fresh causal arena, pure kernel laws.
Candidates may change normalized gate trees/probabilities and background,
NOT the state/branch-generating program unless a separate equivalence proof.
All branch skeleton calls, candidate weights, maps and caches are charged.
"""
import json
from fractions import Fraction
from raw_latent_certified import Outward,_prepare,_gate,generic_suffix_steps,score_documents

def relation(old,candidate):
    """Strict improvement only. An overlap is NOT a gain or evidence of a tie."""
    if candidate[0]>old[1]:return 'strictly_improves'
    if candidate[1]<=old[0]:return 'no_strict_gain'
    return 'unresolved'

def best_identity(bounds):
    """Exact deterministic max identity (first index wins equal score), or None."""
    i=max(range(len(bounds)),key=lambda k:(bounds[k][0],-k))
    if all(j==i or (bounds[i][0],-i)>=(b[1],-j) for j,b in enumerate(bounds)):return i
    return None

class SharedGate:
    """Exact structural gate-tree IDs, not fingerprints; per-cut optional cache."""
    def __init__(self,cps,cache_cap):
        self.cps=cps;self.cap=cache_cap;self.pool={};self.ids=[]
        for cp in cps:
            d={}
            for role,tree in cp['gates'].items():
                s=json.dumps(tree,sort_keys=True,separators=(',',':'))
                d[role]=self.pool.setdefault(s,len(self.pool)+1)
            self.ids.append(d)
        self.cache={}
    def clear(self):self.cache.clear()
    def weigh(self,i,options,stats,validate):
        out=[];total=Fraction(0);cp=self.cps[i];den=cp['denominator']
        # Actual option skeleton created once but weights differ per candidate.
        for dest,uses in options:
            p=Fraction(1)
            for use in uses:
                stats['gate_uses']+=1
                role,feat,action=use;key=(den,self.ids[i].get(role,0),feat,action)
                can_cache=self.cap!=0
                if can_cache:
                    try:hash(key)
                    except TypeError:can_cache=False
                if can_cache and key in self.cache:
                    v=self.cache[key];stats['gate_cache_hits']+=1
                else:
                    v=_gate(cp,use);stats['gate_walks']+=1
                    if can_cache and (self.cap is None or len(self.cache)<self.cap):
                        self.cache[key]=v
                        stats['gate_cache_peak']=max(stats['gate_cache_peak'],len(self.cache))
                p*=v
            total+=p
            if p:out.append((dest,p))
        if validate and total!=1:raise ValueError("non-normalized options")
        stats['weighted_option_pairs']+=len(options)
        stats['max_weighted_list']=max(stats['max_weighted_list'],len(out))
        return out

def score_many_document(cps,kernel,doc,*,state_cap,joint_pair_cap,digits,
                        gate_cache_cap,validate=True,suffix_steps=generic_suffix_steps):
    """Exact or directed interval per candidate; cap applies independently.
    joint_pair_cap admits worst-case sum of one candidate-frontier count.
    It does NOT bound all maps/arenas/branch objects, nor time.
    Kernel.fresh() or true stateless reset required.
    """
    if not cps:raise ValueError("candidate set")
    if type(state_cap)is not int or state_cap<1:raise ValueError("state cap")
    if type(joint_pair_cap)is not int or joint_pair_cap<1:raise ValueError("pair cap")
    if gate_cache_cap is not None and (type(gate_cache_cap)is not int or gate_cache_cap<0):
        raise ValueError("cache cap")
    if any(cp['format']!='raw-latent-v2' or cp['kernel']!=kernel.spec or type(cp['denominator'])is not int or cp['denominator']<2 for cp in cps):
        raise ValueError("same exact kernel/config required")
    enabled=[i for i,cp in enumerate(cps) if cp['enabled']]
    if len(enabled)*state_cap>joint_pair_cap:raise ValueError("joint frontier reserve insufficient")
    kernel=kernel.fresh() if hasattr(kernel,'fresh') else kernel
    doc=bytes(doc);T=len(doc);op=Outward(digits);K=len(cps)
    stats=dict(union_states=0,active_pairs=0,emission_options=0,transition_options=0,
               weighted_option_pairs=0,gate_uses=0,gate_walks=0,gate_cache_hits=0,
               gate_cache_peak=0,gate_tree_ids=0,bg_groups=0,suffix_groups=0,
               max_skeleton_list=0,max_weighted_list=0,union_width_peak=0,
               retained_pairs_peak=0,frontier_pair_records_peak=0,max_candidate_width=0,
               omitted_events=0,priority_comparisons=0,terminal_union_skipped=0)
    gates=SharedGate(cps,gate_cache_cap);stats['gate_tree_ids']=len(gates.pool)
    # Exact configuration equality, with actual serialization cost in elapsed time.
    bg_pool={};bg=[];bids=[]
    for cp in cps:
        k=json.dumps((cp['order'],cp['base']),sort_keys=True,separators=(',',':'))
        if k not in bg_pool:bg_pool[k]=(len(bg_pool),_prepare(cp,doc))
        id_,b=bg_pool[k];bids.append(id_);bg.append(b)
    stats['bg_groups']=len(bg_pool)
    suffix_pool={};suf=[]
    for i,cp in enumerate(cps):
        # For the default generic provider, these fields completely determine
        # suffix law; custom proof providers may depend on other checkpoint fields.
        k=(bids[i],cp['denominator'],cp['enabled']) if suffix_steps is generic_suffix_steps else i
        if k not in suffix_pool:
            steps=list(suffix_steps(cp,doc,bg[i]))
            if len(steps)!=T or any(not(0<=l<=u<=1) for l,u in steps):raise ValueError("suffix bound")
            arr=[op.one]*(T+1)
            for t in reversed(range(T)):
                l,u=steps[t];arr[t]=op.mul((op.lift(l)[0],op.lift(u)[1]),arr[t+1])
            suffix_pool[k]=arr
        suf.append(suffix_pool[k])
    stats['suffix_groups']=len(suffix_pool)
    finals=[op.zero]*K;omitted=[op.zero]*K
    for i in range(K):
        if i not in enabled:
            z=op.one
            for b in bg[i]:z=op.mul(z,op.lift(b))
            finals[i]=z
    if not T:
        return [op.one]*K,stats
    def omit(i,p,t):
        omitted[i]=op.add(omitted[i],op.mul(p,suf[i][t]));stats['omitted_events']+=1
    alpha=[{} for _ in cps]
    for i in enabled:alpha[i]={kernel.initial():op.one}
    prev=pp=256
    for t,x in enumerate(doc):
        ctx=(prev,pp);gates.clear();union={}
        for i in enabled:
            for s in alpha[i]:union.setdefault(s,[]).append(i)
        if not union:break
        n=sum(len(alpha[i]) for i in enabled)
        stats['union_states']+=len(union);stats['active_pairs']+=n
        stats['union_width_peak']=max(stats['union_width_peak'],len(union))
        stats['retained_pairs_peak']=max(stats['retained_pairs_peak'],n)
        stats['max_candidate_width']=max(stats['max_candidate_width'],max(len(alpha[i]) for i in enabled))
        em=[{} for _ in cps]
        # Generate predictive skeleton once per state; all before any transition.
        for s,ids in union.items():
            options=kernel.emissions(s,ctx)
            stats['emission_options']+=len(options);stats['max_skeleton_list']=max(stats['max_skeleton_list'],len(options))
            for i in ids:
                r=Fraction(1,cps[i]['denominator']);b=bg[i][t];g=r*b
                for name,p in gates.weigh(i,options,stats,validate):
                    if name is None:g+=(1-r)*p*b
                    elif type(name)is not int or not 0<=name<256:raise ValueError("invalid output")
                    elif name==x:g+=(1-r)*p
                if not 0<g<=1:raise ValueError("row likelihood")
                em[i][s]=op.mul(alpha[i][s],op.lift(g))
        stats['frontier_pair_records_peak']=max(stats['frontier_pair_records_peak'],2*n)
        if t==T-1:
            for i in enabled:
                for p in em[i].values():finals[i]=op.add(finals[i],p)
            stats['terminal_union_skipped']+=len(union);break
        next_=[{} for _ in cps];pairs=0
        for s,ids in union.items():
            options=kernel.transitions(s,x,ctx)
            stats['transition_options']+=len(options);stats['max_skeleton_list']=max(stats['max_skeleton_list'],len(options))
            for i in ids:
                follow=next_[i]
                for dest,w in gates.weigh(i,options,stats,validate):
                    p=op.mul(em[i][s],op.lift(w))
                    if dest in follow:follow[dest]=op.add(follow[dest],p)
                    elif len(follow)<state_cap:follow[dest]=p;pairs+=1
                    else:
                        stats['priority_comparisons']+=len(follow)
                        worst=min(follow,key=lambda k:follow[k][1])
                        if p[1]>follow[worst][1]:
                            omit(i,follow.pop(worst),t+1);follow[dest]=p
                        else:omit(i,p,t+1)
                stats['frontier_pair_records_peak']=max(stats['frontier_pair_records_peak'],2*n+pairs)
        if pairs>joint_pair_cap:raise ValueError("pair cap violated")
        alpha=next_;pp,prev=prev,x
    if hasattr(kernel,'B') and hasattr(kernel.B,'node'):stats['bank_nodes_final']=len(kernel.B.node)
    if hasattr(kernel,'C'):
        stats['content_keys_final']=len(kernel.C.keys)
        stats['content_index_entries_final']=len(kernel.C.at)+len(kernel.C.half)
    return [op.add(finals[i],omitted[i]) for i in range(K)],stats

def score_many(cps,kernel,docs,**kwargs):
    op=Outward(kwargs['digits']);res=[op.one]*len(cps);ledger=[]
    for d in docs:
        q,s=score_many_document(cps,kernel,d,**kwargs)
        res=[op.mul(a,b) for a,b in zip(res,q)];ledger.append(s)
    return res,ledger


def score_batched(cps,kernel,docs,*,state_cap,joint_pair_cap,digits,gate_cache_cap,
                  validate=True,suffix_steps=generic_suffix_steps):
    """Group by the actual declared candidate-frontier record budget; no arbitrary
    batch-size constant. The caller/selector prices full physical resources and
    may choose another backend. Does not decrease state_cap silently."""
    if type(joint_pair_cap)is not int or joint_pair_cap<state_cap:
        raise ValueError("one full declared candidate frontier does not fit")
    docs=list(docs);groups=[];cur=[];used=0
    for i,cp in enumerate(cps):
        cost=state_cap if cp['enabled'] else 0
        if cur and used+cost>joint_pair_cap:groups.append(cur);cur=[];used=0
        cur.append(i);used+=cost
    if cur:groups.append(cur)
    out=[None]*len(cps);ledger=[]
    for g in groups:
        if len(g)==1:
            b,s=score_documents(cps[g[0]],kernel,docs,state_cap=state_cap,digits=digits,
                                suffix_steps=suffix_steps,validate=validate)
            out[g[0]]=b;ledger.append(dict(indices=g,path='direct',docs=s))
        else:
            b,s=score_many([cps[i] for i in g],kernel,docs,state_cap=state_cap,
                           joint_pair_cap=joint_pair_cap,digits=digits,
                           gate_cache_cap=gate_cache_cap,validate=validate,suffix_steps=suffix_steps)
            for i,a in zip(g,b):out[i]=a
            ledger.append(dict(indices=g,path='shared',docs=s))
    return out,ledger

def acceptance_bounds(old_interval,new_interval):
    """Consumer may refine either score using admissible replay. Cache an old
    interval only with matching immutable checkpoint, raw tape and exact kernel.
    This helper never turns overlap into equality or silently spends more."""
    return relation(old_interval,new_interval)

def regression(fixture,RawSpanBank,independent):
    import copy,time,math
    cp=fixture['ck'];kernel=RawSpanBank(history=cp['kernel']['history'],hops=cp['kernel']['hops'])
    # Complete adjacent grid-neighbor set for every existing learned gate leaf.
    # No site chosen by target score; all tied occurrences change.
    models=[copy.deepcopy(cp)];labels=['incumbent']
    for role,tree in cp['gates'].items():
        for j,node in enumerate(tree):
            if 'k' in node:
                for delta in (-1,1):
                    k=node['k']+delta
                    if 0<=k<=cp['denominator']:
                        q=copy.deepcopy(cp);q['gates'][role][j]['k']=k
                        models.append(q);labels.append((role,j,k))
    docs=[d.encode('ascii') for d in fixture['fit']];K=len(models)
    def separate():
        L=[];stats=[]
        for q in models:
            a,s=independent.score_documents(q,kernel,docs,state_cap=10000,digits=None)
            L.append(a);stats.extend(s)
        return L,stats
    def shared(cache,cap=10000,digits=None):
        return score_many(models,kernel,docs,state_cap=cap,joint_pair_cap=K*cap,
                          digits=digits,gate_cache_cap=cache)
    # Independent exact vector and shared exact vectors must match.
    exact,sep=separate();assert all(a[0]==a[1] for a in exact)
    E,sh0=shared(0);F,sh1=shared(None);assert E==exact==F
    # Equal true contract; timing interleaved and repeated after warmup.
    ts={'separate':[],'shared_no_cache':[],'shared_cache':[]}
    for rep in range(3):
        jobs=[('separate',separate),('shared_no_cache',lambda:shared(0)),('shared_cache',lambda:shared(None))]
        if rep%2:jobs.reverse()
        for name,fn in jobs:
            t=time.perf_counter();v,_=fn();ts[name].append(time.perf_counter()-t);assert v==exact
    def ssum(s,keys):return {k:sum(x[k] for x in s) for k in keys}
    def smax(s,keys):return {k:max(x[k] for x in s) for k in keys}
    sd=ssum(sep,['expanded','emission_options','transition_options','gate_uses'])
    sd.update(smax(sep,['retained_peak','frontier_mass_records_peak','bank_nodes_final','max_options']))
    def ledger(s):
        a=ssum(s,['union_states','active_pairs','emission_options','transition_options','weighted_option_pairs',
                  'gate_uses','gate_walks','gate_cache_hits','omitted_events','priority_comparisons'])
        a.update(smax(s,['union_width_peak','retained_pairs_peak','frontier_pair_records_peak','gate_cache_peak',
                         'bank_nodes_final','max_skeleton_list','max_candidate_width']))
        return a
    # Bounded run may retain different prefixes than separate due union order;
    # correctness is enclosure, not equality of approximate beams.
    bounded=[]
    for cap in [1,4,16,32,64]:
        v,s=shared(None,cap,32)
        for a,b in zip(v,exact):assert Fraction(a[0])<=b[0]<=Fraction(a[1])
        w=best_identity(v);old=exact[0][0]
        possible=sum(Fraction(a[1])>=old for a in v)
        positive=sum(Fraction(a[0])>old for a in v)
        relative=[relation(v[0],a) for a in v[1:]]
        bounded.append(dict(cap=cap,certified_best=w,positive_vs_exact_old=positive,
            possible_vs_exact_old=possible,positive_vs_bounded_old=relative.count('strictly_improves'),
            unresolved_vs_bounded_old=relative.count('unresolved'),ledger=ledger(s)))
    win=best_identity(exact);assert win is not None
    # Candidate chosen on fit only; evaluate this one selected neighbor on unseen-name
    # diagnostic afterwards, not tune using unseen outcomes.
    unseen=[d.encode('ascii') for d in fixture['unseen_names']]
    old_u,_=independent.score_documents(models[0],kernel,unseen,state_cap=10000,digits=None)
    win_u,_=independent.score_documents(models[win],kernel,unseen,state_cap=10000,digits=None)
    _,full_s=shared(None,64,32)
    qts={'bounded32':[],'full64':[]}
    for rep in range(3):
        paths=[('bounded32',32),('full64',64)]
        if rep%2:paths.reverse()
        for name,cap in paths:
            t=time.perf_counter();v,_=shared(None,cap,32)
            qts[name].append(time.perf_counter()-t);assert best_identity(v)==win
    t=time.perf_counter()
    batch,bledger=score_batched(models,kernel,docs,state_cap=64,joint_pair_cap=4*64,
                                 digits=None,gate_cache_cap=None)
    batch_seconds=time.perf_counter()-t;assert batch==exact
    batch_peak=max((max(d.get('frontier_pair_records_peak',d.get('frontier_mass_records_peak',0))
                      for d in g['docs']) for g in bledger),default=0)
    return dict(selected_unseen_exact_equal=win_u[0]==old_u[0],selected_unseen_log_gain=math.log(float(win_u[0]/old_u[0])),
                bounded_rank_seconds=qts,
                batch_plan=dict(groups=[len(g['indices']) for g in bledger],pair_cap=256,
                                peak_frontier_records=batch_peak,seconds=batch_seconds),
                candidates=K,labels=labels,exact_best=win,best_label=labels[win],
                true_log_gain_over_old=math.log(float(exact[win][0]/exact[0][0])),
                exact_improving=sum(a[0]>exact[0][0] for a in exact),separate=sd,
                shared_no_cache=ledger(sh0),shared_cache=ledger(sh1),
                times_seconds=ts,bounded=bounded)
