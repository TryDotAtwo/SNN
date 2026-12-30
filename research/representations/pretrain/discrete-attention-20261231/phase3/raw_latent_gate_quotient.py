
"""Typed abstract feature-domain quotient for exact raw-latent-v2 score evaluation.

A provider is a PROOF CONTRACT for the exact kernel implementation/config:
for each supported role its finite features include every possible use on the
fixed observed documents, all latent states and all candidate checkpoints.
Unsupported role preserves exact tree identity. No observed-score fitting.
"""
import json
from raw_latent_certified import _gate
from raw_latent_shared_candidates import score_batched

def json_key(x):return json.dumps(x,sort_keys=True,separators=(',',':'))

def feature_quotient(cps,docs,provider,*,score_only=True):
    """Return groups of identical evidence scores under the provider proof.
    Conservative equality signatures; unequal signatures never imply unequal scores.
    Group proof version must be tied to caller's exact factory implementation.
    """
    if not cps:raise ValueError("candidate set")
    if any(cp['format']!='raw-latent-v2' or cp['kernel']!=cps[0]['kernel'] for cp in cps):
        raise ValueError("same exact kernel required by feature provider")
    docs=[bytes(d) for d in docs]
    K=len(cps)
    meta=[json_key({k:v for k,v in cp.items() if k!='gates'}) for cp in cps]
    roles=sorted(set().union(*(cp['gates'].keys() for cp in cps)))
    sig=[[] for _ in cps]
    stats=dict(candidate_count=K,roles_seen=len(roles),roles_differing=0,
               roles_abstract=0,role_contexts=0,unique_tree_den_pairs=0,
               gate_evaluations=0,signature_items=0)
    for role in roles:
        # Canonical semantics for a gate in this batch, exact JSON tree identity.
        keys=[(cp['denominator'],json_key(cp['gates'].get(role))) for cp in cps]
        uniq={}
        for i,k in enumerate(keys):uniq.setdefault(k,i)
        if len(uniq)==1:continue
        stats['roles_differing']+=1;stats['unique_tree_den_pairs']+=len(uniq)
        features=provider(role,docs,score_only)
        if features is None:
            for i,k in enumerate(keys):sig[i].append((role,'tree',k))
            stats['signature_items']+=K
            continue
        # Keep exact typed feature values. Provider may enumerate many repeated
        # contexts; dedup only by actual tuple equality, not approximate hash.
        unique=list(dict.fromkeys(tuple(v) for v in features))
        stats['roles_abstract']+=1;stats['role_contexts']+=len(unique)
        vals={}
        for k,i in uniq.items():
            # Action0 determined by normalization from action1.
            vals[k]=tuple(_gate(cps[i],(role,v,1)) for v in unique)
            stats['gate_evaluations']+=len(unique)
        for i,k in enumerate(keys):sig[i].append((role,'law',vals[k]))
        stats['signature_items']+=K*len(unique)
    groups={}
    for i in range(K):groups.setdefault((meta[i],tuple(sig[i])),[]).append(i)
    out=list(groups.values());stats['groups']=len(out)
    stats['eliminated_score_replays']=K-len(out)
    return out,stats

def quotient_best(bounds,groups):
    """Bounds indexed by original candidate, groups verified score-equality.
    Within a group prefer smallest original index; exact tie even if interval wide.
    """
    reps=[min(g) for g in groups]
    i=max(reps,key=lambda j:(bounds[j][0],-j))
    if all(j==i or (bounds[i][0],-i)>=(bounds[j][1],-j) for j in reps):return i
    return None

def quotient_relation(old,new,bounds,groups):
    if any(old in g and new in g for g in groups):return 'no_strict_gain'
    if bounds[new][0]>bounds[old][1]:return 'strictly_improves'
    if bounds[new][1]<=bounds[old][0]:return 'no_strict_gain'
    return 'unresolved'

def score_with_quotient(cps,kernel,docs,provider,*,state_cap,joint_pair_cap,digits,
                        gate_cache_cap,validate=True):
    """Executable structural score deduplication + resource grouping. Selector
    must price provider/domain/signature work and choose it only when justified.
    The exact likelihood/rank contract preserved; no final state equivalence.
    """
    docs=[bytes(d) for d in docs]
    groups,stats=feature_quotient(cps,docs,provider)
    reps=[g[0] for g in groups]
    v,ledger=score_batched([cps[i] for i in reps],kernel,docs,state_cap=state_cap,
                           joint_pair_cap=joint_pair_cap,digits=digits,
                           gate_cache_cap=gate_cache_cap,validate=validate)
    out=[None]*len(cps)
    for g,p in zip(groups,v):
        for i in g:out[i]=p
    return out,groups,dict(quotient=stats,evaluation=ledger)

def _internal_nodes(n):
    if n<2:return set()
    def walk(a,b,k):
        if b-a==1:return set()
        m=(a+b)//2
        return {k}|walk(a,m,2*k+1)|walk(m,b,2*k+2)
    return walk(0,n,0)

def span_bank_provider(spec):
    """Explicit external proof for the CURRENT versioned RawSpanBank code.
    The role schema follows the factory's exact branch grammar, not arbitrary
    checkpoint names or measured sampled states. Caller ensures implementation
    matches that code. Unknown role remains unsupported (conservative).
    """
    H,D=spec['history'],spec['hops']
    if spec!={'name':'raw-span-bank','version':1,'history':H,'hops':D}:raise ValueError('exact factory spec required; implementation proof remains external')
    if type(H)is not int or H<2 or type(D)is not int or D<0:raise ValueError("spec")
    ids=set().union(*(_internal_nodes(n) for n in range(1,H+1)))
    ri=set().union(*(_internal_nodes(n) for n in range(1,H)))
    phase={'boundary':'boundary','write':'write','read':'read'}
    for k in ids:
        phase[f'write-source{k}']='write'
        phase[f'read-source{k}']='read'
    for k in ri:phase[f'write-relation{k}']='write'
    for d in range(D):
        phase[f'follow{d}']='read'
        for k in ids:phase[f'read-rel{d}.{k}']='read'
    # Context domain reusable within all roles of same proved feature type.
    memo={}
    def provide(role,docs,score_only):
        kind=phase.get(role)
        if kind is None:return None
        # Every invocation here from one fixed corpus; key by actual bytes/reset
        # and consumer flag, not weak model/benchmark identity.
        key=(kind,tuple(docs),score_only)
        if key in memo:return memo[key]
        seen=set();out=[]
        def add(v):
            if v not in seen:seen.add(v);out.append(v)
        for doc in docs:
            prev=pp=256
            for t,x in enumerate(doc):
                if kind=='read':
                    for b in (0,1):add((prev,pp,b))
                elif t+1<len(doc) or not score_only:
                    if kind=='boundary':add((x,prev,pp))
                    else:
                        for b in (0,1):add((x,prev,pp,b))
                pp,prev=prev,x
        memo[key]=out;return out
    return provide

def regression(fixture,RawSpanBank,independent,shared):
    import copy,time,math
    cp=fixture['ck'];f=RawSpanBank(history=cp['kernel']['history'],hops=cp['kernel']['hops'])
    models=[copy.deepcopy(cp)];labels=['incumbent']
    for role,tree in cp['gates'].items():
        for j,n in enumerate(tree):
            if 'k' in n:
                for d in (-1,1):
                    k=n['k']+d
                    if 0<=k<=cp['denominator']:
                        q=copy.deepcopy(cp);q['gates'][role][j]['k']=k;models.append(q);labels.append((role,j,k))
    K=len(models);res={}
    for split in ('fit','unseen_names'):
        docs=[d.encode('ascii') for d in fixture[split]]
        # Fresh provider each run; include domain construction and serialization.
        def qpath():
            return score_with_quotient(models,f,docs,span_bank_provider(cp['kernel']),
                state_cap=64,joint_pair_cap=K*64,digits=None,gate_cache_cap=None)
        def spath():
            return shared.score_many(models,f,docs,state_cap=64,joint_pair_cap=K*64,digits=None,gate_cache_cap=None)
        exact,full=spath();Q,g,log=qpath();assert Q==exact
        # Every predicted score equivalence independently checked on full exact results.
        for c in g:assert all(exact[i]==exact[c[0]] for i in c)
        times={'full':[],'quotient':[]}
        for rep in range(3):
            for name,fn in ([('full',spath),('quotient',qpath)] if rep%2==0 else [('quotient',qpath),('full',spath)]):
                t=time.perf_counter();q=fn();times[name].append(time.perf_counter()-t);assert q[0]==exact
        # A deliberately bounded relation check: exact proofs of equal score
        # survive broad likelihood intervals, no need to resolve common tail.
        B,gb,lb=score_with_quotient(models,f,docs,span_bank_provider(cp['kernel']),
             state_cap=1,joint_pair_cap=K,digits=24,gate_cache_cap=None)
        from fractions import Fraction
        for a,b in zip(B,exact):assert Fraction(a[0])<=b[0]<=Fraction(a[1])
        eq_old=[i for i in range(1,K) if quotient_relation(0,i,B,gb)=='no_strict_gain'
                and any(0 in z and i in z for z in gb)]
        # Different equivalent groups can have exact score ties not proved by
        # feature signatures. We count only certified group identities.
        opts0=sum(s['emission_options']+s['transition_options'] for s in full)
        opts1=sum(s['emission_options']+s['transition_options'] for gr in log['evaluation'] for s in gr['docs'])
        pairs0=sum(s['active_pairs'] for s in full)
        pairs1=sum(s.get('active_pairs',s.get('expanded',0)) for gr in log['evaluation'] for s in gr['docs'])
        res[split]=dict(groups=g,group_labels=[[labels[i] for i in z] for z in g],
             quotient=log['quotient'],candidate_count=K,
             exact_best=quotient_best(exact,g),
             equality_old_even_bounded=eq_old,options_full=opts0,options_quotient=opts1,
             active_pairs_full=pairs0,active_pairs_quotient=pairs1,times=times)
    return res
