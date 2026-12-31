"""Joint exact finite-support controller topology/output-effect/price learning.
Uses actual common Column retained raw tuples. Unknown lexical mass stays bounded.
"""
from fractions import Fraction as F
from collections import defaultdict
from pretrain_architecture_common_column_20261231 import RewardObserver,Column,Transform
from pretrain_architecture_effect_synthesis_20261231 import EffectSpace,var,literal_wire
from pretrain_architecture_whole_value_oracle_20261231 import Literals,tuple_submeasure,Factor
from pretrain_architecture_topology_synthesis_20261231 import OPM2,complete_row,finish_rows

def factor_bound(f,allowed,words):
    # Exact for singleton allowed per actual raw literal; upper with
    # independent each-use relaxed choices for partial left ideals.
    A=f.A;V=[None]*len(f.rows)
    for i in range(len(f.rows)-1,-1,-1):
        if i not in f.reach:continue
        s,E=f.rows[i];D=[]
        for q in range(A.n):
            z=s*A.reward[q]
            for j,p,U in E:
                Q={q}
                for k,w in U:
                    if k==0:Q={A.emit(a,w)for a in Q}
                    else:Q={A.emit(a,b)for a in Q for b in allowed.get(w,words)}
                z+=p*max(V[j][a]for a in Q)
            D.append(z)
        V[i]=D
    return f.weight*V[0][A.start]

def joint_synthesize(contexts,lexical_budget,eta,wire_cap=None,incumbent=None,tuple_cap=None,work_cap=None,max_effects=None,evaluate_candidate=False,limits=None,alphabet=range(256)):
    eta=F(eta);assert eta>=0
    assert wire_cap is None or isinstance(wire_cap,int)and wire_cap>=0
    assert wire_cap is not None or eta>0,'pure reward use whole-value oracle or declare actual physical cap'
    A=[RewardObserver(c.events)for c in contexts];M=EffectSpace(A,max_effects,alphabet)
    gross=sum((a.range()[1]for a in A),F(0));best=None if incumbent is None else F(incumbent);bestcp=None
    # Incomplete transformation closure cannot safely restrict left ideals.
    if not M.complete:return dict(status='unresolved',score=best,upper=gross,checkpoint=None,reason='effect closure cap')
    words=M.words;effects=tuple(M.effect(w)for w in words);rep=dict(zip(effects,words));I=tuple(range(M.n))
    def compose(a,b):return tuple(b[i]for i in a)
    initial_sources=[];seen={};ids=[]
    for c in contexts:
        assert c.operations.count(None)==1
        z=[]
        for s in c.sources:
            k=id(s)
            if k not in seen:seen[k]=len(initial_sources);initial_sources.append(s)
            z.append(seen[k])
        ids.append(tuple(z))
    U=Literals(initial_sources);U.advance(lexical_budget);Fcts=[];mass=[];avail=[]
    for c,a,ix in zip(contexts,A,ids):
        V,m,s=tuple_submeasure(c,U.known,ix,tuple_cap)
        if s=='unavailable':return dict(status='unavailable',score=best,upper=None,checkpoint=None)
        mass.append(m);avail.append(s);j=c.operations.index(None)
        Fcts.extend(Factor(c,a,v,w,j)for v,w in V)
    if any(s!='available'for s in avail):
        return dict(status='unresolved',score=best,upper=gross,checkpoint=None,reason='prior feasibility not certified',known_mass=mass)
    residual_lo=sum((1-m)*a.range()[0]for m,a in zip(mass,A));residual_hi=sum((1-m)*a.range()[1]for m,a in zip(mass,A))
    root_bound=sum((factor_bound(f,{},words)for f in Fcts),F(0))+residual_hi
    keys=sorted({w for f in Fcts for w in f.uses})
    effect_cache={};left_cache={}
    def E(w):
        if w not in effect_cache:effect_cache[w]=M.effect(w)
        return effect_cache[w]
    def left(a):
        if a not in left_cache:left_cache[a]=tuple(sorted({rep[compose(a,b)]for b in effects},key=lambda w:(len(w),w)))
        return left_cache[a]
    def eval_candidate(t,known=None):
        nonlocal best,bestcp
        cp=OPM2.pack(t);fee=len(cp)
        if wire_cap is not None and fee>wire_cap:return
        if known is None:
            allow={w:(rep[E(t.apply(w))],)for w in keys};known=sum((factor_bound(f,allow,words)for f in Fcts),F(0))
        r=known+residual_lo-eta*fee
        if evaluate_candidate and any(m<1 for m in mass)and (best is None or known+residual_hi-eta*fee>best):
            z=F(0);ok=True
            for c in contexts:
                op=tuple(t if x is None else x for x in c.operations);a=Column(c.sources,c.program,op,c.predicates).price(c.events,limits=limits or {})
                if a['status']!='exact':ok=False;break
                z+=a['reward']
            if ok:
                v=z-eta*fee;assert r<=v<=known+residual_hi-eta*fee;r=v
        if best is None or r>best:best=r;bestcp=cp
    # Simple valid total native operation gives a real feasible price
    # incumbent if caller didn't provide one. No invented code prior.
    eval_candidate(Transform(0,(tuple((0,b'')for _ in range(256)),),(b'',)))
    if eta and best is not None:
        z=(root_bound-best)//eta;wire_cap=z if wire_cap is None else min(wire_cap,z)
    assert wire_cap is not None
    K=max(0,(wire_cap-6)//4)
    if K<1:
        return dict(status='optimal_declared'if best is not None else 'infeasible_declared',score=best,upper=best,checkpoint=bestcp,known_mass=mass,stats={'wire_cap':wire_cap,'states_cap':K})
    # Only actual learned-use raw literal keys constrain the prefix trie.
    T=[{}];ends=[False]
    for w in keys:
        q=0
        for x in w:
            if x not in T[q]:T[q][x]=len(T);T.append({});ends.append(False)
            q=T[q][x]
        ends[q]=True
    tasks=[]
    for i,r in enumerate(T):
        if ends[i]:tasks.append(('final',i))
        tasks.extend(('edge',i,x,j)for x,j in sorted(r.items()))
    q=[None]*len(T);q[0]=0;D={};final={};rowcache={}
    visits=0;prunes=0;leaves=0;capped=False;unknown=[]
    def code_lower(n):
        z=4+len(var(n))+len(var(0))
        for i in range(n):
            d=tuple(sorted((x,v)for (j,x),v in D.items()if j==i))
            if d not in rowcache:rowcache[d]=complete_row(dict(d))[0]
            z+=rowcache[d]+len(literal_wire(final.get(i,b'')))
        return z
    def possibilities(w):
        # Follow every already assigned tied route (even beyond the
        # current trie task). Once an unknown edge is reached, all possible
        # suffix emissions are in actual left ideal accumulated_effect*M.
        u=0;a=I
        for x in w:
            if (u,x)not in D:return left(a)
            u,v=D[u,x];a=compose(a,E(v))
        if u not in final:return left(a)
        return (rep[compose(a,E(final[u]))],)
    def visit(i,n):
        nonlocal visits,prunes,leaves,capped
        if capped:return
        if work_cap is not None and visits>=work_cap:capped=True;return
        visits+=1;b=code_lower(n)
        if b>wire_cap:prunes+=1;return
        allow={w:possibilities(w)for w in keys}
        known=sum((factor_bound(f,allow,words)for f in Fcts),F(0))
        hi=known+residual_hi-eta*b
        if best is not None and hi<=best:prunes+=1;return
        if i==len(tasks):
            t=finish_rows(D,final,n);assert len(OPM2.pack(t))==b
            assert all(len(v)==1 for v in allow.values())
            eval_candidate(t,known);leaves+=1
            if any(m<1 for m in mass)and hi>(best if best is not None else hi-1):unknown.append(hi)
            return
        w=tasks[i];u=q[w[1]];assert u is not None
        if w[0]=='final':
            if u in final:visit(i+1,n);return
            for y in words:
                final[u]=y;visit(i+1,n);del final[u]
                if capped:return
        else:
            x,j=w[2:];z=u,x
            if z in D:
                q[j]=D[z][0];visit(i+1,n);q[j]=None;return
            for v in range(min(K,n+1)):
                for y in words:
                    D[z]=(v,y);q[j]=v;visit(i+1,n+int(v==n));del D[z];q[j]=None
                    if capped:return
    try:visit(0,1)
    except RecursionError:capped=True
    if capped or K>128:unknown.append(root_bound-eta*10)
    upper=max(unknown+([best]if best is not None else []),default=None)
    complete=not capped and K<=128 and best is not None and upper==best
    return dict(status='optimal_declared'if complete else 'unresolved',score=best,upper=upper,checkpoint=bestcp,known_mass=mass,
                stats={'states_cap':K,'wire_cap':wire_cap,'known_literals':len(U.known),'retained_tuples':len(Fcts),'actual_used_raw_values':len(keys),'prefix_nodes':len(T),'visit':visits,'pruned':prunes,'leaves':leaves,'capped':capped,'left_ideals':len(left_cache),'row_cost_cache':len(rowcache),'unknown_leaves':len(unknown)})

def test_joint():
    import json,time
    from pretrain_architecture_whole_value_oracle_20261231 import fixtures
    from pretrain_architecture_topology_synthesis_20261231 import topology
    C=fixtures();M=EffectSpace([RewardObserver(c.events)for c in C]);Q=topology({b'a':b'x',b'aa':b'y'},M)
    fee=min(w for n,w,cp in Q['frontier']);assert fee==16
    # Two declared objective prices demonstrate why first optimize reward
    # then compress can be wrong. No empirical data or threshold tuning.
    out=[]
    for eta in [F(1,20),F(1,4)]:
        st=time.perf_counter();r=joint_synthesize(C,16,eta);sec=time.perf_counter()-st
        assert r['status']=='optimal_declared'
        if eta==F(1,20):assert r['score']==2-eta*16 and len(r['checkpoint'])==16
        else:assert r['score']==1-eta*11 and len(r['checkpoint'])==11 and r['score']>2-eta*16
        cp=r['checkpoint'];T=OPM2.unpack(cp)
        out.append({'eta':str(eta),'score':str(r['score']),'posthoc_reward_optimal_code_score':str(2-eta*fee),'wire':len(cp),'states':len(T.rows),'outputs':[T.apply(b'a').hex(),T.apply(b'aa').hex()],'seconds':sec,'stats':r['stats']})
    # Explicit physical cap and external OFF alternative.
    r=joint_synthesize(C,16,F(0),wire_cap=15);assert r['status']=='optimal_declared'and r['score']==1
    r=joint_synthesize(C,16,F(1,4),incumbent=F(0));assert r['status']=='optimal_declared'and r['score']==0 and r['checkpoint'] is None
    return {'priced':out,'wire15_score':'1','off_price_score':'0','checks':6}
if __name__=='__main__':
 import json
 print(json.dumps(test_joint(),sort_keys=True))
