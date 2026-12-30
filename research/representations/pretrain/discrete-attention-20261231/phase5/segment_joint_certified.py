
"""Exact fixed-prefix segment likelihood and joint finite gate/operation factors.

All alternative source traces must be causal functions of the raw prefix and
frozen program, independent of unobserved segmentation and selected readout.
No source program is fitted here. q exact rational positive background masses.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from itertools import product
from math import prod
from bisect import bisect_left

class Tape:
    # row[s] = (operation_variable, {op_value:(gate_variable_or_None, source_or_None)})
    # typed variable IDs supplied, e.g. ('g',z), ('o',v).
    def __init__(self,doc,q,rows,domains):
        self.doc=bytes(doc);self.q=tuple(q);self.T=len(doc);self.domains=domains
        if len(q)!=self.T or len(rows)!=self.T or any(not isinstance(v,F) or not 0<v<=1 for v in q):
            raise ValueError("exact positive background/row shape")
        self.rows=[];self.stats=Counter()
        boost={}
        for s,(ov,alts) in enumerate(rows):
            if ov not in domains or set(alts)!=set(domains[ov]):raise ValueError("operation domain coverage")
            out={};lcp={}
            for o in domains[ov]:
                gv,raw=alts[o]
                if gv is not None and (gv==ov or gv not in domains or any(not isinstance(x,F) or not 0<=x<1 for x in domains[gv])):
                    raise ValueError("positive background reserved")
                r=bytes(raw) if raw else None
                if r is None or gv is None:
                    # gate=None is fixed zero; observed source never emitted.
                    out[o]=(None,False,0,0,None,None,F(0));continue
                if r not in lcp:
                    m=0
                    while m<len(r) and s+m<self.T:
                        self.stats['lcp_byte_comparisons']+=1
                        if r[m]!=self.doc[s+m]:break
                        m+=1
                    lcp[r]=m;self.stats['unique_source_outcomes']+=1
                m=lcp[r];L=len(r)
                full=s+L if m==L else None
                end=full if full is not None else (self.T if s+m==self.T else None)
                if end is None:b=F(0)
                else:
                    k=(s,end)
                    if k not in boost:
                        boost[k]=1/prod(self.q[s:end],start=F(1));self.stats['boost_factor_products']+=end-s;self.stats['boost_unique_ranges']+=1
                    b=boost[k]
                out[o]=(gv,True,L,m,full,end,b)
                self.stats['source_option_occurrences']+=1
            self.rows.append((ov,out))
        self.stats['compiled_rows']=self.T
    def assignment_outcome(self,s,a):
        ov,opts=self.rows[s];gv,has,L,m,full,end,b=opts[a[ov]]
        g=a[gv] if has and gv is not None else F(0)
        return g,has,L,m,full,end,b
    def prefixes(self,a,*,with_ledger=False):
        """All raw prefix probabilities L_t, exact signed mass scheduling.
        Future F boundary exits and pending start/expiry events retained only
        until processed; output vector itself costs O(T). No forced EOS.
        """
        ends={0:F(1)};delta={};active=F(0);L=[];peak=0
        def add(tab,k,v):tab[k]=tab.get(k,F(0))+v
        for t in range(self.T+1):
            f=ends.pop(t,F(0));active+=delta.pop(t,F(0))
            if active<0:raise ArithmeticError("negative exact pending mass")
            L.append(f+active)
            if t==self.T:break
            g,has,n,m,full,end,b=self.assignment_outcome(t,a)
            add(ends,t+1,f*(1-g)*self.q[t])
            if has and g:
                z=f*g
                if full is not None:add(ends,full,z)
                stop=t+min(m,n-1)
                if stop>=t+1:
                    add(delta,t+1,z);add(delta,stop+1,-z)
            peak=max(peak,len(ends)+len(delta))
        return (L,peak) if with_ledger else L
    def score(self,a):
        """Final raw-prefix likelihood relative to frozen one-byte BG.
        Strong compressed active-event recursion, no forced boundary.
        """
        events=[]
        for s in range(self.T):
            g,has,L,m,full,end,b=self.assignment_outcome(s,a)
            if g:events.append((s,g,end,b))
        pos=[x[0] for x in events]
        U=[F(1)]*(len(events)+1)
        for k in range(len(events)-1,-1,-1):
            s,g,end,b=events[k]
            U[k]=(1-g)*U[k+1]+(g*b*U[bisect_left(pos,end)] if end is not None else 0)
        return U[0]
    def upper(self,domains):
        """Exact row-consistent relaxation: shared variable identity relaxed
        across starts, not within a local selected operation/gate pair.
        Returns upper and one locally maximizing choice trace.
        """
        U=[F(1)]*(self.T+1);choices=[]
        for s in range(self.T-1,-1,-1):
            ov,opts=self.rows[s];best=None;arg=None
            for o in domains[ov]:
                gv,has,L,m,full,end,b=opts[o]
                if not has:
                    value=U[s+1];g=F(0)
                else:
                    gs=domains[gv];C=b*U[end] if end is not None else F(0)
                    # local affine in the SELECTED gate's probability
                    g=max(gs) if C>U[s+1] else min(gs)
                    value=(1-g)*U[s+1]+g*C
                if best is None or value>best:best=value;arg=(ov,o,gv,g)
            U[s]=best;choices.append(arg)
        return U[0],choices[::-1]
    def blocks(self,domains,all_horizons=False):
        """Union mandatory cuts; true for every candidate in given domains.
        For all-horizon cuts a currently compatible pending segment is
        relevant even if later mismatched before final observation.
        """
        if not self.T:return []
        cut=[0];reach=0
        for c in range(1,self.T):
            s=c-1;ov,opts=self.rows[s]
            for o in domains[ov]:
                gv,has,L,m,full,end,b=opts[o]
                if not has or max(domains[gv])==0:continue
                if all_horizons:
                    # pending across cut up to min(match,len-1), inclusive
                    reach=max(reach,s+min(m,L-1)+1)
                elif end is not None:reach=max(reach,end)
            if reach<=c:cut.append(c)
        cut.append(self.T)
        return list(zip(cut,cut[1:]))
    def block_signature(self,l,h,domains,order):
        """Relative likelihood block signature. All copy endpoints internal or
        at terminal boundary by union-cut proof. Exact stable identities;
        incompatible copy retains (1-g), absent row=1.
        """
        scope=set();rr=[]
        for s in range(l,h):
            ov,opts=self.rows[s];out=[]
            for o in domains[ov]:
                gv,has,L,m,full,end,b=opts[o]
                if not has or max(domains[gv])==0:
                    desc=('off',)
                else:
                    if end is not None and end>h:raise ValueError("invalid mandatory cut")
                    gr=('var',gv) if len(domains[gv])>1 else ('const',domains[gv][0])
                    desc=('on',gr,None if end is None else end-l,b)
                out.append(desc)
            if all(x==out[0] for x in out):row=('fixed',out[0])
            else:row=('choice',ov,tuple(out));scope.add(ov)
            ds=[out[0]] if row[0]=='fixed' else out
            for desc in ds:
                if desc[0]=='on' and desc[1][0]=='var':scope.add(desc[1][1])
            rr.append(row)
        sc=tuple(sorted(scope,key=order.__getitem__))
        return sc,tuple(rr)

def eval_signature(signature,a,domains):
    T=len(signature);f=[F(0)]*(T+1);f[0]=F(1)
    for s,row in enumerate(signature):
        desc=row[1] if row[0]=='fixed' else row[2][domains[row[1]].index(a[row[1]])]
        if desc[0]=='off':f[s+1]+=f[s];continue
        _,gr,end,b=desc;g=a[gr[1]] if gr[0]=='var' else gr[1]
        f[s+1]+=f[s]*(1-g)
        if end is not None:f[end]+=f[s]*g*b
    return f[-1]

def factorize(tapes,domains,entry_cap=None,work_cap=None):
    """Compile exact sum-over-path block factors BEFORE maximizing any tied
    variable. Dedup identical relative block programs by exact signature.
    Returned refusal does not claim exact result.
    """
    order={v:i for i,v in enumerate(domains)};groups=Counter();hist=Counter()
    for tape in tapes:
        for l,h in tape.blocks(domains):
            sc,sig=tape.block_signature(l,h,domains,order)
            groups[sc,sig]+=1;hist[len(sc)]+=1
    scopes=set(sc for sc,_ in groups)
    def size(sc):return prod(len(domains[v]) for v in sc)
    entries=sum(size(sc) for sc in scopes)
    work=sum(size(sc)*len(sig) for sc,sig in groups)
    stats=dict(blocks=sum(groups.values()),unique_signatures=len(groups),scope_hist=dict(hist),
              aggregate_scopes=len(scopes),table_entries_required=entries,
              signature_row_evaluations=work)
    if (entry_cap is not None and entries>entry_cap) or (work_cap is not None and work>work_cap):
        return None,stats
    factors={}
    for (sc,sig),mult in groups.items():
        tab=factors.setdefault(sc,{})
        for vals in product(*(domains[v] for v in sc)):
            a=dict(zip(sc,vals));x=eval_signature(sig,a,domains)**mult
            tab[vals]=tab.get(vals,F(1))*x
    stats['max_exact_entry_bits']=max((max(v.numerator.bit_length(),v.denominator.bit_length()) for tab in factors.values() for v in tab.values()),default=1)
    return list(factors.items()),stats

def score_factors(factors,a):
    return prod((tab[tuple(a[v] for v in sc)] for sc,tab in factors),start=F(1))

def eliminate(factors,domains,entry_cap=None,work_cap=None,unaries=None):
    """Exact max-product after latent path sums. Positive rational weight and
    lex secondary integer rank preserve fixed global domain preference.
    Entry cap counts live factor/backpointer records, not bytes.
    """
    variables=list(domains);order={v:i for i,v in enumerate(variables)}
    stride={};s=1
    for v in reversed(variables):stride[v]=s;s*=len(domains[v])
    input_entries=sum(len(tab) for _,tab in factors)
    initial_live=2*input_entries+sum(len(domains[v]) for v in variables)
    stats=dict(bucket_assignment_evals=0,factor_multiplies=0,backpointer_entries=0,
              peak_live_entries=initial_live,max_bucket_scope=0,plan_bucket_calls=0,
              retained_input_entries=input_entries)
    if entry_cap is not None and initial_live>entry_cap:return None,stats
    fs=[(sc,{a:(p,0) for a,p in tab.items()}) for sc,tab in factors]
    for v in variables:
        costs=(unaries or {}).get(v,{})
        if any(not isinstance(costs.get(a,F(1)),F) or costs.get(a,F(1))<=0 for a in domains[v]):raise ValueError('positive exact unary')
        fs.append(((v,),{(a,):(costs.get(a,F(1)),-k*stride[v]) for k,a in enumerate(domains[v])}))
    records=[];remain=set(variables)
    while remain:
        def bucket_data(v):
            stats['plan_bucket_calls']+=1
            b=[(sc,tab) for sc,tab in fs if v in sc]
            union=tuple(sorted(set().union(*(set(sc) for sc,_ in b)),key=order.__getitem__))
            count=prod(len(domains[x]) for x in union)
            return count*len(b),count,union,b
        v=min(remain,key=lambda v:(bucket_data(v)[0],order[v]))
        cost,N,union,b=bucket_data(v);other=tuple(x for x in union if x!=v)
        result_size=prod(len(domains[x]) for x in other)
        live=input_entries+sum(len(tab) for _,tab in fs)+stats['backpointer_entries']+2*result_size
        if (entry_cap is not None and live>entry_cap) or (work_cap is not None and stats['factor_multiplies']+cost>work_cap):
            stats['refused_bucket_scope']=len(union);return None,stats
        stats['peak_live_entries']=max(stats['peak_live_entries'],live)
        stats['max_bucket_scope']=max(stats['max_bucket_scope'],len(union))
        result={};arg={}
        for vals in product(*(domains[x] for x in union)):
            a=dict(zip(union,vals));p=F(1);r=0
            for sc,tab in b:
                q,k=tab[tuple(a[x] for x in sc)];p*=q;r+=k
            stats['bucket_assignment_evals']+=1;stats['factor_multiplies']+=len(b)
            key=tuple(a[x] for x in other)
            if key not in result or (p,r)>result[key]:
                result[key]=p,r;arg[key]=a[v]
        fs=[(sc,tab) for sc,tab in fs if v not in sc];fs.append((other,result))
        records.append((v,other,arg));stats['backpointer_entries']+=len(arg);remain.remove(v)
    value=prod((tab[()][0] for _,tab in fs),start=F(1));a={}
    for v,other,arg in reversed(records):a[v]=arg[tuple(a[x] for x in other)]
    return (value,a),stats

def bound_all(tapes,domains,unaries=None):
    upper=F(1);uses=defaultdict(set);cnt=Counter()
    for tape in tapes:
        u,ch=tape.upper(domains);upper*=u
        for ov,o,gv,g in ch:
            uses[ov].add(o);cnt[ov]+=1
            if gv is not None:uses[gv].add(g);cnt[gv]+=1
    for v,ds in domains.items():upper*=max((unaries or {}).get(v,{}).get(a,F(1)) for a in ds)
    return upper,uses,cnt

def branch_bound(tapes,domains,*,node_cap=None,unaries=None):
    """Sound exact fallback or finite certified lower/upper if cap exhausted.
    Variable ordering from observed row-relaxation conflicts/occurrences;
    no correctness depends on heuristic or estimated probabilities.
    """
    variables=list(domains)
    if any(not isinstance((unaries or {}).get(v,{}).get(a,F(1)),F) or (unaries or {}).get(v,{}).get(a,F(1))<=0 for v,ds in domains.items() for a in ds):raise ValueError('positive exact unary')
    ix={v:{a:k for k,a in enumerate(ds)} for v,ds in domains.items()}
    def preference(a):return tuple(ix[v][a[v]] for v in variables)
    def score(a):return prod((t.score(a) for t in tapes),start=F(1))*prod(((unaries or {}).get(v,{}).get(a[v],F(1)) for v in variables),start=F(1))
    best_a={v:ds[0] for v,ds in domains.items()};best=score(best_a)
    root,ruse,rcnt=bound_all(tapes,domains,unaries)
    stack=[(domains,root,(root,ruse,rcnt))]
    stat=dict(nodes=0,pruned=0,leaf_scores=1,peak_pending=1,bound_calls=1)
    while stack and (node_cap is None or stat['nodes']<node_cap):
        D,inherited,cached=stack.pop()
        if inherited<best:stat['pruned']+=1;continue
        if cached is None:
            ub,uses,cnt=bound_all(tapes,D,unaries);stat['bound_calls']+=1
        else:ub,uses,cnt=cached
        stat['nodes']+=1
        min_a={v:ds[0] for v,ds in D.items()}
        if ub<best or (ub==best and preference(min_a)>=preference(best_a)):
            stat['pruned']+=1;continue
        # Locally consistent bound may suggest exact feasible maximizer.
        a={v:next(iter(uses[v])) if len(uses[v])==1 else D[v][0] for v in variables}
        q=score(a);stat['leaf_scores']+=1
        if q>best or (q==best and preference(a)<preference(best_a)):best=q;best_a=a
        if q==ub and preference(a)==preference(min_a):stat['pruned']+=1;continue
        unresolved=[v for v in variables if len(D[v])>1]
        if not unresolved:continue
        v=max(unresolved,key=lambda v:(len(uses[v]),cnt[v],-variables.index(v)))
        for x in reversed(D[v]):
            d=dict(D);d[v]=[x];stack.append((d,ub,None))
        stat['peak_pending']=max(stat['peak_pending'],len(stack))
    upper=max([best]+[u for _,u,_ in stack])
    return dict(best=best,assignment=best_a,upper=upper,score_certified=(upper==best),identity_certified=not stack),stat

def controls():
    import random
    rng=random.Random(76);checks=0;prefix_checks=0;bound_checks=0;graphs=0
    for case in range(42):
        T=2+case%7;x=bytes(rng.randrange(2) for _ in range(T))
        G=[('g',0),('g',1)];O=[('o',0),('o',1)]
        D={G[0]:[F(0),F(1,3),F(2,3)],G[1]:[F(0),F(1,2)],O[0]:[0,1],O[1]:[0,1]}
        q=[F(1+rng.randrange(3),4) for _ in x]
        rows=[];raws=[]
        for s,b in enumerate(x):
            ov=O[(sum(x[:s])+s)%2];alts={}
            for o in D[ov]:
                if s and (o+s+case)%3!=0:
                    # source only from already observed substring; repeated and
                    # overlapping copies arise naturally, no target-selected boundary
                    k=1+rng.randrange(s);r=x[s-k:s]
                    gv=G[(o+s+case)%2]
                else:r=None;gv=None
                alts[o]=(gv,r)
            rows.append((ov,alts))
        tape=Tape(x,q,rows,D);fs,st=factorize([tape],D);assert fs is not None
        best=None;best_a=None
        def independent(a,H):
            memo={}
            def rec(s):
                if s==H:return F(1)
                if s in memo:return memo[s]
                ov,alts=rows[s];gv,r=alts[a[ov]];g=a[gv] if gv is not None and r else F(0)
                z=(1-g)*q[s]*rec(s+1)
                if g:
                    if H-s>=len(r) and x[s:s+len(r)]==r:z+=g*rec(s+len(r))
                    elif H-s<len(r) and r.startswith(x[s:H]):z+=g
                memo[s]=z;return z
            return rec(0)
        for vals in product(*D.values()):
            a=dict(zip(D,vals));lp=tape.prefixes(a)
            for h in range(T+1):
                assert lp[h]==independent(a,h);prefix_checks+=1
            score=tape.score(a);assert score==lp[-1]/prod(q,start=F(1))==score_factors(fs,a);checks+=1
            sub={v:[a[v]] for v in D};assert tape.upper(sub)[0]==score;bound_checks+=1
            if best is None or score>best:best=score;best_a=a
        ub,_=tape.upper(D);assert ub>=best;bound_checks+=1
        got,_=eliminate(fs,D);assert got==(best,best_a)
        b,_=branch_bound([tape],D);assert b['best']==best and b['assignment']==best_a and b['identity_certified'];graphs+=1
    return dict(graphs=graphs,exact_factor_assignments=checks,prefix_probability_checks=prefix_checks,row_relax_checks=bound_checks)

def exact_background(docs,order=2):
    count=defaultdict(Counter)
    for d in docs:
        old=[256]*order
        for x in d:
            count[()][x]+=1
            for k in range(1,order+1):count[tuple(old[-k:])][x]+=1
            old=(old+[x])[-order:] if order else []
    info={k:(sum(v.values()),len(v),v) for k,v in count.items()}
    N,_,r=info[()]
    out=[]
    for d in docs:
        q=[];old=[256]*order
        for x in d:
            p=F(2*r[x]+1,2*N+256)
            for k in range(1,order+1):
                n,dd,c=info[tuple(old[-k:])];p=(c[x]+dd*p)/(n+dd)
            q.append(p);old=(old+[x])[-order:] if order else []
        out.append(q)
    return out

def actual_heads_regression(docs,heads,sources,unpack,key):
    """Existing fitted source/readout heads only, one active cell each.
    Joint source selector and each old cell's complete legal rate grid.
    This is a finite edit/evaluator control, not a new fitted architecture.
    """
    import time,math
    t=time.perf_counter();bgs=exact_background(docs,2);bg_s=time.perf_counter()-t
    specs=[unpack(bytes.fromhex(h['readouts']['segment']['wire_hex'])) for h in heads]
    assert all(len(cells)==1 for _,_,_,_,cells in specs)
    O=('o','frozen-head');G=[('g',i) for i in range(len(heads))]
    D={O:list(range(len(heads)+1))}
    for g,(_,_,_,den,_) in zip(G,specs):D[g]=[F(j,den) for j in range(den)]
    tapes=[];events=[[[] for _ in docs] for _ in heads];retrieve_s=compile_s=0.;unionstats=Counter()
    for di,(d,bg) in enumerate(zip(docs,bgs)):
        t=time.perf_counter();tr=[sources(h['source']['op'],d) for h in heads];retrieve_s+=time.perf_counter()-t
        t=time.perf_counter();rows=[]
        for s,x in enumerate(d):
            opts={0:(None,None)}
            for i,((mode,o,ev,den,cells),(refs,anchors)) in enumerate(zip(specs,tr)):
                z=key(d,s,o,ev,anchors[s]==s)
                opts[i+1]=(G[i],refs[s]) if z in cells else (None,None)
            rows.append((O,opts))
        tape=Tape(d,bg,rows,D);tapes.append(tape);unionstats.update(tape.stats)
        for s,(ov,opts) in enumerate(tape.rows):
            for i in range(len(heads)):
                gv,has,ln,m,full,end,b=opts[i+1]
                if has:events[i][di].append((s,end,b))
        compile_s+=time.perf_counter()-t
    # Strong exact comparator: pre-index active events once per head; only
    # distinct effective source/rate models, irrelevant other head rate ignored.
    t=time.perf_counter();scores={(0,F(0)):F(1)};direct_ops=0
    for i,evs in enumerate(events):
        scores[i+1,F(0)]=F(1)
        for g in D[G[i]][1:]:
            total=F(1)
            for E in evs:
                pos=[s for s,d,b in E];U=[F(1)]*(len(E)+1)
                for k in range(len(E)-1,-1,-1):
                    s,end,b=E[k];U[k]=(1-g)*U[k+1]+(g*b*U[bisect_left(pos,end)] if end is not None else 0);direct_ops+=1
                total*=U[0]
            scores[i+1,g]=total
    direct_s=time.perf_counter()-t
    t=time.perf_counter();fs,fac=factorize(tapes,D);fac_s=time.perf_counter()-t
    assert fs is not None
    checked=0
    def exact_score(a):return scores[0,F(0)] if a[O]==0 else scores[a[O],a[G[a[O]-1]]]
    for vals in product(*D.values()):
        a=dict(zip(D,vals));assert score_factors(fs,a)==exact_score(a);checked+=1
    t=time.perf_counter();sol,elim=eliminate(fs,D);elim_s=time.perf_counter()-t
    assert sol[0]==max(scores.values())==exact_score(sol[1])
    # Actual incremental gate wire bytes only; source selector code and ABI
    # are not free if not preinstalled, hence separate conditional comparator.
    scope=tuple(D);cost={}
    for vals in product(*D.values()):
        a=dict(zip(D,vals));o=a[O];b=0 if o==0 or not a[G[o-1]] else len(bytes.fromhex(heads[o-1]['readouts']['segment']['wire_hex']))*8
        cost[vals]=F(1,1<<b)
    sol2,_=eliminate(fs+[(scope,cost)],D)
    lg=lambda f:math.log(f.numerator)-math.log(f.denominator)
    display=lambda a:{str(k):str(v) for k,v in a.items()}
    out=dict(raw_bytes=sum(map(len,docs)),docs=len(docs),source_heads=len(heads),
             full_joint_assignments=checked,distinct_effective_models=1+sum(len(D[g])-1 for g in G),
             exact_gain_by_source_rate={f'{i}:{g}':lg(v) for (i,g),v in scores.items()},
             raw_best=dict(gain=lg(sol[0]),assignment=display(sol[1])),
             incremental_gate_wire_only_best=dict(net=lg(sol2[0]),assignment=display(sol2[1])),
             direct_active_events=sum(len(E) for evs in events for E in evs),
             direct_event_recursions=direct_ops,bg_s=bg_s,retrieve_s=retrieve_s,compile_s=compile_s,
             exact_direct_comparator_s=direct_s,factor_table_s=fac_s,elimination_s=elim_s,
             compilers=dict(unionstats),factor=fac,elimination=elim)
    return out
