"""Exact observed-effect finite-state topology synthesis (subsequential).
Canonical prefix-state/accumulated monoid constraints, actual OPM2 wire,
Pareto state count/private bytes. No fixed control skeleton.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from pretrain_architecture_common_column_20261231 import Transform
from pretrain_architecture_effect_synthesis_20261231 import EffectSpace,var,literal_wire,minimize

def entry(q,w):return var(q)+literal_wire(w)
def row_code(R):
    R=tuple(R);assert len(R)==256;C=Counter(R)
    total=sum(n*(1+len(entry(*v)))for v,n in C.items())
    p=min(C,key=lambda v:(len(entry(*v))+len(var(256-C[v]))+total-C[v]*(1+len(entry(*v))),entry(*v)))
    return entry(*p)+var(256-C[p])+b''.join(bytes([x])+entry(*v)for x,v in enumerate(R)if v!=p)
class OPM2:
    """Actual minimum default per row, direct raw literals (no shared slots).
    Unobserved byte transition semantics unconstrained by measured effect.
    """
    @staticmethod
    def pack(t):
        return b'OPM2'+var(len(t.rows))+var(t.start)+b''.join(row_code(R)for R in t.rows)+b''.join(literal_wire(w)for w in t.final)
    @staticmethod
    def unpack(cp):
        cp=bytes(cp);assert cp[:4]==b'OPM2';i=4
        def take(n):
            nonlocal i
            x=cp[i:i+n];assert len(x)==n;i+=n;return x
        def uint():
            n=0;k=0
            while True:
                d=take(1)[0];n|=(d&127)<<k
                if d<128:return n
                k+=7
        def lit():return take(uint())
        def E():return uint(),lit()
        n=uint();start=uint();R=[]
        for _ in range(n):
            a=[E()]*256;used=set()
            for _ in range(uint()):
                x=take(1)[0];assert x not in used;used.add(x);a[x]=E()
            R.append(tuple(a))
        t=Transform(start,tuple(R),tuple(lit()for _ in range(n)))
        assert i==len(cp)and OPM2.pack(t)==cp
        return t

def complete_row(D):
    # All unconstrained bytes may be completed with one common entry.
    # Any optimal full row has some actual encoded default; fill all
    # unconstrained bytes with it weakly lowers cost. Cheapest unseen-only
    # default (state0,empty literal) suffices alongside observed entries.
    C=Counter(D.values());rest=256-len(D)
    F=set(C)|{(0,b'')};best=None;choice=None
    for p in F:
        G=C.copy();G[p]+=rest
        total=sum(n*(1+len(entry(*v)))for v,n in G.items())
        z=min(len(entry(*v))+len(var(256-n))+total-n*(1+len(entry(*v)))for v,n in G.items()if n)
        if best is None or z<best or z==best and entry(*p)<entry(*choice):best=z;choice=p
    return best,choice
def finish_rows(D,F,n):
    R=[];T=[]
    for q in range(n):
        A={x:z for (p,x),z in D.items()if p==q};_,v=complete_row(A)
        R.append(tuple(A.get(x,v)for x in range(256)));T.append(F.get(q,b''))
    return Transform(0,tuple(R),tuple(T))

def trie_realization(required):
    # Actual output-only-at-STOP valid incumbent; unspecified raw words
    # arbitrary empty output, minimal Moore realization of that function.
    T=[{}];V=[b'']
    for w,y in required.items():
        q=0
        for x in w:
            if x not in T[q]:T[q][x]=len(T);T.append({});V.append(b'')
            q=T[q][x]
        V[q]=y
    sink=len(T);T.append({});V.append(b'')
    R,g,start,_=minimize(tuple(tuple(d.get(x,sink)for x in range(256))for d in T),V,[0])
    return Transform(start[0],tuple(tuple((j,b'')for j in r)for r in R),tuple(g))

def topology(required,space,max_states=None,wire_cap=None,work_cap=None):
    """Exact finite observed-effect realizability and state/wire Pareto.
    Full arbitrary output words covered when space.complete and it has no
    extra literal/alphabet restriction (otherwise declared domain only).
    Canonical numbering exact wire when actual relevant state IDs one-byte.
    """
    assert required
    assert max_states is None or isinstance(max_states,int)and max_states>=1
    assert wire_cap is None or isinstance(wire_cap,int)and wire_cap>=0
    words=space.words;effects=tuple(space.effect(w)for w in words);idx={e:i for i,e in enumerate(effects)};I=idx[tuple(range(space.n))]
    target={bytes(w):space.effect(y)for w,y in required.items()}
    if any(z not in idx for z in target.values()):return dict(status='unresolved',reason='target effect missing from restricted/incomplete space')
    target={w:idx[z]for w,z in target.items()}
    # Even length-capped effect sets need closure for accumulated effects;
    # those effects can exceed any individual emitted-literal cap. Compute
    # actual full composition tuples as needed rather than require output
    # representative for intermediate prefix effect.
    id_effect=effects[I]
    def compose(a,b):return tuple(b[i]for i in a)
    canonical={w:words[z]for w,z in target.items()}
    init=trie_realization(canonical);icp=OPM2.pack(init);ni=len(init.rows)
    # Minimum per state: default next+empty literal+exception count3,
    # final empty literal1, plus header length at least6. Thus any larger
    # n with minimum wire≥incumbent is dominated. No arbitrary state cap.
    natural=max(ni,(len(icp)-6)//4)
    K=natural if max_states is None else min(natural,max_states)
    if wire_cap is not None:K=min(K,max(0,(wire_cap-6)//4))
    frontier=[]
    def add(n,cp):
        if n>K or wire_cap is not None and len(cp)>wire_cap:return
        z=(n,len(cp));a=OPM2.unpack(cp)
        assert all(space.effect(a.apply(w))==effects[t]for w,t in target.items())
        if any(m<=z[0]and k<=z[1]for m,k,p in frontier):return
        frontier[:]=[(m,k,p)for m,k,p in frontier if not(z[0]<=m and z[1]<=k)]
        frontier.append((z[0],z[1],cp))
    if ni<=K:add(ni,icp)
    # Input prefix tree tasks in parent-before-child order.
    T=[{}];End=[None]
    for w,z in sorted(target.items()):
        q=0
        for x in w:
            if x not in T[q]:T[q][x]=len(T);T.append({});End.append(None)
            q=T[q][x]
        End[q]=z
    tasks=[]
    for u,R in enumerate(T):
        if End[u] is not None:tasks.append(('final',u,End[u]))
        tasks.extend(('edge',u,x,v)for x,v in sorted(R.items()))
    q=[None]*len(T);a=[None]*len(T);q[0]=0;a[0]=id_effect
    D={};F={};visits=0;pruned=0;leaves=0;capped=False;rowcache={};lowcache={}
    def lower(n):
        z=4+len(var(n))+len(var(0))
        for p in range(n):
            r=tuple(sorted((x,v)for (u,x),v in D.items()if u==p))
            if r not in rowcache:rowcache[r]=complete_row(dict(r))[0]
            z+=rowcache[r]+len(literal_wire(F.get(p,b'')))
        return z
    def visit(i,n):
        nonlocal visits,pruned,leaves,capped
        if capped:return
        if work_cap is not None and visits>=work_cap:capped=True;return
        visits+=1
        b=lower(n)
        if wire_cap is not None and b>wire_cap or any(m<=n and k<=b for m,k,p in frontier):pruned+=1;return
        if i==len(tasks):
            t=finish_rows(D,F,n);cp=OPM2.pack(t);assert len(cp)==b
            add(n,cp);leaves+=1;return
        z=tasks[i];u=z[1];p=q[u];e=a[u]
        assert p is not None and e is not None
        if z[0]=='final':
            t=effects[z[2]]
            if p in F:
                if compose(e,space.effect(F[p]))==t:visit(i+1,n)
                return
            for j,w in enumerate(words):
                if compose(e,effects[j])==t:
                    F[p]=w;visit(i+1,n);del F[p]
                    if capped:return
        else:
            x,v=z[2:];k=p,x
            if k in D:
                r,w=D[k];q[v]=r;a[v]=compose(e,space.effect(w));visit(i+1,n);q[v]=a[v]=None
                return
            for r in range(min(K,n+1)):
                for j,w in enumerate(words):
                    D[k]=r,w;q[v]=r;a[v]=compose(e,effects[j])
                    visit(i+1,n+int(r==n))
                    del D[k];q[v]=a[v]=None
                    if capped:return
    if K>=1:
        try:visit(0,1)
        except RecursionError:capped=True
    frontier.sort(key=lambda z:(z[0],z[1]))
    # If relevant n≥128, canonical first-visit state numbering may miss
    # a cheaper varint-width relabeling and associated code pruning.
    # Therefore no completeness claim in that case.
    wire_exact=K<=128
    complete=space.complete and not capped and wire_exact
    return dict(status=('optimal_declared'if frontier else 'infeasible_declared')if complete else 'unresolved',frontier=frontier,stats={'states_cap':K,'wire_exact_numbering':wire_exact,'initial_states':ni,'initial_wire':len(icp),'prefix_nodes':len(T),'tasks':len(tasks),'visits':visits,'pruned':pruned,'leaves':leaves,'capped':capped,'row_cost_cache':len(rowcache)})

def test_topology():
    import random,json,time,itertools
    from pretrain_architecture_common_column_20261231 import RewardObserver
    R=random.Random(20261231);checks=0
    A=[RewardObserver({('stop',b'x'):F(1)}),RewardObserver({('stop',b'y'):F(1)})];M=EffectSpace(A)
    required={b'a':b'x',b'aa':b'y'};st=time.perf_counter();o=topology(required,M);sec=time.perf_counter()-st
    assert o['status']=='optimal_declared'and min(n for n,w,cp in o['frontier'])==2
    for n,w,cp in o['frontier']:
        T=OPM2.unpack(cp);assert all(M.effect(T.apply(x))==M.effect(y)for x,y in required.items());checks+=1
    # Exhaustively compare every relevant 1/2-state raw transition/final
    # table on unary observed input alphabet, with optimal free-row completion.
    for _ in range(12):
        req={b'a'*n:R.choice(M.words)for n in range(1,4)}
        S=topology(req,M,max_states=2);Q=[]
        for n in [1,2]:
            best=None
            for a in itertools.product(itertools.product(range(n),M.words),repeat=n):
                D={(q,97):x for q,x in enumerate(a)}
                for f in itertools.product(M.words,repeat=n):
                    T=finish_rows(D,dict(enumerate(f)),n)
                    if all(M.effect(T.apply(x))==M.effect(y)for x,y in req.items()):
                        w=len(OPM2.pack(T));best=w if best is None else min(best,w)
            if best is not None and not any(q<=n and w<=best for q,w in Q):Q.append((n,best))
        assert S['status']in ('optimal_declared','infeasible_declared')
        assert [(n,w)for n,w,cp in S['frontier']]==Q,(req,S,Q)
        checks+=1
    r=topology(required,M,wire_cap=min(w for n,w,cp in o['frontier'])-1)
    assert r['status']=='infeasible_declared';checks+=1
    mat=OPM2.unpack(o['frontier'][0][2])
    # Exact row default choice compare all declared entries.
    for _ in range(20):
        D={x:(R.randrange(2),R.choice(M.words))for x in range(R.randrange(10))}
        z,p=complete_row(D)
        ref=min(len(row_code(tuple(D.get(i,v)for i in range(256))))for v in set(D.values())|{(0,b'')})
        assert ref==z;checks+=1
    return {'checks':checks,'frontier':[(n,w,cp.hex())for n,w,cp in o['frontier']],'seconds':sec,'stats':o['stats'],'onebyte_state_ids':o['stats']['wire_exact_numbering'],'minimum_wire':min(w for n,w,cp in o['frontier'])}
if __name__=='__main__':
 import json
 print(json.dumps(test_topology(),sort_keys=True))
