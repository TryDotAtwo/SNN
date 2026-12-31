"""Independent exact observation-partition, support edit and score controls."""
from fractions import Fraction as F
from random import Random
from itertools import product
from collections import defaultdict
from time import perf_counter
import json
import pretrain_native_regular_condition_20261231 as C
import pretrain_native_conditioned_observation_20261231 as O
import pretrain_native_conditioned_batch_20261231 as B
import pretrain_native_lexical_resolvent_20261231 as R

def intersect(D,w,closed):
    n=len(w);dead=n+1;K=n+2;states=len(D.table)*K
    def step(i,b):
        q,k=divmod(i,K);q=D.table[q][b]
        l=(k+1 if b==w[k] else dead) if k<n else k if k==dead or not closed else dead
        return q*K+l
    return C.DFA.make(states,D.start*K,tuple(q*K+n for q in D.accept),step)
def accept(S,D,minimum=0,maximum=None):
    G,_=C.product(S,D,minimum,maximum)
    return C.Direct(G).Z if G.n else F(0)
def law(S,D,events,minimum,maximum):
    z=accept(S,D,minimum,maximum);g=O.Observations(events)
    return z,tuple(accept(S,intersect(D,w,c),minimum,maximum) for w,c in g.ev)
def score(X,obs,b):
    if not X['Z'] or any(not z for z in X['event']):return None
    q=F(1,1<<b)
    for z,n in zip(X['event'],obs.count):q*=(z/X['Z'])**n
    return q
rng=Random(317628);t=perf_counter();ct=defaultdict(int);max_delta=0
A=(b'',b'a',b'b',b'ab',b'ba',b'aa')
events=((b'',False,1),(b'a',False,2),(b'ab',True,3),(b'a',True,2),(b'ab',False,1),(b'bba',True,1),(b'',True,1),(b'ba',False,1))
for j in range(16):
    n=rng.randrange(1,5);Q=rng.randrange(1,4);D=C.DFA.make(Q,0,tuple(i for i in range(Q) if rng.randrange(2)),lambda i,b:rng.randrange(Q) if b in (97,98) else Q-1)
    src=[]
    for k in range(3):
        alpha=[F(0)]*n;alpha[rng.randrange(n)]=F(1);rows=[];stop=[]
        for i in range(n):
            M=tuple((rng.choice(A),rng.randrange(n),rng.randrange(1,5)) for _ in range(rng.randrange(1,5)))
            q=rng.randrange(1,5);den=sum(w for a,b,w in M)+q
            rows.append(tuple((a,b,F(w,den)) for a,b,w in M));stop.append(F(q,den))
        src.append(C.Source(tuple(alpha),tuple(stop),tuple(rows)))
    # Actual source-row-tied support changes across alternate parameter
    # programs; each source retains proper normalized rows.
    mn=rng.randrange(0,3);mx=None if rng.randrange(2) else rng.randrange(mn,5)
    f=B.ExactGroup(src,D,events,mn,mx,mode='factorized');g=B.ExactGroup(src,D,events,mn,mx,mode='combined')
    P=O.UnionProduct(src,D,g.O,mn,mx)
    for k,S in enumerate(src):
        a,b=f.results[k],g.results[k]
        assert (a['Z'],a['event'],a['buckets'])==(b['Z'],b['event'],b['buckets'])
        e=law(S,D,events,mn,mx);assert e==(a['Z'],a['event']);ct['independent_event_checks']+=len(e[1])+1
        X=P.instance(k);last=None
        for h in range(5):
            p=B.partial_group(X,P.colors,g.O,h);lo,hi=p['Z_bounds'];assert lo<=a['Z']<=hi
            if last is not None:assert last[0]<=lo<=hi<=last[1]
            last=lo,hi
            if a['Z']:assert all(x<=v/a['Z']<=y for v,(x,y) in zip(a['event'],p['event_bounds']))
            ct['partial_bounds']+=1
            Q=B.ResidualBound(g.O,p);cert=Q.certificate()
            true=score(a,g.O,0)
            if cert['upper_zero']:assert true is None
            elif true is not None:
                w=F(1)
                for z,n in cert['terms']:w*=z**n
                assert true<=w;ct['coupled_product_upper']+=1
                c1=Q.step(2);w=F(1)
                for z,n in c1['terms']:w*=z**n
                assert true<=w;ct['residual_tangent_proposals']+=1
        ct['candidate_models']+=1;ct['zero_acceptance']+=not a['Z']
    prices=[rng.randrange(0,8) for S in src];raw=[score(x,f.O,s) for x,s in zip(f.results,prices)]
    q=B.best([f],prices)
    valid=[k for k,v in enumerate(raw) if v is not None]
    if valid:assert q['winner']==max(valid,key=lambda k:(raw[k],-k))
    else:assert q['winner'] is None and q['status']=='no finite model'
    ct['score_selection']+=1
# Explicit union support birth, including nonproductive unreachable
# epsilon SCC in old proper Source. New initial/source edit makes it
# reachable but also introduces positive termination.
r0=C.Source((F(1),F(0),F(0)),(F(1,2),F(0),F(1)),(((b'a',0,F(1,2)),),((b'',1,F(1)),),()))
r1=C.Source((F(1),F(0),F(0)),(F(1,4),F(1,3),F(1)),(((b'a',0,F(1,4)),(b'b',1,F(1,2))),((b'',1,F(1,3)),(b'b',2,F(1,3))),()))
r2=C.Source((F(0),F(1),F(0)),(F(1,2),F(1,3),F(1)),r1.rows[:0]+(((b'a',0,F(1,2)),),r1.rows[1],()))
D=C.DFA.make(1,0,(0,),lambda i,b:0)
ev=((b'',True,1),(b'a',True,1),(b'bb',True,2),(b'b',False,1))
f=B.ExactGroup([r0,r1,r2],D,ev,mode='factorized');g=B.ExactGroup([r0,r1,r2],D,ev,mode='combined')
for k,S in enumerate((r0,r1,r2)):
    assert (f.results[k]['Z'],f.results[k]['event'])==law(S,D,ev,0,None)
    assert f.results[k]['buckets']==g.results[k]['buckets']
ct['singular_union_birth']=3
small=C.Source((F(1),),(F(1,2),),(((b'a',0,F(1,2)),),))
x=B.ExactGroup((small,r1),D,ev,max_route_records=0);assert len(x.O.routes)==0
assert all((x.results[k]['Z'],x.results[k]['event'])==law(S,D,ev,0,None) for k,S in enumerate((small,r1)))
ct['state_atlas_birth_and_route_cap']=2
# Actual sparse tied-row Schur gain: unchanged reachable SCC, changing
# one source row across six exact candidates. No claim natural quality.
src=[];n=11
for k in range(1,7):
    a=(F(1),)+(F(0),)*(n-1);f=[];e=[]
    for i in range(n):
        m=5+i;k0=k if i==n-1 else 2;den=m+3+k0
        f.append(F(k0,den));e.append(((b'a',(i+1)%n,F(m,den)),(b'b',(i+2)%n,F(3,den))))
    src.append(C.Source(a,tuple(f),tuple(e)))
D=C.DFA.make(2,0,(0,),lambda i,b:1 if b==98 else i)
# D rejects b permanently, leaves a ring. Shared cyclic support.
ev=tuple((b'a'*i,j,i+1) for i in range(10) for j in (False,True))
F0=B.ExactGroup(src,D,ev,mode='factorized');G0=B.ExactGroup(src,D,ev,mode='combined')
assert F0.meta['suffix']['chosen']=='boundary'
assert all(x['buckets']==y['buckets'] for x,y in zip(F0.results,G0.results))
ct['selected_schur_candidates']=len(src);ct['shared_epsilon_factors']=F0.meta['epsilon_factor_classes']
U=B.ExactGroup(src,D,ev);assert U.meta['chosen']=='factorized' and U.meta['transfer_memo']['transfer_hits']>0
assert all(x['event']==y['event'] and x['Z']==y['Z'] for x,y in zip(U.results,G0.results))
V=B.ExactGroup(src,D,ev,max_transfer_records=0);assert V.meta['chosen']=='combined'
assert all(x['event']==y['event'] and x['Z']==y['Z'] for x,y in zip(V.results,G0.results))
ct['prospective_memo_auto']=2
# Score exact normalizer is essential: models on valid byte alphabet
# with acceptance probabilities differing; raw numerator improves yet
# conditioned ratio is worse.
a=C.Source((F(1),F(0)),(F(0),F(1)),(((b'a',1,F(1,4)),(b'b',1,F(1,4)),(b'c',1,F(1,2))),()))
b=C.Source((F(1),F(0)),(F(0),F(1)),(((b'a',1,F(1,3)),(b'b',1,F(2,3))),()))
D=C.DFA.make(2,0,(0,),lambda i,y:1 if y==99 else i)
f=B.ExactGroup([a,b],D,((b'a',True,1),),mode='factorized')
assert f.results[1]['event'][0]>f.results[0]['event'][0]
assert B.best([f],[0,0])['winner']==0
ct['normalizer_counterexample']+=1
# Joint uncertain mass cannot simultaneously maximize two disjoint
# distinct observed words; weighted AM-GM is sharp on this relaxation.
D0=O.Observations(((b'a',True,1),(b'b',True,1)))
pp=dict(Z_bounds=(F(0),F(1)),event_bounds=((F(0),F(1)),)*2,
        lower_buckets={},unresolved_mass=F(1),possible_colors=((0,-1),(1,-1),(-1,-1)))
Q=B.ResidualBound(D0,pp);c=Q.certificate();assert c['correction']==1
w=F(1)
for a0,n0 in c['terms']:w*=a0**n0
assert w==F(1,4)
u=B.residual_upper([Q],0);assert B.compare_scores(u,B.power_terms(((F(1,4),1),)))['order']==0
assert B.prune_against(B.power_terms(((F(1,3),1),)),[Q],0)['pruned']
ct['sharp_joint_residual']=1
# Shared across groups and genuine bits/ties; no guessed floats.
q=B.best([f,f],[3,0]);z=[score(f.results[i],f.O,0)**2/F(1<<[3,0][i]) for i in range(2)]
assert q['winner']==max((0,1),key=lambda i:(z[i],-i));ct['multi_context_price']+=1
def sc(a,b=0):return {'finite':True,'factors':a,'shift':b}
assert B.compare_scores(sc({9:3}),sc({3:6}),3,100)['order']==0
assert B.compare_scores(sc({9:3}),sc({3:6}),3,0)['order'] is None
assert B.compare_scores(sc({3:1},1000000),sc({3:1}))['order']==1
ct['score_caps_and_ties']=3
print(json.dumps(dict(controls=dict(ct),schur=F0.meta,combined=G0.meta,auto=U.meta,auto_no_cache=V.meta,elapsed=perf_counter()-t)),flush=True)
