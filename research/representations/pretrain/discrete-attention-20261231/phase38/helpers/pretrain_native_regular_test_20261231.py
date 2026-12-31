"""Independent exact controls for whole-law regular conditioning.
Finite-path enumeration, ambiguous chunks/epsilon, cyclic analytic law,
typed quotient, exact lazy resume with fixed uniform bits.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from random import Random
from itertools import product
import json
import pretrain_native_regular_condition_20261231 as C
import pretrain_native_regular_sample_20261231 as S

def enumerate_paths(G):
    out=defaultdict(F)
    def go(i,w,p,k):
        if G.stop[i]:out[(w,k+1,'stop')]+=p*G.stop[i]
        for a,j,q in G.rows[i]:
            if j<=i:raise ValueError('test requires acyclic topological graph')
            go(j,w+a,p*q,k+1)
        q=G.reject(i)
        if q:out[(w,k+1,'reject')]+=p*q
    for i,p in enumerate(G.alpha):
        if p:go(i,b'',p,1)
    q=1-sum(G.alpha,F(0))
    if q:out[(b'',1,'reject')]+=q
    assert sum(out.values(),F(0))==1
    return out
def word_law(P):
    D=defaultdict(F)
    for (w,n,k),p in P.items():
        if k=='stop':D[w]+=p
    return dict(D)
def prefix_control(src,D):
    count=0;pref={b''}
    for w in D:pref.update(w[:i] for i in range(1,len(w)+1))
    for p in pref:
        z=sum((q for w,q in D.items() if w.startswith(p)),F(0));c=C.Cursor(src)
        for b in p:c.feed(b)
        assert c.exact_prefix_mass()==z
        want=defaultdict(F)
        for w,q in D.items():
            if w.startswith(p):want[256 if len(w)==len(p) else w[len(p)]]+=q/z
        law=c.law();assert {k:v for k,v in law.items() if v}==dict(want);count+=1
        assert c.exact_stop_mass()==D.get(p,F(0))
    return count

r=Random(7192026);ct=Counter()
for rep in range(32):
    n=r.randrange(2,5);rows=[];stop=[]
    for i in range(n):
        E=[]
        for j in range(i+1,n):
            for _ in range(r.randrange(1,3)):
                E.append((r.choice((b'',b'a',b'b',b'ab',b'ba',b'aa')),j,r.randrange(1,5)))
        f=r.randrange(1,5);den=f+sum(p for w,j,p in E);stop.append(F(f,den));rows.append(tuple((w,j,F(p,den)) for w,j,p in E))
    W=[r.randrange(1,4) for i in range(n)];a=tuple(F(w,sum(W)) for w in W)
    src=C.Source(a,tuple(stop),tuple(rows))
    # Arbitrary regular format over a,b,NULL-invalid. Random finite DFA
    # is fixed independently of emitter path outcomes.
    T=[tuple(r.randrange(3) for _ in range(2)) for i in range(3)]
    accept=tuple(i for i in range(3) if r.randrange(2))
    D=C.DFA.make(4,0,accept,lambda i,b: T[i][b-97] if i<3 and b in (97,98) else 3)
    k=r.randrange(0,3);h=r.randrange(k,6);P=enumerate_paths(src)
    raw={z:p for z,p in P.items() if z[2]=='stop' and k<=len(z[0])<=h and D.match(z[0])}
    Z=sum(raw.values(),F(0));G,info=C.product(src,D,k,h)
    if not Z:
        assert not G.n;ct['zero_acceptance']+=1;continue
    H=C.Direct(G);assert H.Z==Z
    Q,q=C.quotient(G);J=C.Direct(Q);assert J.Z==Z
    W={w:p/Z for w,p in word_law(raw).items()}
    ct['exact_prefix_controls']+=prefix_control(H.source,W)+prefix_control(J.source,W)
    rev,_=C.reverse_source(J.source);ct['reverse_prefix_controls']+=prefix_control(rev,{w[::-1]:p for w,p in W.items()})
    DR=D.reverse()
    for w in word_law(P):assert DR.match(w[::-1])==D.match(w);ct['reverse_dfa_checks']+=1
    # Product generator is acyclic but product BFS indexing is not
    # necessarily source topological. Accepted mass independently from
    # original enumeration; exact decision bounds checked vs direct
    # expectation (rejection via actual early-reject graph).
    expected=J.expected();B=S.Bounds(Q,keep_layers=True)
    for t in range(Q.n+1):
        e=B.expected_bounds();lo,hi=e['accept'];assert lo<=Z<=hi
        if e['rejection_decisions'][1] is not None:assert e['rejection_decisions'][0]<=expected['rejection_decisions']<=e['rejection_decisions'][1]
        assert e['direct_decisions'][0]<=expected['direct_decisions']
        # original path decisions include initial draw; layer counts
        # visited-state decisions incl STOP, not initial draw.
        z=sum(p for (w,n,tag),p in raw.items() if n-1<=t)
        assert S.dot(Q.alpha,B.l)==z and 1-z/Z<=B.tv_bound()
        ct['bound_steps']+=1
        if t<Q.n:B.step()
    assert B.accept()==(Z,Z)
    u=S.truncated(Q,B,r,F(0));assert u['word'] in W and u['TV_upper']==0
    ct['positive_graphs']+=1;ct['truncated_exact_cases']+=1

# Analytic cyclic epsilon + ambiguous same raw chunk segmentation:
# with prob1/4 epsilon stay, prob1/4 fail STOP, remaining1/2 starts
# accepted ab (half as one chunk, half two), then b* with f=1/2.
src=C.Source((F(1),F(0),F(0)),(F(1,4),F(1,2),F(0)),
    (((b'',0,F(1,4)),(b'ab',1,F(1,4)),(b'a',2,F(1,4))),((b'b',1,F(1,2)),),((b'b',1,F(1)),)))
D=C.DFA.make(4,0,(2,),lambda i,b:1 if i==0 and b==97 else 2 if i in (1,2) and b==98 else 3)
G,_=C.product(src,D);H=C.Direct(G);assert H.Z==F(2,3)
q=C.Cursor(H.source);assert q.law()=={97:F(1),256:F(0)};q.feed(97);assert q.law()=={98:F(1),256:F(0)};q.feed(98)
assert q.peak_belief==2 and q.peak_pending==1 and q.law()=={98:F(1,2),256:F(1,2)}
for j in range(1,9):
    assert q.exact_stop_mass()==F(1,2**j);q.feed(98)
B0=S.Bounds(G,keep_layers=True)
for _ in range(8):B0.step()
e=H.expected();b=B0.expected_bounds();assert b['rejection_decisions'][0]<=e['rejection_decisions']<=b['rejection_decisions'][1]
assert 1-S.dot(G.alpha,B0.l)/H.Z<=B0.tv_bound()
z=S.truncated(G,B0,r,B0.tv_bound());assert D.match(z['word']) and z['decisions']<=B0.k+1
ct['cyclic_exact_controls']=8;ct['nonzero_approx_certificate']=int(z['TV_upper']>0)

# Strong local viability differs from global exact even when both raw
# words syntactically valid and all paths unique.
src=C.Source((F(1),F(0),F(0),F(0)),(F(0),F(1),F(1,2),F(1)),
    (((b'a',1,F(1,2)),(b'b',2,F(1,2))),(),((b'x',3,F(1,2)),),()))
D=C.DFA.make(3,0,(1,),lambda i,b:1 if i==0 and b in (97,98) else 2)
G,_=C.product(src,D);H=C.Direct(G);assert H.Z==F(3,4)
assert C.Cursor(H.source).law()[97]==F(2,3)
assert C.Cursor(C.local_viability(G)).law()[97]==F(1,2)
class Fixed:
    def __init__(self):self.bits=iter((1,0,0,1,1,0,1,0,1,0))
    def getrandbits(self,n):assert n==1;return next(self.bits)
r0=Fixed();q=S.Lazy(G);u=q.run(r0,max_sweeps=0);assert u['status']=='unresolved' and u['word'] is None and q.U.b==3
U=q.U.interval();v=q.run(r0,max_sweeps=0,exact_fallback=True);assert v['status']=='accepted' and v['word']==b'a' and v['bits']==3
assert U==(F(1,2),F(5,8)) and v['fallback'] is not None
ct['same_uniform_resume']=1;ct['local_mask_counterexample']=1
# Ordinary dispatch resource contracts on this same finite example.
import pretrain_native_regular_dispatch_20261231 as P0
a=P0.Prepared(src,D,need_exact_law=True);assert a.plan['chosen']=='direct' and a.cursor().law()[97]==F(2,3)
b=P0.Prepared(src,D,max_solve_ops=0);assert b.plan['chosen']=='rejection';x=b.sample(Random(123));assert x['status']=='accepted' and D.match(x['word'])
c=P0.Prepared(src,D,max_product_states=0,max_attempts=1);assert c.plan['chosen']=='uncompiled_rejection'
x=c.sample(Random(123));assert x['status'] in ('accepted','unresolved') and (x['word'] is None or D.match(x['word']))
d=P0.Prepared(src,D,max_expected_decisions=0);assert d.plan['chosen']=='direct_check_budget' and d.sample(Random(1))['status']=='unresolved'
e=P0.Prepared(src,D,max_solve_ops=0,max_expected_decisions=0);assert e.plan['chosen']=='unresolved_expected_budget' and e.sample(Random(1))['status']=='unresolved'
f=P0.Prepared(src,D,max_solve_ops=0,max_expected_attempts=1);assert f.plan['chosen']=='lazy_exact_resumable'
rr=Fixed();s0=f.sample(rr,max_lazy_sweeps=0);assert s0['status']=='unresolved'
s1=f.sample(rr,max_lazy_sweeps=f.G.n,resume=s0['resume']);assert s1['status']=='accepted' and s1['word']==b'a'
g=P0.Prepared(src,D,max_solve_ops=0,max_expected_attempts=1,epsilon=F(0),max_bound_sweeps=4)
assert g.plan['chosen']=='truncated_approx';x=g.sample(Random(7));assert x['TV_upper']==0 and D.match(x['word'])
u0=P0.Prepared(src,D,need_exact_law=True,max_expected_decisions=0);assert u0.cursor().law()[97]==F(2,3) and u0.sample(Random(7))['status']=='unresolved'
ct['dispatch_resource_contracts']=8
# Typed marked quotient: identical raw future laws, externally observable
# distinct source types cannot merge.
src=C.Source((F(1,2),F(1,2)),(F(1,2),F(1,2)),(((b'a',0,F(1,2)),),((b'a',1,F(1,2)),)))
D=C.DFA.make(2,0,(0,),lambda i,b:0 if i==0 and b==97 else 1)
G,_=C.product(src,D);Q,_=C.quotient(G);G1,_=C.product(src,D,type_fn=lambda s,q,l:s);Q1,_=C.quotient(G1)
assert Q.n==1 and Q1.n==2 and C.Direct(Q).Z==C.Direct(Q1).Z==1;ct['typed_quotient_control']=1
# Independent cumulative interval controls, exact probability vector
# arbitrary positive weights and lo/hi boundaries.
r=Random(5271)
for _ in range(60):
    V=tuple(F(r.randrange(1,8),r.randrange(1,8)) for _ in range(r.randrange(2,7)))
    lo=tuple(v*F(r.randrange(0,5),4) for v in V);hi=tuple(v+F(r.randrange(0,3),4) for v in V)
    A=S.cuts(lo,hi);E=S.cuts(V,V)
    assert all(a<=x<=y<=b for (a,b),(x,y) in zip(A,E))
    for j in range(16):
        U=S.UBits(j,4);i=S.locate(U,A)
        if i is not None:assert S.locate(U,E)==i;ct['certified_uniform_bins']+=1
    ct['cdf_bound_controls']+=1
print(json.dumps(dict(controls=ct,cyclic_Z='2/3',local_global='2/3 versus 1/2',lazy_pending_bits=3,
                      truncation_TV_upper=str(z['TV_upper']))),flush=True)
