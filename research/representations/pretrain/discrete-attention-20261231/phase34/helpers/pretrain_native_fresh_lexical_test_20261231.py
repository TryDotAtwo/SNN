"""Exact independent finite/infinite controls for fresh lexical bindings."""
from fractions import Fraction as F
from collections import defaultdict
from itertools import permutations,product
from random import Random
from time import perf_counter
import json,math
import pretrain_native_fresh_lexical_20261231 as L
import pretrain_native_fresh_program_20261231 as P
import pretrain_native_fresh_wire_20261231 as W

def trie(Q):
    Q={w:p for w,p in Q.items() if p};assert sum(Q.values(),F(0))==1
    pref={b''}
    for w in Q:
        for i in range(1,len(w)+1):pref.add(w[:i])
    A=sorted(pref,key=lambda x:(len(x),x));I={w:i for i,w in enumerate(A)}
    M={w:sum((p for z,p in Q.items() if z.startswith(w)),F(0)) for w in A}
    f=[];R=[]
    for w in A:
        f.append(Q.get(w,F(0))/M[w]);R.append(tuple((z[-1],I[z],M[z]/M[w]) for z in A if len(z)==len(w)+1 and z.startswith(w)))
    return L.Source((F(1),)+(F(0),)*(len(A)-1),tuple(f),tuple(R))

def mixture(A,B,w):
    n=A.n
    return L.Source(tuple(w*x for x in A.alpha)+tuple((1-w)*x for x in B.alpha),A.stop+B.stop,
      A.edges+tuple(tuple((b,j+n,p) for b,j,p in R) for R in B.edges))

def direct(Q,program,obs,forbid):
    names=sorted(set().union(*map(set,Q)) - set(forbid));Z=F(0);R=defaultdict(F);G=[]
    for a in permutations(names,len(program.types)):
        p=math.prod((Q[t].get(w,F(0)) for t,w in zip(program.types,a)),start=F(1))
        if not p:continue
        Z+=p;G.append((a,p));A=[defaultdict(F) for _ in program.rows];A[0][obs.start]=F(1)
        for i,row in enumerate(program.rows):
            for d,v in A[i].items():
                if program.final[i]:R[d]+=p*v*program.final[i]
                for e in row:
                    E=b''.join(a[x] if isinstance(x,int) else x for x in e.emit)
                    A[e.dst][obs.apply(obs.effect(E),d)]+=v*e.weight
    return Z,{k:v for k,v in R.items() if v},G

rng=Random(2027);cases=18;moment_checks=0;output_checks=0;fixed_checks=0;bounds_checks=0;wire_checks=0;reuse_checks=0
names=(b'',b'a',b'ab',b'ba',b'b',b'x')
for i in range(cases):
    types=(0,0,1) if i%2 else (0,1)
    Q=[];S=[]
    for t in range(2):
        w=[rng.randrange(1,8) for a in names];s=sum(w);q={a:F(v,s) for a,v in zip(names,w)};Q.append(q)
        # Alternate a path-ambiguous but exactly same finite distribution.
        if i%3==0:S.append(mixture(trie(q),trie(q),F(2,5)))
        else:S.append(trie(q))
    if len(types)==3:
        P0=P.Program(types,((P.Edge(1,F(1,3),(0,b':')),P.Edge(2,F(1,2),(2,0))), (P.Edge(2,F(1),(1,0)),),()),
                     (F(1,6),F(0),F(1)))
    else:P0=P.Program(types,((P.Edge(1,F(1,2),(0,b':')),P.Edge(1,F(1,4),(1,0,1))),()),(F(1,4),F(1)))
    forbid={b''} if i%2 else {b'',b'x'}
    prefix=(b'',b'a',b'ab',b'a:',b'ba',b'xx')[i%6]
    obs,_,_,_=L.next_observer(prefix);bounds=P0.bounds(2);B=L.Bank(S,bounds,obs,forbid)
    Z,D,G=direct(Q,P0,obs,forbid);assert B.Z==Z
    for a,M in B.moments.items():
        N=defaultdict(F)
        for w in names:
            if w in forbid:continue
            z=math.prod((Q[t].get(w,F(0))**k for t,k in enumerate(a) if k),start=F(1))
            if z:N[obs.effect(w)]+=z
        assert M==dict(N);moment_checks+=1
    out,_=P.output(B,P0,normalize=False);assert out==D;output_checks+=1
    for w in (b'a',b'ba',b'x'):
        t=types[0];p=sum((v for a,v in G if a[0]==w),F(0))/Z if Z else F(0)
        if Z:assert B.fixed((t,),(w,))==p;fixed_checks+=1
    E=P.Enumerator(S,bounds,obs,forbid)
    E.advance(2);r=E.bound(P0)
    assert r['normalizer'][0]<=Z<=r['normalizer'][1]
    if Z:
        for j,v in D.items():
            lo,hi=r['event_bounds'][j];assert lo<=v/Z<=hi
    E.advance(100);r=E.bound(P0)
    assert not E.heap and r['normalizer']==(Z,Z) and r['known']==D;bounds_checks+=2
    w=W.pack(S,P0);ss,pp=W.unpack(w);assert ss==tuple(S) and pp==P0 and W.pack(ss,pp)==w;wire_checks+=1
    if i%4==0:
        qq=dict(Q[0]);v=qq[b'a'];qq[b'a']=v/2;qq[b'ba']+=v/2
        New=[trie(qq),S[1]];R=L.Bank(New,bounds,obs,forbid,previous=B);New0=L.Bank(New,bounds,obs,forbid)
        assert R.moments==New0.moments and R.E==New0.E and R.Z==New0.Z and R.reused==bounds[1]
        reuse_checks+=1
print(json.dumps(dict(finite_cases=cases,moment_checks=moment_checks,output_checks=output_checks,fixed_checks=fixed_checks,enumeration_enclosures=bounds_checks,wire_roundtrips=wire_checks,tied_source_reuse_controls=reuse_checks)))

def geom(stop,a,b=F(0)):
    E=tuple((c,0,p) for c,p in ((97,a),(98,b)) if p)
    return L.Source((F(1),),(stop,),(E,))

# Truly infinite lexical language, mixed power sums exact closed form.
S=(geom(F(1,3),F(2,3)),geom(F(1,2),F(1,4),F(1,4)))
B=L.Bank(S,(2,2),L.trivial_observer(),(b'',))
cnt=0
for a,M in B.moments.items():
    r=math.prod((q.stop[0]**k for q,k in zip(S,a) if k),start=F(1))
    d=sum((math.prod((q.table[0].get(c,{}).get(0,F(0))**k for q,k in zip(S,a) if k),start=F(1)) for c in (97,98)),F(0))
    assert sum(M.values(),F(0))==r/(1-d)-r;cnt+=1
Q=geom(F(1,2),F(1,2));P0=P.literal_program((0,0),(0,b',',1,b',',0))
obs,_,_,_=L.next_observer(b'a,');B=L.Bank((Q,),(2,),obs,(b'',));x=P.next_law(B,P0)
assert x['prefix_probability']==B.fixed((0,),(b'a',)) and x['conditional'][0]==0 and x['conditional'][1][97]==1
obs,_,_,_=L.next_observer(b'a,a');B=L.Bank((Q,),(2,),obs,(b'',));x=P.next_law(B,P0)
assert x['conditional'][1][97]==1
obs,_,_,_=L.next_observer(b'a,aa');B=L.Bank((Q,),(2,),obs,(b'',));x=P.next_law(B,P0)
assert x['conditional'][1][44]==F(1,2) and x['conditional'][1][97]==F(1,2)
E=P.Enumerator((Q,),(2,),obs,(b'',));en=[]
for k in (2,2,4,8,16):
    E.advance(k);r=E.bound(P0);Zlo,Zhi=r['normalizer']
    assert Zlo<=B.Z<=Zhi
    R=r['prefix_conditional_if_positive']
    if R:
        for c in (44,97,98):
            lo,hi=R[1][c];assert lo<=x['conditional'][1][c]<=hi
        en.append((E.expanded,float(Zhi-Zlo),float(R[1][44][1]-R[1][44][0])))
print(json.dumps(dict(infinite_analytic_moments=cnt,infinite_readout_controls=3,infinite_enumeration_progress=en,normalizer=str(B.Z),prefix_probability=str(x['prefix_probability']),wire_bytes=len(W.pack((Q,),P0)))))

# Independent labeled Hadamard state product; source has genuinely ambiguous
# spellings and distinct state-dependent rows. Occupancy quotient exact.
S=L.Source((F(1,3),F(1,3),F(1,3)),(F(1,2),F(3,4),F(1,4)),
    (((97,0,F(1,4)),(97,1,F(1,8)),(98,2,F(1,8))),
     ((97,0,F(1,8)),(98,1,F(1,8))),
     ((97,0,F(1,4)),(97,1,F(1,4)),(98,2,F(1,4)))))
def labeled(S,r):
    states=list(product(range(S.n),repeat=r));I={v:i for i,v in enumerate(states)}
    a=[math.prod((S.alpha[j] for j in v),start=F(1)) for v in states];R=[];f=[]
    for v in states:
        D=defaultdict(F);f.append(math.prod((S.stop[j] for j in v),start=F(1)))
        for c in (97,98):
            for z in product(*(tuple(S.table[j].get(c,{}).items()) for j in v)):
                p=math.prod((x for j,x in z),start=F(1))
                D[I[tuple(j for j,x in z)]]+=p
        R.append(dict(D))
    V,_=L.visits(a,R,f)
    return sum((v*z for v,z in zip(V,f)),F(0)),len(states)
r=3;t=perf_counter();a,m=L.moment((S,),(r,),L.trivial_observer());dt=perf_counter()-t;t=perf_counter();b,n=labeled(S,r);dl=perf_counter()-t
assert sum(a.values(),F(0))==b
P0=P.literal_program((0,0),(0,b'/',1,0))
x=P.solve_next((S,),P0,b'a',moment_limits={'max_states':1},enumeration_prefix_budget=12)
assert x['status']=='bounded'
print(json.dumps(dict(symmetric_control={'labeled_states':n,'occupancy_states':m['states'],'occupancy_seconds':dt,'labeled_seconds':dl,'exact':str(b)},fallback_status=x['status'],fallback_normalizer=list(map(str,x['bound']['normalizer'])))))
