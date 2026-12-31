"""FirstBind exact marginal, conditioning and reuse controls."""
from fractions import Fraction as F
from itertools import permutations
from collections import defaultdict
from math import prod
from time import perf_counter
from random import Random
import json
import pretrain_native_fresh_lexical_20261231 as L
import pretrain_native_fresh_program_20261231 as P
import pretrain_native_fresh_firstbind_20261231 as X

def trie(Q):
    pref={b''}
    for w in Q:
        for i in range(1,len(w)+1):pref.add(w[:i])
    A=sorted(pref,key=lambda x:(len(x),x));I={w:i for i,w in enumerate(A)}
    M={w:sum((p for z,p in Q.items() if z.startswith(w)),F(0)) for w in A}
    f=[];R=[]
    for w in A:
        f.append(Q.get(w,F(0))/M[w]);R.append(tuple((z[-1],I[z],M[z]/M[w]) for z in A if len(z)==len(w)+1 and z.startswith(w)))
    return L.Source((F(1),)+(F(0),)*(len(A)-1),tuple(f),tuple(R))

r=Random(26);cases=12;laws=identities=commits=0;names=(b'',b'a',b'ab',b'b',b'ba',b'bb')
for j in range(cases):
    Q=[];S=[]
    for t in range(2):
        A=[r.randrange(1,8) for w in names];s=sum(A);q={w:F(a,s) for w,a in zip(names,A)};Q.append(q);S.append(trie(q))
    F0=X.FirstBind(S,(2,1),forbidden=(b'',));old={b''};types=[0,0,1] if j%2 else [1,0,0]
    for t in types:
        typ=[t]+[i for i,k in enumerate(F0.bounds) for _ in range(k-int(i==t))]
        A=[]
        for a in permutations([w for w in names if w not in old],len(typ)):
            v=prod((Q[z][w] for z,w in zip(typ,a)),start=F(1));A.append((a,v))
        Z=sum((v for a,v in A),F(0));assert Z==F0.Z
        D=defaultdict(F)
        for a,v in A:D[a[0]]+=v/Z
        for w in names:assert F0.identity_mass(t,w)==D[w];identities+=1
        for p in (b'',b'a',b'ab',b'b',b'ba',b'x'):
            z=sum((v for w,v in D.items() if w.startswith(p)),F(0));law=F0.law(t,p);assert law['prefix_probability']==z
            if z:
                s=law['conditional'];assert s[0]==D[p]/z
                for c in (97,98,99):assert s[1][c]==sum((v for w,v in D.items() if w.startswith(p+bytes([c]))),F(0))/z
                assert s[0]+sum(s[1],F(0))==1
            else:assert law['conditional'] is None
            laws+=1
        w=next(w for w in reversed(names) if D[w]);p=F0.commit(t,w);assert p==D[w];old.add(w);commits+=1
    assert F0.bounds==(0,0) and F0.Z==1
print(json.dumps(dict(finite_cases=cases,exact_prefix_laws=laws,exact_identity_masses=identities,conditional_commits=commits)))

def geom(stop,a,b=F(0)):
    return L.Source((F(1),),(stop,),(tuple((c,0,p) for c,p in ((97,a),(98,b)) if p),))
S=(geom(F(1,3),F(2,3)),geom(F(1,2),F(1,4),F(1,4)))
F0=X.FirstBind(S,(2,1),(b'',));inf=0
for t,p in [(0,b''),(0,b'a'),(0,b'aa'),(1,b'b'),(1,b'ba')]:
    typ=[t]+[i for i,k in enumerate(F0.bounds) for _ in range(k-int(i==t))]
    pr=P.literal_program(typ,(0,));obs,_,_,_=L.next_observer(p);B=L.Bank(S,F0.bounds,obs,F0.forbidden)
    assert F0.law(t,p)=={k:v for k,v in P.next_law(B,pr).items() if k!='stats'};inf+=1
p=F0.commit(0,b'aa');assert p>0
for t,p in [(0,b'a'),(1,b''),(1,b'b')]:
    typ=[t]+[i for i,k in enumerate(F0.bounds) for _ in range(k-int(i==t))]
    pr=P.literal_program(typ,(0,));obs,_,_,_=L.next_observer(p);B=L.Bank(S,F0.bounds,obs,F0.forbidden)
    assert F0.law(t,p)=={k:v for k,v in P.next_law(B,pr).items() if k!='stats'};inf+=1
Q=X.FirstBind(S,F0.bounds,F0.forbidden,previous=F0);assert Q.reused==len(Q.powers) and Q.Z==F0.Z
# Finite exact draw on a simple finite support, deterministic random callback
# exercises complete STOP and resumable cap; not an empirical sampling test.
q={b'a':F(1,3),b'ab':F(1,3),b'b':F(1,3)};G=X.FirstBind((trie(q),),(2,))
z=G.draw(0,lambda n:0,max_steps=1);assert not z['complete']
z=G.draw(0,lambda n:0,prefix=z['prefix']);assert z['complete'] and G.bounds==(1,)
zz=G.draw(0,lambda n:0);assert zz['complete'] and zz['word']!=z['word'] and G.Z==1
print(json.dumps(dict(infinite_whole_observer_comparisons=inf,exact_reused_powers=Q.reused,resumable_draw=True)))

# Small scoped repeated-prefix compute control, not a real learned model.
S0=L.Source((F(1,3),F(1,3),F(1,3)),(F(1,2),F(3,4),F(1,4)),
    (((97,0,F(1,4)),(97,1,F(1,8)),(98,2,F(1,8))),
     ((97,0,F(1,8)),(98,1,F(1,8))),
     ((97,0,F(1,4)),(97,1,F(1,4)),(98,2,F(1,4)))))
prefixes=tuple(b'a'*k for k in range(7));P0=P.literal_program((0,0,0),(0,))
t=perf_counter();F0=X.FirstBind((S0,),(3,),(b'',));prep=perf_counter()-t;t=perf_counter()
v=[F0.law(0,p) for p in prefixes];firsts=perf_counter()-t;t=perf_counter();u=[]
for p in prefixes:
    o,_,_,_=L.next_observer(p);B=L.Bank((S0,),(3,),o,(b'',));u.append({k:v for k,v in P.next_law(B,P0).items() if k!='stats'})
whole=perf_counter()-t
assert u==v
print(json.dumps(dict(prefix_reuse_control={'prefixes':len(prefixes),'powers':len(F0.powers),'power_states':sum(q.stats['states'] for q in F0.powers.values()),'prefix_steps':sum(q.prefix_steps for q in F0.powers.values()),'firstbind_prepare_s':prep,'firstbind_read_s':firsts,'whole_observer_all_s':whole})))
