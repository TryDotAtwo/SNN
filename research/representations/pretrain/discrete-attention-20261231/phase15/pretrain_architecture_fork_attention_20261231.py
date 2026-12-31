"""Fork-program native LM: exact rank certificate and raw-state posterior execution.
Expects row E[state][x] as positive integer tickets with common row total, F[x][state].
All reports deterministic apart from timers. No neural or attention oracle.
"""
from collections import Counter
from fractions import Fraction
from math import gcd
from time import perf_counter
def classes(F,E):
    def numbers(xs):
        d={};return [d.setdefault(r,len(d)) for r in xs]
    c=numbers([tuple(v) for v in E]);m=len(c)
    while True:
        d=numbers([(c[i],tuple(c[f[i]] for f in F)) for i in range(m)])
        if c==d:return c
        c=d
def linear_basis(F,E,limit,p=None):
    m=len(E); A=len(F); basis={};front=[];tests=0;longest=0
    def add(raw,depth):
        nonlocal tests,longest
        tests+=1;v=list(raw)
        for i in sorted(basis):
            if not v[i]:continue
            b=basis[i];a=v[i]
            if p:v=[(z-a*y)%p for z,y in zip(v,b)]
            else:v=[z-a*y for z,y in zip(v,b)]
        i=next((i for i,z in enumerate(v) if z),None)
        if i is None:return
        if p:
            a=pow(v[i],-1,p);v=[(z*a)%p for z in v]
        else:v=[Fraction(z,v[i]) for z in v]
        basis[i]=v;front.append((raw,depth));longest=max(longest,depth)
    add([1]*m,0);i=0
    while i<len(front) and len(basis)<limit:
        raw,j=front[i];i+=1
        for x,f in enumerate(F):
            v=[E[k][x]*raw[s] for k,s in enumerate(f)]
            if p:v=[n%p for n in v]
            add(v,j+1)
            if len(basis)==limit:break
    return dict(rank=len(basis),tested_vectors=tests,max_independent_word_length=longest)
def certificate(F,E,p=65537):
    # Number of predictive right-congruence cells bounds rational rank above.
    # p a prime; nonzero minor mod p certifies same nonzero integer minor over Q.
    # Fallback for an uninformative prime or actual rank below the partition count.
    c=classes(F,E);n=1+max(c);a=linear_basis(F,E,n,p)
    if a['rank']<n:a['exact_rational_fallback']=linear_basis(F,E,n)
    return dict(states=len(E),classes=n,modulus=p,modular=a,sequential_rank=a.get('exact_rational_fallback',a)['rank'],fork_rank=n)
def primitive(vector):
    g=0
    for e in vector:
        g=gcd(g,e)
        if g==1:return vector
    return [x//g for x in vector]
def per_lane(F,E,raw,page):
    rows=[];steps=0;peakbits=0;start=perf_counter()
    for j in range(0,len(raw),page):
        s=list(range(len(E)));w=[1]*len(s)
        for x in raw[j:j+page]:
            w1=[a*E[k][x] for k,a in zip(s,w)]
            rows.append((sum(w1),sum(w)));steps+=len(s)
            s=[F[x][k] for k in s];w=primitive(w1)
            peakbits=max(peakbits,max(w).bit_length())
    return rows,dict(lane_observations=steps,peak_single_weight_bits=peakbits,seconds=perf_counter()-start)
def grouped(F,E,raw,page,reference=None):
    hist=Counter();times=[];full=0;first=0;peakbits=0;start=perf_counter()
    for j in range(0,len(raw),page):
        n={s:1 for s in range(len(E))};single=None;sync=None
        for t,x in enumerate(raw[j:j+page]):
            if single is not None:
                a,b=E[single][x],1;single=F[x][single];hist[1]+=1
            else:
                hist[len(n)]+=1;p={};a=0;b=sum(n.values())
                for k,z in n.items():
                    h=z*E[k][x];a+=h;k2=F[x][k];p[k2]=p.get(k2,0)+h
                if len(p)==1:single=next(iter(p));sync=t+1
                else:n=dict(zip(p,primitive(list(p.values()))));peakbits=max(peakbits,max(n.values()).bit_length())
            if reference is not None:
                c,d=reference[j+t];assert a*d==b*c;full+=1
        times.append(sync)
    return dict(active_width_hist=dict(sorted(hist.items())),lane_observations=sum(k*v for k,v in hist.items()),first_singleton_by_page=times,checked_raw_probabilities=full,peak_aggregate_weight_bits=peakbits,seconds=perf_counter()-start)
def audit(F,E0,raw,page=4096):
    F=[tuple(map(int,r)) for r in F];E=[tuple(1+256*int(z) for z in r) for r in E0]
    assert all(sum(r)==65536 for r in E) and len(F)==256
    t=perf_counter();rank=certificate(F,E);dt=perf_counter()-t
    ref,rt=per_lane(F,E,raw,page)
    g=grouped(F,E,raw,page);v=grouped(F,E,raw,page,ref)
    return dict(bytes=len(raw),page=page,certificate=rank,rank_seconds=dt,reference=rt,grouped=g,exact_checked=v['checked_raw_probabilities'])
