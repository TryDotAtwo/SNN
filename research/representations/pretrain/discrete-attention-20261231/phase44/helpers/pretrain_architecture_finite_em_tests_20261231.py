from pretrain_architecture_finite_em_20261231 import *
from time import perf_counter
from itertools import product
import random,json,math,hashlib,resource

def partitions(n):
    P=[[]]
    for i in range(n):
        Q=[]
        for p in P:
            Q.append(p+[[i]])
            for j,b in enumerate(p):Q.append(p[:j]+[b+[i]]+p[j+1:])
        P=Q
    return P
def brute(V,alpha):
    r=len(alpha);eta=sum(alpha);n=len(V);z=F(0);G=[[F(0)]*r for _ in V];T=[F(0)]*r
    for p in partitions(n):
        for a in product(range(r),repeat=len(p)):
            w=prod(alpha[j]*factorial(len(b)-1)*prod(V[i][j]for i in b)for b,j in zip(p,a))
            z+=w
            for b,j in zip(p,a):
                T[j]+=w
                for i in b:G[i][j]+=w
    return z/rising(eta,n),tuple(tuple(x/z for x in v)for v in G),tuple(x/z for x in T)
rng=random.Random(321226);checks=0
for trial in range(12):
    r=2+rng.randrange(2);n=3+rng.randrange(3);A=tuple(F(1+rng.randrange(4),2)for j in range(r));V=[]
    for i in range(n):
        v=tuple(F(rng.randrange(5))for j in range(r))
        if not any(v):v=(F(1),)*r
        V.append(v)
    H=Counter(V);z,g,t=brute(V,A)
    Q=[moments(hk(H),A,a)for a in ('atom','type','rank')]
    assert all(v['Z']==z and v['tables']==t and v['means']==Q[0]['means']for v in Q);checks+=1
    for i,v in enumerate(V):
        H[v]-=1;R=moments(hk(H),A,table=False);H[v]+=1
        p=tuple(v[j]*R['means'][j]*R['Z']/z for j in range(r));assert p==g[i];checks+=1
# Exact gcd-free log sign including cancellation and rational weighted
# products independently checked by small cleared exponents.
for it in range(40):
    A=[(F(1+rng.randrange(12),1+rng.randrange(12)),F(rng.randrange(5),6))for j in range(3)]
    B=[(F(1+rng.randrange(12),1+rng.randrange(12)),F(rng.randrange(5),6))for j in range(3)]
    a=prod(p**int(6*w)for p,w in A);b=prod(p**int(6*w)for p,w in B)
    assert compare(A,B,Counter())==int(a>b)-int(a<b);checks+=1
assert compare(((F(12),F(1,3)),(F(3),F(-1,3))),((F(2),F(2,3)),),Counter())==0;checks+=1
# Exact atom simplex M-step versus independent exhaustive low-ticket Q
# objective (small rational responsibilities so explicit products possible).
for it in range(12):
    A=3;D=5;R=[];G=[]
    for j in range(4):
        n=tuple(rng.randrange(3)for y in range(A));R.append((Row((F(1,3),)*A,F(2)),n));G.append(F(1+rng.randrange(3),3))
    def val(x):
        return prod(rising(a+row.share*F(t,D),n)**int(3*w)for (row,N),w in zip(R,G)for a,t,n in zip(row.beta,x,N))
    x=atom_step(R,G,D,Counter());assert val(x)==max(val(x)for x in compositions(D,A));checks+=1

# One prospective synthetic raw construction, not language. Four hidden
# regime symbols (not supplied to learner); candidate r=2 cannot model
# all regimes exactly. External page boundaries are actual row births.
rng=random.Random(20261231);raw=[];A=4
for q in range(18):
    hidden=rng.randrange(A);raw.append(bytes(hidden if rng.randrange(4)<3 else rng.randrange(A)for i in range(12)))
spec=Row((F(1,4),)*A,F(1));records=[(spec,tuple(Counter(w)[y]for y in range(A)))for w in raw]
Dg=Dw=8;eta=F(1);start=random.Random(311226);a=[]
for j in range(2):
    n=Counter(start.randrange(A)for i in range(Dg));a.append(tuple(n[y]for y in range(A)))
w=(Dw//2,Dw-Dw//2);a=tuple(a)
t0=perf_counter();x=atom_step(records,(F(1),)*len(records),Dg,Counter());B=pack((x,),(Dw,),Dg,Dw,eta);b0=likelihood(records,*rationals((x,),(Dw,),Dg,Dw),eta);tb=perf_counter()-t0
t0=perf_counter();F2=fit(records,a,w,Dg,Dw,eta,6,max_terms=128);tm=perf_counter()-t0
Q=unpack(F2['checkpoint']);z=likelihood(records,*rationals(Q[0],Q[1],Q[2],Q[3]),Q[4]);assert z==F2['likelihood']
def logF(x):return math.log(x.numerator)-math.log(x.denominator)
lp=logF(z);lb=logF(b0);gain=lp-lb;price=(len(F2['checkpoint'])-len(B))*math.log(256)
print(json.dumps(dict(controls=checks,benchmark=dict(raw_sha=hashlib.sha256(b''.join(raw)).hexdigest(),rows=len(raw),events=sum(map(len,raw)),alphabet=A,
    row_spec_beta=[str(x)for x in spec.beta],row_share=str(spec.share),Dg=Dg,Dw=Dw,eta=str(eta),initial_atoms=a,initial_weights=w,
    baseline_atom=x,baseline_checkpoint=B.hex(),baseline_bytes=len(B),baseline_seconds=tb,baseline_negative_log=-lb,
    learned_atoms=Q[0],learned_weights=Q[1],learned_checkpoint=F2['checkpoint'].hex(),learned_bytes=len(F2['checkpoint']),
    learned_seconds=tm,learned_negative_log=-lp,raw_gain_nats=gain,price_nats=price,paid_gain_nats=gain-price,
    exact_paid_positive=z/b0>F(2)**(8*(len(F2['checkpoint'])-len(B))),fit_history=[[logF(a),b,c]for a,b,c in F2['history']],
    stop=F2['stop'],stats=F2['stats'],peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source='constructed only'))),flush=True)
