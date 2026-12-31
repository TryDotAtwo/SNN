"""Independent deterministic construction controls, not language fitting.
See prereg: compare full declared positive rational kernel, exact physical
state, approximate laws, all-use code-paid score. No raw corpus.
"""
from fractions import Fraction as F
from collections import defaultdict
from random import Random
from time import perf_counter
import json,hashlib,sys
import pretrain_native_rational_relative_20261231 as C
import pretrain_native_relative_approx_20261231 as A
import pretrain_native_relative_approx_modes_20261231 as B
import pretrain_native_relative_approx_dispatch_20261231 as D
import pretrain_native_record_key_exact_20261231 as E

TV=F(1,1000);LOG=TV;eta=A.bound_eta(TV,LOG)
rng=Random(609172);ct=defaultdict(int);start=perf_counter()
def oracle(M,tape):
    x=[[F(0) for c in range(M.A)] for i in range(M.n)];out=[]
    for k,y in tape:
        z=[[F(0) for c in range(M.A)] for i in range(M.n)]
        for i,v in enumerate(M.P):
            for j,w in v:
                for c in range(M.A):z[j][c]+=w*x[i][c]
        if k is not None:
            for i,w in M.U[k]:z[i][y]+=w
        x=z;v=[]
        for q,r in enumerate(M.R):
            u=tuple(p+sum((w*x[i][c] for i,w in r),F(0)) for c,p in enumerate(M.prior[q]));s=sum(u)
            v.append(tuple(a/s for a in u))
        out.append(tuple(v))
    return tuple(out)
def law_check(o,truth,p=40):
    z=o.exact_diagnostic();assert sum(z)==1 and all(v>0 for v in z)
    assert sum(abs(x-y) for x,y in zip(z,truth))/2<=o.eta<=TV
    assert o.log_error_upper()<=LOG
    for i,(x,y) in enumerate(zip(z,truth)):
        assert (1-o.eta)*y<=x and (1-o.eta)*x<=y
        a,b=o.prob_interval(i,p)
        assert a[0]*A.two(a[1])<=y<=b[0]*A.two(b[1])
    k=o.true_mode()
    if k is not None:assert k==max(range(len(truth)),key=lambda i:(truth[i],-i));ct['certified_modes']+=1
    ct['law_checks']+=1;ct['probability_checks']+=len(truth)
    return float(sum(abs(x-y) for x,y in zip(z,truth))/2)
u=(((0,F(1,3)),(1,F(2,7))),((1,F(5,3)),))
r=(((0,F(3,5)),(1,F(1,7))),((0,F(2,3)),(1,F(5,4))))
pri=((F(1,3),F(4,5),F(1,2)),(F(7,3),F(1,4),F(2,3)))
# Noncontractive observable recurrence, follows rank-one 2x/decay prior
# control but tests general multi-key/query rational row products.
G=C.Realization((((0,F(3,2)),(1,F(1,3))),((0,F(1,7)),(1,F(1,2)))),u,r,pri)
# Strictly contractive spectral radius but a column sum >1; exact v
# certificate is essential, uniform-norm screen deliberately insufficient.
S=C.Realization((((1,2),),((0,F(1,8)),(1,F(1,5)))),u,r,pri)
# Two general structural controls only: positive growing and contracting.
def tape(M,H):return tuple((None,None) if not rng.randrange(5) else (rng.randrange(M.K),rng.randrange(M.A)) for _ in range(H))
results={}
for name,M,H in (('growing',G,512),('contracting',S,2048)):
    t=tape(M,H);R={};tm=perf_counter();Q=oracle(M,t);ot=perf_counter()-tm
    assert A.pack(A.unpack(A.pack(M)))==A.pack(M);ct['model_roundtrip']+=1
    # Scaled exact and relative entire same workload; grid entire
    # contractive workload. History exact checked only selected endpoints
    # so no artificial weak baseline O(T²) benchmark.
    for kind in ('relative','scaled_exact')+(('grid',) if name=='contracting' else ()):
        a=perf_counter();o,plan=D.prepare(M,H,(H,)*M.Q,H,TV,LOG,force=kind,probe_contraction=True);prep=perf_counter()-a
        # Measure exact same generating work, then independent diagnostics,
        # including explicit big-int conversion only in validation.
        a=perf_counter();O=[]
        for k,y in t:o.step(k,y);O.append(tuple(o.law(q) for q in range(M.Q)))
        loop=perf_counter()-a;a=perf_counter();tv=0
        for v,w in zip(O,Q):
            for z,x in zip(v,w):
                if kind=='scaled_exact':assert z.exact_diagnostic()==x;ct['exact_scaled_checks']+=1
                else:tv=max(tv,law_check(z,x))
        val=perf_counter()-a
        R[kind]=dict(plan=plan,report=o.report(),prep_seconds=prep,loop_seconds=loop,validation_seconds=val,observed_max_TV=tv)
        old=o.snapshot();o.reset()
        z=o.law(0).exact_diagnostic();p=tuple(v/sum(M.prior[0]) for v in M.prior[0])
        assert sum(abs(a-b) for a,b in zip(z,p))/2<=TV;ct['reset_controls']+=1
    h=B.History(M,H)
    for j,e in enumerate(t,1):
        h.step(*e)
        if j in (32,128,512,H):
            for q in range(M.Q):assert h.law(q).exact_diagnostic()==Q[j-1][q];ct['history_checks']+=1
    R['history_final']=h.report()
    R['sizing']=[]
    for h0 in (32,128,512)+( (2048,) if H==2048 else ()):
        # No bodies replayed merely to size exact planned representations.
        l=[]
        for mode in ('relative','scaled_exact','history_exact')+(('grid',) if name=='contracting' else ()):
            if mode=='relative':o=A.Relative(M,h0,eta,allocate=False)
            elif mode=='grid':o=B.Grid(M,eta,B.contraction(M),False)
            elif mode=='scaled_exact':o=B.Scaled(M,h0,False)
            else:o=B.History(M,h0,False)
            l.append(D.price(o,h0,(h0,)*M.Q))
        R['sizing'].append(dict(H=h0,plans=l))
    o,plan=D.prepare(M,H,(H,)*M.Q,H,TV,LOG,prefer='memory',probe_contraction=True)
    R['selector']=plan;R['oracle_seconds']=ot
    if name=='contracting':
        # Horizon-independent state and law; no hidden counter.
        o,p=D.prepare(M,None,(H,)*M.Q,H,TV,LOG,force='grid');assert p['selected']['state_payload_bytes']==R['grid']['report']['state_payload_bytes']
        for k,y in t[:32]:o.step(k,y)
        assert o.snapshot_upper()==len(o.snapshot());ct['unbounded_horizon_grid']=1
    results[name]=R

# Exact all-use code-paid discrete edit. One query per tick per head;
# all model candidates share tape, no semantic target fitting.
V=[G]
P=list(G.P);P[0]=((0,F(4,3)),(1,F(1,3)));V.append(C.Realization(tuple(P),G.U,G.R,G.prior))
U=list(G.U);U[0]=((0,F(2,3)),(1,F(2,7)));V.append(C.Realization(G.P,tuple(U),G.R,G.prior))
p0=list(G.prior);p0[1]=(F(7,3),F(1,4),F(3,2));V.append(C.Realization(G.P,G.U,G.R,tuple(p0)))
t=tape(G,32);docs=(tuple((k,y,((0,j%3),(1,(j+1)%3))) for j,(k,y) in enumerate(t)),)
bits=tuple(8*len(A.pack(m)) for m in V)
X=[];exact_meta=[]
for m,b in zip(V,bits):
    H=len(t);cap=2+2*len(t)*m.Q*D.exact_temp_width(m,H)*m.A*2
    z,a=D.exact_score(m,docs,b,cap,force='scaled_exact');assert z is not None;X.append(z);exact_meta.append(a)
w=max(range(len(X)),key=lambda j:(X[j][0]*A.two(-X[j][1]),-j))
z=D.certified_selection(V,docs,bits,TV,LOG,exact_fallback=True,max_product_bits=max(x['product_bit_bound'] for x in exact_meta),approx_plan=dict(force='relative'),exact_plan=dict(force='scaled_exact'))
assert z['winner']==w;ct['joint_tied_winner']=1
for x,(a,b) in zip(X,z['intervals']):
    p=x[0]*A.two(-x[1]);assert a[0]*A.two(a[1])<=p<=b[0]*A.two(b[1]);ct['score_interval_checks']+=1
# Exact identical score tie forces fallback (or a proof from exact direct
# identity in a stronger planner); no hidden choice on unresolved.
same=(V[0],V[0]);bb=bits[:1]*2
zz=D.certified_selection(same,docs,bb,TV,LOG,approx_plan=dict(force='relative'))
assert zz['winner'] is None and zz['possible']==(0,1);ct['unresolved_without_replay']=1
zz2=D.certified_selection(same,docs,bb,TV,LOG,exact_fallback=True,max_product_bits=exact_meta[0]['product_bit_bound'],approx_plan=dict(force='relative'),exact_plan=dict(force='scaled_exact'))
assert zz2['winner']==0 and len(zz2['replays'])==2;ct['exact_tie_fallback']=1
try:D.prepare(G,512,(512,512),TV=0,logloss=0,max_payload_bytes=1)
except A.Limit:ct['unadmitted_exact_refusal']=1
else:raise AssertionError('impossible resource cap')
def js(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,dict):return {str(k):js(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [js(v) for v in x]
    return x
print(json.dumps(js(dict(controls=dict(ct),modes=results,all_use=dict(winner=w,price_bits=bits,certified=z,exact=exact_meta,uncertain=zz['possible'],tie_replay=zz2['replays']),seconds=perf_counter()-start))),flush=True)
