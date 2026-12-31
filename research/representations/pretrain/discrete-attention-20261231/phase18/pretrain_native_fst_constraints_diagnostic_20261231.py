"""Actual verified constraint-partition frozen inner FIT raw channel.
Old validation closed; only new held-out tuple subset inside prior FIT.
"""
import math,time,hashlib,json,resource
from collections import Counter,defaultdict
from fractions import Fraction as F
import pretrain_native_fst_20261231 as T
import pretrain_native_fst_constraints_20261231 as C
import pretrain_native_fst_diagnostic_20261231 as D
import pretrain_tied_categorical_subset_20261231 as X

def reconstruct(S,color):
    assert len(color)==len(S) and color[0]==0
    H=defaultdict(Counter);succ={}
    for p,R in enumerate(S):
        c=color[p]
        for u,(v,d) in R.items():
            H[c,u].update(v)
            if d is not None:
                z=color[d];assert (c,u) not in succ or succ[c,u]==z;succ[c,u]=z
    return color,H,succ

def unpack_any(w):
    if w[:4]==b'NFT1':return T.Model.unpack(w)
    if w[:4]==b'NFM1':return C.SharedMode.unpack(w)
    assert w[:4]==b'NTL1';r=T.Reader(w);r.take(4);B=unpack_any(r.f());E={}
    for _ in range(r.u()):
        a,b=r.f(),r.f();tag=r.take(1)[0]
        if tag==1:
            c=r.f();j=r.take(1)[0];assert 1<=j<=255
            E[a,b]=(F(j,256),{c:F(1)},b'\x01'+T.field(c)+bytes([j]))
        else:
            assert tag==2;k=r.u();H={}
            for z in range(k):
                c=r.f();v=r.u();assert c not in H and v>0;H[c]=v
            n=sum(H.values());p=b'\x02'+T.uv(k)+b''.join(T.field(c)+T.uv(v) for c,v in sorted(H.items()))
            E[a,b]=(F(n,n+k),{c:F(v,n) for c,v in H.items()},p)
    assert r.i==len(w);return T.TupleModel(B,E)

def unpack_outer(w):
    r=T.Reader(w);assert r.take(4)==b'NFTR';key=tuple(r.f() for _ in range(3));m,g=r.take(2);M=unpack_any(r.f());assert r.i==len(w)
    return key,m,g,M

def simple_shared_screen(E,Q):
    best=None;count=0;t=time.perf_counter()
    for o in range(32):
        for kind in 'UP':
            M,diag=C.shared_simple(E,o,Q,kind)
            ll,L,n=T.stats_model(M,E);w=len(M.pack());count+=1
            if best is None or X.compare_ledgers(L,8*w,best[2],8*len(best[0].pack()),T.PREC)['sign']>0:best=M,ll,L,diag
    return best,dict(candidates=count,seconds=time.perf_counter()-t)

def prefix_upper(Docs,E,marker,B,order,cache,Q,K):
    class Upper:
        def likelihood(self,a,b,c):return F(1)
        def prefix(self,a,b,r):return F(1)
    R,counts,ov=D.raw_ratios(Docs,E,Upper(),marker,B,order,cache)
    H=Counter(max(F(1),v) for rr in R.values() for p,e,v in rr)
    L=C.ratio_ledger(H);z=sum(n*(math.log(v.numerator)-math.log(v.denominator)) for v,n in H.items())
    # Full unmerged K-state realizations in either declared wire family.
    # Every reachable state except root needs incoming explicit row in sparse.
    # Dense all-cells representation independent row presence.
    head=7+sum(len(T.uv(x)) for x in Q)+len(T.uv(K))+1
    bw=max(1,(K*(T.N+1)-1).bit_length())
    dense=head+(K*T.N*T.N*bw+7)//8
    sparse=head+K+(K-1)*(T.PAIR_WIDTH+(bw+7)//8)
    old=C.code_lower(Q,K)
    lower=min(dense,sparse,old)
    # Even outer interface/wire overhead omitted makes lower conservative.
    no=X.certificate(L,8*lower,T.PREC)['sign']<=0
    return dict(raw_gain_upper_nats=z,min_model_wire_bytes=lower,cannot_pay=no,overlap=ov,events=counts)

def run(color,solver_diag):
    t=time.perf_counter();Docs,h=T.read_docs('gsm8k_train.jsonl');assert h=='182ebeaf47d111f57c1768d0feb4b8837126a735c5d8c53cadbe481cee99cbc4'
    # Data-driven structural screen frozen before solving.
    key=(bytes.fromhex('2b'),bytes.fromhex('3d'),bytes.fromhex('3c'));o=7
    E=T.events(Docs,*key);fit=[e for e in E if C.inner_fit(e)];val=[e for e in E if C.inner_val(e)]
    assert all(T.split(e) for e in fit+val);assert set((e.a,e.b) for e in fit).isdisjoint((e.a,e.b) for e in val)
    S=T.trie(fit,o);st=C.structure(S);assert (len(fit),st['obs'],st['prefix_unavoidable_error'],st['K_noise_lb'])==(2863,9706,141,2)
    part=reconstruct(S,color);error=sum(sum(v.values())-max(v.values()) for v in part[1].values());assert error==solver_diag['exact_error']
    Q=T.qcounts(fit);Em=T.Emissions(Q)
    learned0=C.probabilistic_from_partition(part,Em,o);learned=T.minimize(learned0)
    ll,L,_=T.stats_model(learned,fit);l0,L0,_=T.stats_model(learned0,fit);assert X.compare_ledgers(L,0,L0,0,T.PREC)['sign']==0
    shared,sd=C.shared_partition(part,Q,o)
    # Strong same input/representation baselines across all orientations.
    q=time.perf_counter();BO,ss=T.screen(fit,Em);old=BO[0];oldscreen=time.perf_counter()-q
    BS,sd0=simple_shared_screen(fit,Q);sm=BS[0]
    marker_counts=Counter(e.next_byte for e in fit if e.next_byte is not None and e.next_byte not in T.AI);marker=max(marker_counts,key=lambda x:(marker_counts[x],-x))
    B,order=D.unpackbase(open('gsm_base.bin','rb').read());cache={}
    pu=prefix_upper(Docs,fit,marker,B,order,cache,Q,len(S))
    models=[('simple_row',old),('simple_shared',sm),('learned_row',learned),('learned_shared',shared)]
    if not pu['cannot_pay']:models.append(('prefix',T.Merge(S,Em,o).finish()))
    # Literal residual over both strong base representations, not weaker
    # arbitrary orientation/memorization control.
    models.extend((('literal_row',T.fit_tuple(old,fit)),('literal_shared',T.fit_tuple(sm,fit))))
    final={};frozen={};best=None
    for name,M in models:
        q=time.perf_counter();R,counts,ov=D.raw_ratios(Docs,fit,M,marker,B,order,cache);g,(raw,A),checks=D.gate(R,ov);W=D.outer(M,key,marker,g);price=8*len(W)
        k,m,j,M1=unpack_outer(W);assert (k,m,j)==(key,marker,g) and M1.pack()==M.pack()
        l,CL,n=D.conditional(M,fit)
        final[name]=dict(states=len(M.rows) if isinstance(M,T.Model) else len(M.base.rows),
          model_kind=M.kind if isinstance(M,T.Model) else 'literal',orientation=M.o,
          wire_bytes=len(W),wire_sha256=hashlib.sha256(W).hexdigest(),gate_256=g,
          conditional_fit_ll=l,raw_fit_gain_nats=raw,raw_fit_net_nats=raw-price*math.log(2),
          raw_fit_pays=X.certificate(A,price,T.PREC)['sign']>0,raw_fit_counts=counts,raw_fit_overlap=ov,
          gate_checks=checks,fit_score_s=time.perf_counter()-q)
        frozen[name]=(M,g,W,A,price)
        if best is None or X.compare_ledgers(A,price,best[1],best[2],T.PREC)['sign']>0:best=name,A,price
        print(json.dumps({'frozen_inner_fit':name,'result':final[name]}),flush=True)
    winner=best[0] if X.certificate(best[1],best[2],T.PREC)['sign']>0 else None
    # New inner heldout only after model/gates frozen; old val not touched.
    for name,(M,g,W,A,price) in frozen.items():
        q=time.perf_counter();R,counts,ov=D.raw_ratios(Docs,val,M,marker,B,order,cache);raw,V=D.raw_ledger(R,g,ov);l,CL,n=D.conditional(M,val)
        final[name].update(conditional_val_ll=l,raw_val_gain_nats=raw,raw_val_net_nats=raw-price*math.log(2),
            raw_val_counts=counts,raw_val_overlap=ov,val_score_s=time.perf_counter()-q)
    return dict(selected_interface=[x.hex() for x in key],orientation=o,inner_fit_activations=len(fit),inner_val_activations=len(val),
      exact_error=error,solver=solver_diag,learned_shared_repr=sd,simple_shared_repr=BS[3],simple_shared_screen=sd0,
      simple_row_screen_s=oldscreen,prefix_upper=pu,model_results=final,fit_selected=winner,
      artifact_hex={n:v[2].hex() for n,v in frozen.items() if n in {'learned_shared',winner}},
      scope='Inner FIT pair hash within prior FIT; old validation closed; structural state partition from raw counts, no arithmetic filter or operation library; gate/model selected before inner val',
      wall_s=time.perf_counter()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
