"""Actual GSM TRAIN raw interface screen + native FST fit and raw law.
No native arithmetic OPS or verified-output filter, no official TEST.
"""
import time,json,math,hashlib,resource
from collections import Counter,defaultdict
from fractions import Fraction as F
from bisect import bisect_left
import pretrain_native_fst_20261231 as T
import pretrain_tied_categorical_subset_20261231 as X
# Reuse frozen common WB4 backbone only (no arithmetic functions called).
from gsm_compose import unpackbase

def pick_interfaces(pre):
    G=defaultdict(list)
    for e in pre['top_potential_over_copy']:G[e['op_hex'],e['bound_hex']].append(e)
    out=[]
    for k,R in G.items():
        # Prefer complete causal interface if available, then highest
        # compatible support beyond constant/copy. Else include misses.
        v=[e for e in R if e['causal_activations']==e['rows']] or R
        def f(e):
            u=max(e['forward']['compatible_upper'],e['reverse']['compatible_upper'])
            return (u-max(e['constant_upper'],e['copy_best']),u,-len(bytes.fromhex(e['left_suffix_hex'])))
        e=max(v,key=f);out.append(e)
    return out

def triple(e):return tuple(bytes.fromhex(e[k]) for k in ('op_hex','bound_hex','left_suffix_hex'))

def base_prob(B,order,d,p,cache):
    y=d[p];key=(d[max(0,p-order):p],y)
    if key in cache:return cache[key]
    n,z,c=B[0,0];q=F(2*c.get(y,0)+1,2*n+256)
    for m in range(1,min(order,p)+1):
        v=B.get((m,int.from_bytes(d[p-m:p],'big')))
        if v:
            n,z,c=v;q=(c.get(y,0)+z*q)/(n+z)
    cache[key]=q;return q

def raw_ratios(D,E,M,marker,B,order,cache):
    result=defaultdict(list);P={};counts=Counter()
    for z in E:
        d=D[z.doc];p=z.pos
        if p==len(d):counts['at_horizon']+=1;continue
        i=p
        while i<len(d) and d[i] in T.AI:i+=1
        r=d[p:i]
        if i==len(d):kind='prefix';e=i
        elif d[i]==marker:kind='whole';e=i+1
        else:kind='miss';e=p+1
        k=(z.a,z.b,r,kind)
        if kind=='miss':R=F(0)
        else:
            if k not in P:P[k]=M.prefix(z.a,z.b,r) if kind=='prefix' else M.likelihood(z.a,z.b,r)
            q=F(1)
            for j in range(p,e):q*=base_prob(B,order,d,j,cache)
            R=P[k]/q
        result[z.doc].append((p,e,R));counts[kind]+=1
    overlap=0
    for di,rows in result.items():
        rows.sort();assert len({p for p,e,r in rows})==len(rows)
        for i,(p,e,r) in enumerate(rows):
            if r and i+1<len(rows) and rows[i+1][0]<e:overlap+=1
    return result,dict(counts),overlap

def raw_ledger(R,j,overlap):
    # Relative likelihood to unchanged proper base; exact stopped source.
    g=F(j,256);H=Counter()
    if not overlap:
        for rows in R.values():
            for p,e,r in rows:H[1-g+g*r]+=1
    else:
        for rows in R.values():
            pp=[p for p,e,r in rows];n=len(rows);A=[F(0)]*(n+1);A[0]=F(1)
            for i,(p,e,r) in enumerate(rows):
                A[i+1]+=A[i]*(1-g)
                if r:A[bisect_left(pp,e)]+=A[i]*g*r
            H[A[-1]]+=1
    fact=Counter();e=0;ll=0.
    for v,m in H.items():
        assert v>0;ll+=m*(math.log(v.numerator)-math.log(v.denominator))
        a,k=X.twos(v.numerator);b,l=X.twos(v.denominator);e+=m*(k-l)
        if a>1:fact[a]+=m
        if b>1:fact[b]-=m
    return ll,X.Ledger(tuple(sorted((a,m) for a,m in fact.items() if m)),e)

def gate(R,ov):
    cache={}
    def s(j):
        if j not in cache:cache[j]=raw_ledger(R,j,ov)
        return cache[j]
    if not ov:
        l=1;h=255
        while l<h:
            m=(l+h)//2
            if X.compare_ledgers(s(m+1)[1],0,s(m)[1],0,T.PREC)['sign']>0:l=m+1
            else:h=m
        j=l
    else:
        j=1
        for k in range(2,256):
            if X.compare_ledgers(s(k)[1],0,s(j)[1],0,T.PREC)['sign']>0:j=k
    return j,s(j),len(cache)

def outer(M,key,marker,g):
    return b'NFTR'+b''.join(T.field(x) for x in key)+bytes([marker,g])+T.field(M.pack())

def conditional(M,E):
    if isinstance(M,T.TupleModel):return T.stats_strings(M,E)
    return T.stats_model(M,E)

def run(pre,merge_seconds):
    start=time.perf_counter();D,dig=T.read_docs('gsm8k_train.jsonl');assert dig==pre['train_tuple_sha'];keyinfo=pick_interfaces(pre)
    screen=[];stash=[]
    for e in keyinfo:
        key=triple(e);E=T.events(D,*key);assert len(E)==e['causal_activations'];fit=[z for z in E if T.split(z)];val=[z for z in E if not T.split(z)]
        assert set((z.a,z.b) for z in fit).isdisjoint((z.a,z.b) for z in val)
        Q=T.qcounts(fit);em=T.Emissions(Q)
        tt=time.perf_counter();B,rows=T.screen(fit,em);base,ll,L=B
        q0=T.Model(base.o,'U',Q,[{}]);qll,qL,_=T.stats_model(q0,fit)
        S=T.trie(fit,base.o);P=T.Merge(S,em,base.o);prefix=P.finish()
        pll=prefll=P.ll
        potential=max(e['forward']['compatible_upper'],e['reverse']['compatible_upper'])
        info=dict(key_hex=[x.hex() for x in key],all_activations=len(E),fit_activations=len(fit),val_activations=len(val),
            fit_numeric=sum(z.c is not None for z in fit),val_numeric=sum(z.c is not None for z in val),
            candidate_preflight_support_ratio=potential/len(E),preflight_num=potential,
            best_simple_orientation=base.o,best_simple_kind=base.kind,best_simple_states=len(base.rows),
            best_simple_wire=len(base.pack()),best_simple_ll=ll,q_only_ll=qll,q_only_wire=len(q0.pack()),
            simple_pays_vs_q=X.compare_ledgers(L,8*len(base.pack()),qL,8*len(q0.pack()),T.PREC)['sign']>0,
            prefix_states=len(prefix.rows),prefix_wire=len(prefix.pack()),prefix_train_ll=pll,prefix_history_gap=pll-ll,
            screening_s=time.perf_counter()-tt,all_orientations=rows)
        screen.append(info);stash.append((key,E,fit,val,em,base,L,P,prefix,info))
        print(json.dumps({'screen':{k:v for k,v in info.items() if k!='all_orientations'}}),flush=True)
    possible=[i for i in range(len(stash)) if screen[i]['simple_pays_vs_q'] and screen[i]['prefix_history_gap']>0]
    if not possible:possible=[i for i in range(len(stash)) if screen[i]['simple_pays_vs_q']]
    if not possible:return {'screen':screen,'status':'no positive simple native interface','train_tuple_sha':dig}
    # Predetermined evidence selection: consistency fraction (not op names),
    # tie exact fit history gap, then coverage. No validation score used.
    i=max(possible,key=lambda i:(F(screen[i]['preflight_num'],screen[i]['all_activations']),
                      screen[i]['prefix_history_gap'],screen[i]['all_activations']))
    key,E,fit,val,em,base,L,P,prefix,info=stash[i]
    print(json.dumps({'selected_fit_interface':info['key_hex'],'orientation':base.o,'initial_states':P.initial}),flush=True)
    t=time.perf_counter();M=P.fit(time.perf_counter()+merge_seconds);merge_s=time.perf_counter()-t
    ll,actual,n=T.stats_model(M,fit);expected=T.sumledger((x[2],1) for x in P.ss.values())
    assert X.compare_ledgers(actual,0,expected,0,T.PREC)['sign']==0 and abs(ll-P.ll)<1e-5
    # Same law quotient, no massive partition work if unfinished large tree.
    # Full finite alphabet refinement charged actual time.
    t=time.perf_counter();MM=T.minimize(M) if P.complete else M;min_s=time.perf_counter()-t
    ml,mL,_=T.stats_model(MM,fit);assert X.compare_ledgers(mL,0,actual,0,T.PREC)['sign']==0
    assert T.Model.unpack(MM.pack()).pack()==MM.pack()
    t=time.perf_counter();lit=T.fit_tuple(base,fit);lit_s=time.perf_counter()-t;assert T.TupleModel.unpack(lit.pack()).pack()==lit.pack()
    marker_counts=Counter(z.next_byte for z in fit if z.next_byte is not None and z.next_byte not in T.AI)
    if not marker_counts:return {'screen':screen,'status':'no observed raw delimiter','train_tuple_sha':dig}
    marker=max(marker_counts,key=lambda z:(marker_counts[z],-z))
    # True raw FIT gate/price before withheld tuple evaluation.
    B,order=unpackbase(open('gsm_base.bin','rb').read());cache={};models=[('simple',base),('prefix',prefix),('literal',lit),('learned',MM)]
    final={};best=None;frozen={}
    for name,C in models:
        t=time.perf_counter();R,counts,ov=raw_ratios(D,fit,C,marker,B,order,cache);g,(raw,LA),checks=gate(R,ov);W=outer(C,key,marker,g);price=8*len(W)
        l,ll0,_=conditional(C,fit)
        final[name]=dict(model_kind=C.kind if isinstance(C,T.Model) else 'literal',states=len(C.rows) if isinstance(C,T.Model) else len(C.base.rows),
            wire_bytes=len(W),model_bytes=len(C.pack()),conditional_fit_ll=l,conditional_fit_net=l-price*math.log(2),
            raw_fit_gain_nats=raw,raw_fit_net_nats=raw-price*math.log(2),raw_fit_pays=X.certificate(LA,price,T.PREC)['sign']>0,
            gate_256=g,raw_fit_event_counts=counts,raw_fit_overlap=ov,gate_checks=checks,fit_score_s=time.perf_counter()-t,
            wire_sha256=hashlib.sha256(W).hexdigest())
        frozen[name]=(C,g,W,LA,price)
        if best is None or X.compare_ledgers(LA,price,best[1],best[2],T.PREC)['sign']>0:best=name,LA,price
        print(json.dumps({'frozen_fit_model':name,'summary':final[name]}),flush=True)
    # Frozen selection by FIT true raw gain net price vs off.
    winner=best[0] if X.certificate(best[1],best[2],T.PREC)['sign']>0 else None
    # Only now evaluate withheld input-pair groups, no retune or switching.
    for name,(C,g,W,L,price) in frozen.items():
        t=time.perf_counter();R,counts,ov=raw_ratios(D,val,C,marker,B,order,cache);raw,A=raw_ledger(R,g,ov);l,_,n=conditional(C,val)
        final[name].update(conditional_val_ll=l,conditional_val_examples=sum(z.c is not None for z in val),
            raw_val_gain_nats=raw,raw_val_net_nats=raw-price*math.log(2),raw_val_pays=X.certificate(A,price,T.PREC)['sign']>0,
            raw_val_event_counts=counts,raw_val_overlap=ov,val_score_s=time.perf_counter()-t)
    # Preserve learned and strongest simple actual wire, selected deployed
    # if positive; prefix/literal baselines reproducible from same script.
    artifacts={name:W.hex() for name,(C,g,W,L,p) in frozen.items() if name in {'simple','learned',winner}}
    return dict(train_tuple_sha=dig,docs=len(D),screen=screen,selected_interface=[x.hex() for x in key],
        chosen_orientation=base.o,marker=marker,merge_initial=P.initial,merge_final=len(M.rows),minimized_states=len(MM.rows),
        merge_complete=P.complete,merge_proposals=P.proposals,merge_exact_checks=P.exact_checks,merges=P.merges,
        merge_s=merge_s,minimize_s=min_s,literal_fit_s=lit_s,literal_entries=len(lit.entries),
        exact_merged_replay=True,model_results=final,fit_selected=winner,artifacts_hex=artifacts,
        scope='all original raw TRAIN interfaces; new pair hash split after full TRAIN preflight; no verified arithmetic filter, no TEST, no heldout tuning; whole raw base frozen previously on TRAIN, so conditional tuple split not external untouched',
        wall_s=time.perf_counter()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
