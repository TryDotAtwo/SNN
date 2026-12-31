"""Freeze and verify actual selected OH2 FIT-only improvement. No model
selection here, no old reserve. Exact endpoints for selected change and
independent interpreter replay/predictor equality.
"""
from pathlib import Path
from collections import defaultdict
import time,math,hashlib,json,sys
import pretrain_native_record_key_basis_20261231 as K
import pretrain_native_record_key_exact_20261231 as X
import pretrain_native_record_key_fit_20261231 as F
import pretrain_native_record_key_deploy_20261231 as P

def run(path,result):
    D,W,O,g,base=F.load(path)
    assert result['all_globally_certified'] and len(result['sites'])==5
    sep,tags,old=P.unpack(W);assert P.pack(sep,tags,old)==W
    new=dict(old)
    for x in result['sites']:
        k=tuple(x['site']);p,j=old[k];s=x['selected'];S=tuple(tuple(f) for f in s['key'])
        if s['gate']:new[k]=(P.make_row(p[1],p[3],S,s['mode']),s['gate'])
        else:new.pop(k)
    Z=P.pack(sep,tags,new);assert len(Z)-len(W)==sum(x['selected']['row_bytes']-x['original']['row_bytes'] for x in result['sites'])
    change={k for k in set(old)|set(new) if old.get(k)!=new.get(k)}
    from pretrain_record_objects_offer import Offer as OldOffer
    expected={}
    for k in change:
        p,j=old[k];meta=next(s['selected'] for s in result['sites'] if tuple(s['site'])==k);T=K.compile_record(D,sep,tags,k,p[1],p[3])
        assert all(K.feature_price(f)==2 for f in T.features)
        E=T.full
        for f in meta['key']:E&=T.masks[tuple(f)]
        pred=T.predict(E,meta['mode'])
        expected[k]={(q.doc,q.start):(v,meta['gate'] if v is not None else 0) for q,v in zip(T.queries,pred)}
    fields=0;bytes_checked=0;new_changed_fields=0;max_bank=[0,0];max_keys=[0,0];max_key_bytes=[0,0];max_counter=[0,0]
    t=time.perf_counter()
    for di,d in enumerate(D):
        A=OldOffer(W);B=P.Offer(W);C=P.Offer(Z)
        for R,Q,closed in K.rows(d,sep):
            for i,(a,b,y,cl) in enumerate(Q):
                ctx=(tags.get(R[0],1) if i else 2,i)
                assert A.offer()==B.offer()
                v=C.offer();assert v is not None
                if ctx in change:
                    assert v[:2]==expected[ctx][di,a];new_changed_fields+=1
                else:assert A.offer()==v
                fields+=1
                for x in d[a:b]:
                    A.observe(x);B.observe(x);C.observe(x)
                    assert A.pending()==B.pending()
                    bytes_checked+=1
        for j,q in enumerate((B,C)):
            max_bank[j]=max(max_bank[j],len(q.bank))
            max_keys[j]=max(max_keys[j],sum(len(k[3]) for k in q.bank))
            max_key_bytes[j]=max(max_key_bytes[j],sum(sum(map(len,k[3])) for k in q.bank))
            max_counter[j]=max(max_counter[j],sum(len(v[2]) if v[2] is not None else 0 for v in q.bank.values()))
    replay_s=time.perf_counter()-t
    def plain(factory,w):
        t=time.perf_counter();n=0
        for d in D:
            o=factory(w)
            for x in d:
                if o.offer() is not None:n+=1
                o.observe(x)
        return time.perf_counter()-t,n
    times=[plain(OldOffer,W),plain(P.Offer,W),plain(P.Offer,Z)]
    A=X.Arithmetic(result['precision']);mass=defaultdict(list);holes=defaultdict(list);oh=defaultdict(int);nh=defaultdict(int);om=defaultdict(int);nm=defaultdict(int);t=time.perf_counter();oldfloat=0.;newfloat=0.
    def add(v,j,y,closed,lp):
        if v is None or not j:return 0.
        if not(v==y if closed else v.startswith(y)):return math.log1p(-j/256)
        a=math.log(j/256)-lp;b=math.log1p(-j/256);m=max(a,b);return m+math.log(math.exp(a-m)+math.exp(b-m))
    for di,d in enumerate(D):
        B=P.Offer(W);C=P.Offer(Z)
        for z,q in zip(X.events(g,d,A),g.events(d),strict=True):
            a,b,k,pre,y,cl,p=z;c,pr,Y,CLOSED,lp,_=q;assert (k,pre,y,cl)==(c,pr,Y,CLOSED)
            v,j,_=B.offer();v1,j1,_=C.offer()
            oldfloat+=add(v,j,y,cl,lp);newfloat+=add(v1,j1,y,cl,lp)
            if k in change:
                i=len(mass[k]);mass[k].append(p)
                for atom,rate,H,M in ((v,j,oh,om),(v1,j1,nh,nm)):
                    if atom is None or not rate:continue
                    if atom==y if cl else atom.startswith(y):H[k]|=1<<i
                    else:M[k]+=1
            for x in d[a:b]:B.observe(x);C.observe(x)
    cert=A.one;comparisons=[]
    for k in change:
        S=X.Score(A,mass[k]);j0=old[k][1] if k in old else 0;j1=new[k][1] if k in new else 0
        R0=S.raw(oh[k],om[k],j0);R1=S.raw(nh[k],nm[k],j1)
        r=A.div(R1,R0);cert=A.mul(cert,r)
        comparisons.append(dict(site=k,old_hits=oh[k].bit_count(),new_hits=nh[k].bit_count(),old_misses=om[k],new_misses=nm[k],
                                old_gain_dyadic=R0,new_gain_dyadic=R1,ratio_dyadic=r,raw_log_diagnostic=A.log(r)))
    net=A.shift(cert,-8*(len(Z)-len(W)));assert X.cmp(net[0],A.one[1])>0
    cert_s=time.perf_counter()-t
    return dict(fit_docs=len(D),fit_bytes=sum(map(len,D)),fields=fields,bytes_checked=bytes_checked,changed_fields=new_changed_fields,
                exact_old_interpreter_equal=True,actual_changed_predictive_frame_equal=True,changed_sites=sorted(change),
                old_wire_bytes=len(W),new_wire_bytes=len(Z),new_wire_hex=Z.hex(),new_sha=hashlib.sha256(Z).hexdigest(),
                common_base_bytes=len(base),common_base_sha=hashlib.sha256(base).hexdigest(),
                complete_old_float_gain=oldfloat,complete_new_float_gain=newfloat,
                exact_raw_ratio_dyadic=cert,exact_net_ratio_dyadic=net,raw_log_diagnostic=A.log(cert),net_log_diagnostic=A.log(net),
                exact_net_positive=True,site_certificates=comparisons,peak_logical_banks=max_bank,peak_key_components=max_keys,
                peak_repeated_key_payload_bytes=max_key_bytes,peak_modal_bins=max_counter,
                same_workload_cpu_seconds={'original_OH1':times[0][0],'generalized_OH1':times[1][0],'generalized_OH2':times[2][0]},
                plain_field_calls=[t[1] for t in times],replay_verify_seconds=replay_s,cert_seconds=cert_s,
                scope='FIT only, fixed writer/value at five existing sites; actual bytes/code exact, CPU Python reference, no transfer/GPU/full matched-quality claim')
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1]),json.load(open(sys.argv[2]))),sort_keys=True))
