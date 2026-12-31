"""Exact optional-exception-row serving selector for a native low-rank base plus sparse corrections; no new model fit."""
from fractions import Fraction
import math,time
def dp_rows(row_bytes,reuse,B):
    # All weights/uses actual nonnegative integer; no global solver/continuous marginal claims.
    # At capacity B maximize payload bytes saved for independent no-memo fetch by row. TP and request framing optional explicit extra price.
    from array import array
    items=list(row_bytes);cap=max(0,min(B,sum(row_bytes.values())));score=[0]*(cap+1);back=[0]*(cap+1)
    for i,k in enumerate(items):
        c=row_bytes[k];v=reuse.get(k,0)
        for b in range(cap,c-1,-1):
            f=score[b-c]+v
            if f>score[b]:score[b]=f;back[b]=back[b-c]|(1<<i)
    j=min(j for j in range(cap+1) if score[j]==score[cap])
    return [k for i,k in enumerate(items) if back[j]>>i&1],score[j]
def inspect_plan(raw,wire,prior=None,actual=None):
    start_clock=time.perf_counter()
    # Every decision using 'snapshot' demand is conditional/exploratory, never a claim of predicted remote traffic.
    E,V,ids,par,g=decode_cht(wire);x=np.frombuffer(raw,'uint8').astype(int);q=np.r_[256,x[:-1]]
    H=np.zeros((257,256),dtype=np.int64);np.add.at(H,(q,V[x]),1);occ=H.sum(axis=1);live=np.flatnonzero(occ).tolist()
    # Exact global G and sparse correction rows. Existence bitmap must be transported if serving probe skips misses.
    G=H.sum(axis=0);remote={k:vari(k)+hrow(H[k]) for k in live};rb={k:len(v) for k,v in remote.items()}
    eachreq={k:len(vari(k)) for k in live}
    # Route step requests paid as one independent keyID per missing row; response charge includes its framed id+counts.
    rneed=[[k for k in live if E[j,k]!=0] for j in range(257)];D=[int(v) for v in (occ if prior is None else prior)]
    assert len(D)==257 and all(i>=0 for i in D)
    Obs=D if actual is None else [int(x) for x in actual]
    assert len(Obs)==257 and all(i>=0 for i in Obs)
    use={k:sum(D[j] for j,req in enumerate(rneed) if k in req) for k in live}
    benefit={k:(rb[k]+eachreq[k])*use[k] for k in live};no=sum(benefit.values())
    demand_sup='fixed prefix histogram' if prior is None else 'declared counterfactual query counts'
    # Fixed 33B active bitmap, per-mode ABI, exact global histogram, occupancy of selected local rows implicit in row list.
    fixed=4+1+33+len(hrow(G))+1 # # of retained rows <128 on this snapshot; used limits verified in actual packet
    wire_exact=6+sum(rb.values()); cp=b'XRC1'; data={}
    # Input-derived capacities: entire raw pool packet; prior distributed native-tree packet; full exact packet.
    co=run_bench(raw,wire)['results']
    for key,cap in [('min_current_global',fixed),('native_hierarchy_bytes',co['native-tree']['local_wire']),('full_exact_bytes',wire_exact)]:
        local,save=dp_rows(rb,benefit,cap-fixed);keep=set(local)
        actualpacket=cp+b'\x00'+sum(1<<k for k in live).to_bytes(33,'little')+hrow(G)+vari(len(local))+b''.join(remote[k] for k in sorted(local))
        assert len(actualpacket)<=cap and len(vari(len(local)))==1
        check=0;peak=0;ncall=0;memo=set();requested=set();perprobe=[]
        # Independently decode emitted local packet. Remote returns same row coding.
        def unpack_row(it,with_id=True):
            def uv():
                n=s=0
                while True:
                    v=next(it);n|=(v&127)<<s
                    if v<128:return n
                    s+=7
            k=uv() if with_id else None;row=np.zeros(256,dtype=np.int64)
            for _ in range(uv()):y=next(it);row[y]=uv()
            return k,row
        rd=iter(actualpacket);assert bytes(next(rd) for _ in range(5))==cp+b'\x00'
        got_live=int.from_bytes(bytes(next(rd) for _ in range(33)),'little')
        assert {i for i in range(257) if (got_live>>i)&1}==set(live)
        g_local=unpack_row(rd,False)[1];lk=dict(unpack_row(rd) for _ in range(next(rd)))
        assert next(rd,None) is None and np.array_equal(g_local,G) and set(lk)==keep
        remote_dec={}
        def retrieve(k):
            # Decode memo here is for deterministic offline testing only; bandwidth scenarios charged independently.
            if k not in remote_dec:
                kk,val=unpack_row(iter(remote[k]));assert kk==k;remote_dec[k]=val
            return remote_dec[k]
        for j,xneed in enumerate(rneed):
            miss=set(xneed)-keep;vol=sum(rb[k]+eachreq[k] for k in miss)
            perprobe.append(vol);check+=D[j]*vol;peak=max(peak,vol);ncall+=D[j]*int(bool(miss))
            if D[j]:memo|=miss
            requested|=miss
            got=g_local.copy()
            for k in xneed:got+=(2**int(E[j,k])-1)*(lk[k] if k in lk else retrieve(k))
            assert np.array_equal(got,(np.int64(1)<<E[j])@H)
        assert check==no-save
        # Full exact representation is also an actual candidate, avoids duplicated G; select separately at its actual cap.
        if cap>=wire_exact and check>0:bes='local exact sparse archive';residual=0
        else:bes='global + local exception packets';residual=check
        # Dispatch among other honest modes also. In this learned CHT only one nontrivial sibling cluster.
        # Generic exact correction = per-cell excess over min weight, on active keys only (bitmap where needed).
        other=[]
        for name,front in [('native-tree',[i for i in range(len(ids)) if i not in {a for pair in par for a in pair}]),('exact',list(range(257)))]:
            if co[name]['local_wire']>cap:continue
            doms=[[k for k in ids[nd] if k in remote] for nd in front]
            per=[sum(rb[k]+eachreq[k] for cc in doms if cc for k in cc if E[j,k]>min(int(E[j,i]) for i in cc)) for j in range(257)]
            other.append((sum(D[j]*p for j,p in enumerate(per)),name,per))
        options=[(check,'selected exception rows',perprobe)]+other
        _,choice,cper=min(options,key=lambda o:(o[0],o[1]))
        data[key]=dict(choice_on_declared_workload=choice,chosen_predicted_bytes=sum(D[j]*p for j,p in enumerate(cper)),
           independent_later_query_count=sum(Obs),chosen_later_operating_bytes=sum(Obs[j]*p for j,p in enumerate(cper)),
           chosen_later_misses=sum(Obs[j] for j,p in enumerate(cper) if p),
           other_admissible_later={n:sum(Obs[j]*p for j,p in enumerate(pp)) for _,n,pp in options},
           cap=cap,partial_wire=len(actualpacket),rows_cached=len(local),no_memo_operating_bytes=check,
            miss_queries=ncall,worst_single_probe_bytes=peak,if_unbounded_additional_memo_initial_acquisition_bytes=sum(rb[k]+eachreq[k] for k in memo),
            residual_including_alternative_exact_local_wire=residual,selected_execution=bes)
    return dict(frozen_wire=wire,demand_source=demand_sup,queries_count=sum(D),archive_remote_bytes=sum(rb.values()),
        global_fixed_local_bytes=fixed,exact_local_bytes=wire_exact,learned_fill_gross_cost_unit='declared key request bytes + encoded row response bytes; no RPC latency, billing or training-speed claim',setup_and_allprobe_checks_seconds=time.perf_counter()-start_clock,rows=data)
