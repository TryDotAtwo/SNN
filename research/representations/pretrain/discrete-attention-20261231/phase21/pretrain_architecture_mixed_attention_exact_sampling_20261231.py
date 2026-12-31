"""Exact native source lottery. CLI compiles with prior frozen FWA1/CHT1 codecs; never reads test data."""
import random,time,hashlib,base64,json,resource
from collections import Counter
from fractions import Fraction as Fr
import numpy as np
def small(h,capacities,weights):
    # minimum weighted amount with given one column margin h and row capacities n_i
    s=0
    for w,n in sorted(zip(weights,capacities)):
        v=min(h,n);s+=v*w;h-=v
        if not h:return s
    assert h==0
    return s
def va_exp(n):
    # E encoded length of a zero-based uniform integer in [0,n). Dyadic varuint ABI.
    lo=0;e=1;tot=0
    while lo<n:
        hi=min(n,1<<(7*e));tot+=(hi-lo)*e;lo=hi;e+=1
    return Fr(tot,n)
def cdraw(wei,rand):
    x=rand.randrange(int(sum(wei)))
    for i,n in enumerate(wei):
        x-=int(n)
        if x<0:return i
    raise AssertionError('nonpositive distribution')
def sample_exp(raw,fw,tw,rollout=False,P=4096):
    import bisect
    bh=Model(fw);ref=TreeLM(Model(fw),bytes.fromhex(tw)) if rollout else None;E,V,_,_,gate=decode_cht(tw);M=np.int64(1)<<E
    seed=int.from_bytes(hashlib.sha256(fw+bytes.fromhex(tw)+hashlib.sha256(raw).digest()).digest()[:8],'big');rr=random.Random(seed)
    history=hashlib.sha256();stats=Counter();sums={k:[] for k in ['one','opt','whole_old','rowbytes','keyticketbytes','old_only_rowbytes']};sections=[];old_sizes=[];decode_wall=0.;prep_wall=0.;memo_volume=0
    emissions=[[1+256*i for i in row] for row in bh.e]
    spell=[{v:([j for j in range(256) if V[j]==v], [mass[j] for j in range(256) if V[j]==v]) for v in set(V)} for mass in emissions] if rollout else None
    for s in range(0,len(raw),P):
        pp=time.perf_counter();bl=raw[s:s+P];bh.reset();q=256;oldH=np.zeros((257,256),dtype=np.int64)
        if ref:ref.reset()
        for x in bl[:P//2]:
            oldH[q,V[x]]+=1;bh.observe(x);q=x
            if ref:ref.observe(x)
        old=oldH.sum(axis=0);cnt=oldH.sum(axis=1);live=np.flatnonzero(cnt).tolist();vc=np.flatnonzero(old).tolist();nl=int(cnt.sum());cap=cnt[live].tolist()
        bank={k:vari(k)+hrow(oldH[k]) for k in live}
        rowwire={k:len(vari(k))+len(bank[k]) for k in live}
        rswire={k:float(len(vari(k))+va_exp(int(cnt[k]))+1) for k in live}
        # Only (key,value) marginals are local. Names of positive keys implicit in encoded n_i.
        old_sizes.append((4+1+len(hrow(old))+len(vari(len(live)))+sum(len(vari(k))+len(vari(int(cnt[k]))) for k in live),sum(map(len,bank.values()))))
        table={}
        for j in range(257):
            ww=M[j,live].tolist();m=min(ww);D=sum(a*b for a,b in zip(ww,cap))
            available=sum(b for a,b in zip(ww,cap) if a==m);loose=m*nl
            if int(old.max())<=available:strong=loose
            else:strong=sum(small(int(old[v]),cap,ww) for v in vc)
            exception=[(k,(int(M[j,k])-m)*int(cnt[k])) for k in live if M[j,k]!=m]
            avgbytes=sum(z*rowwire[k] for k,z in exception);rsb=sum(z*rswire[k] for k,z in exception)
            oldbytes=sum(int(M[j,k])*int(cnt[k])*rowwire[k] for k in live)
            table[j]=(m,D,strong,exception,avgbytes,rsb,oldbytes)
        direct_old=M@oldH
        newG=np.zeros(256,dtype=np.int64);newH=np.zeros((257,256),dtype=np.int64);ex=[[(int(k),int(M[j,k])-1) for k in np.flatnonzero(M[j]!=1)] for j in range(257)]
        cached=set();sect=Counter();prep_wall+=time.perf_counter()-pp;wall=time.perf_counter()
        for real_obs in bl[P//2:]:
            mass=newG.copy()
            for k,mul in ex[q]:mass+=mul*newH[k]
            dn=int(mass.sum());m,do,strong,exception,wb,rsb,oldbytes=table[q];dt=dn+do;den=256*dt;rem=do-m*nl
            sums['one'].append(gate*rem/den);sums['opt'].append(gate*(do-strong)/den);sums['whole_old'].append(gate*do/den)
            sums['rowbytes'].append(gate*wb/den);sums['keyticketbytes'].append(gate*rsb/den);sums['old_only_rowbytes'].append(gate*oldbytes/den)
            sect['sites']+=1;sect['sharp_sites']+=int(strong==m*nl)
            if rollout:
                if rr.randrange(256)>=gate:
                    x=bh.draw(rr);sect['background_draws']+=1
                else:
                    t=rr.randrange(dt)
                    if t<dn:
                        cl=cdraw(mass,rr);sect['exact_new_draws']+=1
                    elif t<dn+m*nl:
                        cl=cdraw(old,rr);sect['old_local_draws']+=1
                    else:
                        ticket=t-dn-m*nl
                        for k,n in exception:
                            if ticket<n:break
                            ticket-=n
                        else:raise AssertionError('invalid exception')
                        # Use an independently decoded old row, not the raw prefix, for this realization.
                        it=iter(bank[k])
                        def uv():
                            x=u=0
                            while True:
                                v=next(it);x|=(v&127)<<u
                                if v<128:return x
                                u+=7
                        assert uv()==k;labels=[];ww=[]
                        for _ in range(uv()):labels.append(next(it));ww.append(uv())
                        cl=labels[cdraw(ww,rr)];cached.add(k);sect['old_remote_draws']+=1;sect['actual_row_bytes_nomemo']+=rowwire[k]
                    y,w=spell[bh.state][cl];x=y[cdraw(w,rr)]
                # Indep causal full CHT1 reference per actual sampled coordinate, all group sum exact by construction.
                num,den_ref=ref.raw(x);grp=V[x];b=emissions[bh.state];gg=sum(spell[bh.state][grp][1]);dnum=(256-gate)*b[x]*dt*gg+gate*65536*b[x]*int(mass[grp]+direct_old[q,grp])
                assert num*(256*65536*dt*gg)==den_ref*dnum;ref.observe(x);history.update(bytes([x]))
            else:x=real_obs
            newH[q,V[x]]+=1;newG[V[x]]+=1;bh.observe(x);q=x
        decode_wall+=time.perf_counter()-wall;stats.update(sect);sections.append(dict(sect));memo_volume+=sum(rowwire[k] for k in cached)
    return dict(mode='autoregressive single reproducible trajectory; no text returned' if rollout else 'original forced TRAIN data; conditional expectations only',sites=stats['sites'],raw_sha=hashlib.sha256(raw).hexdigest(),
        rollout_hash=history.hexdigest() if rollout else None,rollout_seed=str(seed) if rollout else None,stats=dict(stats),
        expected_remote_calls_native=sum(sums['one']),expected_remote_calls_optimal_summary=sum(sums['opt']),expected_remote_if_read_each_selected_old_row=sum(sums['whole_old']),
        expected_request_reply_bytes_encoded_row_nomemo=sum(sums['rowbytes']),expected_request_reply_bytes_remote_native_draw=sum(sums['keyticketbytes']),
        expected_row_bytes_if_sampling_any_old_key_without_global_value_hist=sum(sums['old_only_rowbytes']),actual_row_bytes_unbounded_memo=memo_volume if rollout else None,
        full_growth_only_compared_public_ABI='no-hidden-state side channel; exact per-key n and per-value h; old immutable half, no cross-page state; no real network',
        old_local_aggregate_and_remote_wire=old_sizes,stage_decode_wall_with_audit_sec=decode_wall,prep_wall_sec=prep_wall,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
