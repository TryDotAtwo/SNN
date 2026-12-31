"""Frozen trained CHT1 attention cache on Gutenberg35 BASE only; no EVAL opened and no training fit."""
import hashlib,time,struct,json
from collections import Counter, defaultdict
import numpy as np
def vari(n):
    a=bytearray()
    while n>=128:a.append(128|(n&127));n>>=7
    a.append(n);return bytes(a)
def hrow(c):
    ix=np.flatnonzero(c);return vari(len(ix))+b''.join(bytes([int(v)])+vari(int(c[v])) for v in ix)
def decode_cht(wire):
    b=bytes.fromhex(wire)
    if b[:4]!=b'CHT1':raise ValueError('not CHT1')
    idx=6
    def u():
        nonlocal idx
        n=j=0
        while True:
            v=b[idx];idx+=1;n|=(v&127)<<j
            if v<128:return n
            j+=7
    ids=[[i] for i in range(257)];par=[];W=np.eye(257,dtype=np.int64)*(b[5]-128)
    for _ in range(u()):
        l,r=u(),u();s=b[idx]-128;idx+=1
        if max(l,r)>=len(ids):raise ValueError('invalid tree')
        for i in ids[l]:
            for j in ids[r]:W[i,j]=W[j,i]=s
        par.append((l,r));ids.append(ids[l]+ids[r])
    V=np.arange(256)
    for _ in range(u()):
        tag=b[idx];idx+=1
        if tag==ord('s'):g=[u() for _ in range(u())]
        elif tag==ord('b'):
            z=int.from_bytes(b[idx:idx+33],'little');idx+=33;g=[i for i in range(256) if z>>i&1]
        else:raise ValueError('value tag')
        V[g]=min(g)
    assert idx==len(b)
    return W,V,ids,par,b[4]
def run_bench(raw,wire):
    t=time.perf_counter();E,V,ids,par,gate=decode_cht(wire)
    x=np.frombuffer(raw,'uint8').astype(int);q=np.r_[256,x[:-1]];H=np.zeros((257,256),dtype=np.int64);np.add.at(H,(q,V[x]),1)
    live=np.flatnonzero(H.sum(axis=1)).tolist();dem=H.sum(axis=1);nodes=ids+[list(range(257))]
    leafs=list(range(257));children={u for p in par for u in p};mid=[i for i in range(len(ids)) if i not in children]
    partitions={'exact':leafs,'native-tree':mid,'pooled':[len(ids)]}
    EH=(np.int64(1)<<E)@H;assert np.all(E>=0)
    maxmass=int(EH.sum(axis=1).max());assert 2*maxmass*maxmass<1<<63
    remote={k:len(vari(k)+hrow(H[k])) for k in live};results={}
    for mode,front in partitions.items():
        z0=time.perf_counter();packs=[];zs=[];F=[];maxwd=0;res=[];member=[]
        for k in front:
            cl=[i for i in nodes[k] if i in remote]
            if not cl:continue
            cm=enc_atom(E[:,cl].tolist());assert not any(cm['b']) # specific symmetric frozen operator only
            maxwd=max(maxwd,cm['width']);z=H[cl].sum(axis=0);zs.append(z);member.append(cl)
            F.append(cm);packs.append(vari(k)+hrow(z))
        bitmap=(sum(1<<k for k in live).to_bytes(33,'little') if mode=='pooled' else b'')
        serialize=b'ACB1'+bytes([list(partitions).index(mode)])+bitmap+vari(len(packs))+b''.join(packs)
        # Reconstruct live membership and all local rows using ONLY the packet, shared tree, documented dispatch ABI.
        rx=iter(serialize);assert bytes(next(rx) for _ in range(4))==b'ACB1';rtype=next(rx)
        def getvar():
            v=j=0
            while True:
                x=next(rx);v|=(x&127)<<j
                if x<128:return v
                j+=7
        known=set(range(257)) if rtype!=2 else {a for a in range(257) if (int.from_bytes(serialize[5:38],'little')>>a)&1}
        if rtype==2:
            for _ in range(33):next(rx)
        packetmembers=[];packetrows=[]
        for _ in range(getvar()):
            node=getvar();row=np.zeros(256,dtype=np.int64)
            for __ in range(getvar()):y=next(rx);row[y]=getvar()
            packetmembers.append([i for i in nodes[node] if i in known]);packetrows.append(row)
        assert list(rx)==[] and packetmembers==member and np.array_equal(packetrows,zs)
        # Current matched corpus has both live members of the nontrivial native node; decoder using full node remains valid
        # for any corpus if compiled over its declared full membership. Other sparse internal shapes need a charged mask.
        nsec=time.perf_counter()-z0
        lo=np.asarray([c['lo'] for c in F],dtype=np.int64).T;hi=np.asarray([c['hi'] for c in F],dtype=np.int64).T
        zs=np.asarray(zs);L=(np.int64(1)<<lo)@zs;U=(np.int64(1)<<hi)@zs;EL=EH.sum(axis=1);SL=L.sum(axis=1)
        tnum=np.abs(EH*SL[:,None]-L*EL[:,None]).sum(axis=1);tv=tnum/(2*EL*SL)
        b=[];bdec=[];cert=[];needed=set();needed_dec=set()
        for j in range(len(E)):
            ymax=np.argmax(L[j]);isstrict=int(L[j,ymax])>max(int(v) for i,v in enumerate(U[j]) if i!=ymax);cert.append(isstrict)
            if isstrict:assert int(EH[j,ymax])>max(int(v) for i,v in enumerate(EH[j]) if i!=ymax)
            ask={i for k,cl in enumerate(member) for i in cl if E[j,i]!=lo[j,k]}
            # Exact remote algorithm: send exact exception rows once per request and add their positive corrections.
            replay=L[j].copy()
            for k,cl in enumerate(member):
                for i in cl:
                    if i in ask:replay+=(2**int(E[j,i])-2**int(lo[j,k]))*H[i]
            assert np.array_equal(replay,EH[j])
            br=sum(remote[i] for i in ask)
            needed|=ask
            if not isstrict:needed_dec|=ask
            b.append(br);bdec.append(0 if isstrict else br)
        # Symmetric frozen graph; lower all-query error via pair logits and certified shape upper. Figures report real memory head, not full-LM NLL/argmax.
        B=maxwd;R=2**B;fc=gate/256;global_ev=(R**.5-1)/(R**.5+1)*fc
        results[mode]=dict(live_cells=len(F),local_wire=len(serialize),local_sha=hashlib.sha256(serialize).hexdigest(),global_width_bits=B,
                         theoretical_gate_scaled_tv=global_ev,actual_head_max_tv=float(max(tv)),actual_gate_scaled_upper=float(max(tv)*fc),
                         zero_TV_queries=int(np.sum(tnum==0)),robust_top1=sum(cert),total_probes=len(E),
                         fullscore_remote_row_bytes_no_memo_all_queries=sum(b),fullscore_remote_rows_bytes_once_unlimited_memo=sum(remote[i] for i in needed),
                         top1_remote_bytes_no_memo_all_queries=sum(bdec),top1_remote_bytes_once_unlimited_memo=sum(remote[i] for i in needed_dec),
                         ref_remote_reply_per_query_weighted_on_prefix_demands=float(np.dot(dem,b)/dem.sum()),
                         snapshot_seconds=nsec)
    # Test exact gauge and bounded-precision fallback on analytic separable age head. Not a corpus result.
    sep=[[0,-2,-5],[1,-1,-4]]
    s=enc_atom(sep);p=enc_atom(sep,exp_budget=3);assert s['width']==0 and s['b']==[5,3,0] and p['width']==2
    return dict(frozen_cht_wire=wire,mix_gate=gate,raw_sha=hashlib.sha256(raw).hexdigest(),snapshot_records=len(x),source_live_keys=len(live),
       hidden_output_groups=int(len(set(V))),raw_wire=len(raw),exact_remote_rowbank=sum(remote.values()),results=results,
       analytic_gauge={'unbounded':s,'spread3':p},bench_wall_seconds=time.perf_counter()-t)
