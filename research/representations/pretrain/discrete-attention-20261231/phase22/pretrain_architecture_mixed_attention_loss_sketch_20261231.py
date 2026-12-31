"""Shared-archive compiler for all legal one-coordinate gate/self/sibling edits of frozen one-pair CHT1. Never reads an evaluation split."""
import math, time, hashlib, json, base64, resource
from collections import Counter,defaultdict
import zlib
import numpy as np

def forest_select(rows,cols,O):
    # Kernels of fixed-margin bipartite edge tables are graph cycle flows.
    O=set(O);p={i:i for i in range(len(rows)+len(cols))}
    R={u:i for i,u in enumerate(rows)};C={u:len(rows)+i for i,u in enumerate(cols)}
    def root(u):
        while p[u]!=u:p[u]=p[p[u]];u=p[u]
        return u
    def unite(a,b):
        a,b=root(a),root(b)
        if a==b:return False
        p[a]=b;return True
    for i in rows:
        for j in cols:
            if (i,j) not in O:unite(R[i],C[j])
    sets={u:root(u) for u in p};cc=len(set(sets.values()))
    omitted=[]
    for i,j in sorted(O):
        if unite(R[i],C[j]):omitted.append((i,j))
    assert len(omitted)==cc-1
    return O-set(omitted),omitted,({i:sets[R[i]] for i in rows},{j:sets[C[j]] for j in cols}),cc

def recover(n,h,X,missing,components):
    A,B=components;f=Counter()
    for i,c in A.items():f[c]+=int(n[i])
    for j,c in B.items():f[c]-=int(h[j])
    for (i,j),v in X.items():f[A[i]]-=v;f[B[j]]+=v
    adj=defaultdict(set)
    for i,j in missing:adj[A[i]].add((i,j));adj[B[j]].add((i,j))
    q=[i for i,e in adj.items() if len(e)==1];X=dict(X)
    while q:
        c=q.pop()
        if len(adj[c])!=1:continue
        i,j=adj[c].pop();a,b=A[i],B[j];d=b if c==a else a;x=f[c] if c==a else -f[c]
        assert x>=0;X[i,j]=x;f[a]-=x;f[b]+=x;adj[d].remove((i,j))
        if len(adj[d])==1:q.append(d)
    assert all(v==0 for v in f.values()) and not any(adj.values());return X
def vbytes(u):
    o=bytearray()
    while u>=128:o.append((u&127)|128);u>>=7
    o.append(u);return bytes(o)
def uv(it):
    v=i=0
    while True:
        x=next(it);v|=(x&127)<<i
        if x<128:return v
        i+=7
def abimap(vals):
    # Common protocol knows possible column labels 0..255. Choose smaller list or dense label bitmap.
    vals=sorted(set(vals));a=b'l'+vbytes(len(vals))+bytes(vals);b=b'b'+sum(1<<j for j in vals).to_bytes(32,'little')
    return min((a,b),key=len)
def unmask(it):
    z=next(it)
    if z==ord('l'):return list(bytes(next(it) for _ in range(uv(it))))
    assert z==ord('b');x=int.from_bytes(bytes(next(it) for _ in range(32)),'little');return [v for v in range(256) if x>>v&1]
def wire(H,pairs,rows,cols):
    target=defaultdict(list)
    for i,j in pairs:target[i].append(j)
    ask=b'S'+vbytes(len(target))+b''.join(vbytes(i)+abimap(target[i]) for i in sorted(target))
    def req(q):
        it=iter(q);assert next(it)==ord('S');n=uv(it);out={}
        for _ in range(n):i=uv(it);out[i]=unmask(it)
        assert next(it,None) is None;return out
    server=req(ask)
    # Reply either all counts in requested order or just nonzero ones with ordinal index.
    vals=[int(H[i,j]) for i,js in server.items() for j in js];nz=[(k,v) for k,v in enumerate(vals) if v]
    dense=b'd'+b''.join(vbytes(v) for v in vals)
    sparse=b's'+vbytes(len(nz))+b''.join(vbytes(k)+vbytes(v) for k,v in nz);reply=min((dense,sparse),key=len)
    it=iter(reply);kind=next(it)
    if kind==ord('d'):rv=[uv(it) for _ in vals]
    else:
        assert kind==ord('s');rv=[0]*len(vals)
        for _ in range(uv(it)):k=uv(it);rv[k]=uv(it)
    assert next(it,None) is None and rv==vals
    Hobs=dict(zip([(i,j) for i,js in server.items() for j in js],rv))
    # Full-shard alternative: local margins specify active row/column order. For each row stream
    # length+sorted raw label+positive count, or 256-bit bitmap of support + counts. Cheaper of these.
    full=bytearray()
    for i in rows:
        js=[j for j in cols if H[i,j]]
        full+=abimap(js)+b''.join(vbytes(int(H[i,j])) for j in js)
    it=iter(full);Hfull={}
    for i in rows:
        for j in unmask(it):Hfull[i,j]=uv(it)
    assert next(it,None) is None
    assert all(Hfull.get((i,j),0)==int(H[i,j]) for i in rows for j in cols)
    # DEFLATE vs literal with charged tag; dense grids and sparse variants charged on both ends.
    def wrap(b):
        c=zlib.compress(bytes(b),9)
        pack=(b'z'+c) if len(c)<len(b) else b'v'+bytes(b)
        recon=zlib.decompress(pack[1:]) if pack[:1]==b'z' else pack[1:]
        assert recon==bytes(b);return pack
    full_dense=b'D'+b''.join(vbytes(int(H[i,j])) for i in rows for j in cols)
    fbest=min(map(wrap,[b'R'+full,full_dense]),key=len)
    qgrid=np.array([int((i,j) in pairs) for i in rows for j in cols],np.uint8)
    ask_bit=b'M'+np.packbits(qgrid).tobytes()
    assert np.array_equal(np.unpackbits(np.frombuffer(ask_bit[1:],np.uint8))[:len(qgrid)],qgrid)
    qbest=min(map(wrap,[ask,ask_bit]),key=len);abest=min(map(wrap,[reply,dense,sparse]),key=len)
    return Hobs, len(ask),len(reply),1,len(full),len(qbest),len(abest),len(fbest)

def audit(raw, fw, tw,P=4096):
    start=time.perf_counter();E,V,ids,par,g0=decode_cht(tw);B=Model(fw);assert len(par)==1
    pair=par[0];assert all(k<257 for k in pair);mate={pair[0]:pair[1],pair[1]:pair[0]};s0=int(E[0,0]);c0=int(E[pair])
    BG=np.zeros((len(B.e),256),np.int64)
    for s,row in enumerate(B.e):
        for j,v in enumerate(row):BG[s,V[j]]+=1+256*v
    reps=[(g0,s0,c0)]+[(k,s0,c0) for k in range(256) if k!=g0]+[(g0,k,c0) for k in range(-128,128) if k!=s0]+[(g0,s0,k) for k in range(-128,128) if k!=c0]
    pages=[];mat=[];checkmat=[];ranktotal=0
    for off in range(0,len(raw),P):
        page=raw[off:off+P];A=np.zeros((257,256),np.int64);B.reset();q=256
        for y in page[:P//2]:A[q,V[y]]+=1;B.observe(y);q=y
        q0=q;n=A.sum(axis=1);h=A.sum(axis=0);rows=np.flatnonzero(n).tolist();cols=np.flatnonzero(h).tolist();O=set()
        for y in page[P//2:]:
            v=int(V[y]);O.update((k,v) for k in (q,mate.get(q,-1)) if k>=0 and n[k] and h[v]);q=y
        selected,omit,comps,cc=forest_select(rows,cols,O);X,ask,ans,fask,fans,asize,bsize,fsize=wire(A,selected,rows,cols);X=recover(n,h,X,omit,comps)
        assert all(X[i,j]==A[i,j] for (i,j) in O);ranktotal+=len(selected)
        pages.append(dict(active_keys=len(rows),active_values=len(cols),ambient_continuous_df=(len(rows)-1)*(len(cols)-1),observed_demand=len(O),complement_components=cc,tight_linear_rank=len(selected),old_nonzeros=int(np.count_nonzero(A)),ask_gather=ask,reply_gather=ans,ask_full=fask,reply_full=fans,lossless_gather_request=asize,lossless_gather_response=bsize,lossless_full_request=1,lossless_full_response=fsize))
        N=np.zeros_like(A);ng=np.zeros(256,np.int64);nr=np.zeros(257,np.int64);q=q0
        for t,y in enumerate(page[P//2:]):
            v=int(V[y]);k=mate.get(q);n1=int(n[q]+nr[q]);n2=0 if k is None else int(n[k]+nr[k]);M=P//2+t
            j1=int(X.get((q,v),0)+N[q,v]);j2=0 if k is None else int(X.get((k,v),0)+N[k,v]);H=int(h[v]+ng[v]);gb=int(BG[B.state,v])
            mat.append((M-n1-n2,n1,n2,H-j1-j2,j1,j2,gb))
            # Independent full original row data; no query-directed reconstruction.
            a1=int(A[q,v]+N[q,v]);a2=0 if k is None else int(A[k,v]+N[k,v]);assert (a1,a2)==(j1,j2)
            assert min(M-n1-n2,H-j1-j2)>=0
            N[q,v]+=1;ng[v]+=1;nr[q]+=1;B.observe(y);q=y
    prep=time.perf_counter()-start;X=np.asarray(mat,dtype=np.float64).T;N,Q,S,H,J,K,G=X
    raw_gain=[];tm=time.perf_counter()
    for g,s,c in reps:
        d=(N+math.ldexp(1.,s)*Q+math.ldexp(1.,c)*S);a=(H+math.ldexp(1.,s)*J+math.ldexp(1.,c)*K)
        ratio=(1-g/256)+(g/256)*65536*(a/d)/G
        assert np.isfinite(ratio).all() and np.min(ratio)>0;raw_gain.append(float(np.log(ratio).sum()))
    tm=time.perf_counter()-tm
    ranking=sorted(range(len(raw_gain)),key=lambda i:(-raw_gain[i],reps[i]));top=ranking[0];summary=Counter()
    for d in pages:summary.update(d)
    return dict(source_sha=hashlib.sha256(raw).hexdigest(),shard=2048,observed_positions=len(mat),models=len(reps),baseline_native=reps[0],numeric_best_on_training_suffix=reps[top],numeric_best_gain_over_original_nats=raw_gain[top]-raw_gain[0],numeric_second_gap=raw_gain[top]-raw_gain[ranking[1]],numeric_selected_gain_vs_OFF=raw_gain[top],fitted_checkpoint_saved=False,rank_proof_contract='continuous fixed-margin telemetric archive, known background state and observed suffix; integer trajectories have constructive sufficiency only',sum_per_page=dict(summary),cheapest_fixed_pair_protocol_bytes=sum(min(d['ask_gather']+d['reply_gather'],d['ask_full']+d['reply_full']) for d in pages),oracle_lower_two_lossless_protocol_bytes=sum(min(d['lossless_gather_request']+d['lossless_gather_response'],1+d['lossless_full_response']) for d in pages),both_protocols_require_fixed_shared_archive_and_local_margins=True,pages=pages,planning_and_all_independent_input_comparisons_sec=prep,batched_tensor_scoring_all_766_seconds=tm,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def graph_check():
    # Closed-form algebraic control with genuinely omitted required edge counts.
    H=np.array([[3,2,0],[0,4,1],[2,0,4]],dtype=int);O={(i,j) for i in range(3) for j in range(3) if i!=j}
    sel,omit,C,cc=forest_select(range(3),range(3),O);z=recover(H.sum(1),H.sum(0),{e:int(H[e]) for e in sel},omit,C)
    assert len(sel)==4 and len(omit)==2 and cc==3 and all(z[e]==H[e] for e in O)
    return dict(rank=len(sel),observables=len(O),omitted=len(omit),complement_components=cc)

if __name__=='__main__':
    from pathlib import Path
    from pretrain_architecture_positional_source_20261231 import source
    from pretrain_architecture_mixed_attention_fwa1_codec_20261231 import Model
    from pretrain_architecture_mixed_attention_cache_bench_20261231 import decode_cht
    frozen=json.loads(Path(__file__).with_name('pretrain_architecture_mixed_attention_frozen_20261231.json').read_text())
    fw=base64.b64decode(frozen['fwa1_base64']);assert hashlib.sha256(fw).hexdigest()==frozen['fwa1_sha256']
    print(json.dumps(dict(graph_check=graph_check(),audit=audit(source('base')[0],fw,frozen['cht1_hex'])),indent=2))
