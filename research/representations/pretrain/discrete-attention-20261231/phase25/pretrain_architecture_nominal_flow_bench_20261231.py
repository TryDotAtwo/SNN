from pretrain_architecture_positional_background_20261231 import train_bg,unroll,all_laws
from pretrain_architecture_nominal_flow_solver_20261231 import seat_row,fitrows
"""Prospectively frozen Gutenberg #74 causal raw study. No corpus text in checkpoint. Requires WBX1 helpers and integer flow solver."""
import urllib.request,hashlib,json,base64,zlib,math,time,resource,struct,sys
from collections import Counter,defaultdict
import numpy as np
def corpus74(mode):
    raw=urllib.request.urlopen('https://www.gutenberg.org/cache/epub/74/pg74.txt',timeout=60).read()
    assert len(raw)==434357 and hashlib.sha256(raw).hexdigest()=='74d77384b123a6360db9ab58463cff8b38df8525fbdc6000c81ee388e1f3cf10'
    U=4096*(len(raw)//(16*4096));i,j={'base':(2,6),'train':(6,10),'eval':(10,14)}[mode]
    return raw[i*U:j*U]
def events(raw,pagesize=4096):
    pos=[];rank=[];keys=[];doc=[];maxlive=0;total_bytes=0;peak_bytes=0
    for s in range(0,len(raw),pagesize):
        h=[];buf=bytearray();p=None;bsize=0
        for t,y in enumerate(raw[s:s+pagesize],s):
            if p is not None:w,a=p;pos.append(t);keys.append(w);rank.append(a);doc.append(s);p=None
            if y!=32:buf.append(y);continue
            if buf:
                w=bytes(buf);buf.clear()
                try:a=h.index(w)+1;h.pop(a-1)
                except ValueError:a=0;bsize+=len(w)
                h.insert(0,w);p=(w,a);maxlive=max(maxlive,len(h));peak_bytes=max(peak_bytes,bsize)
        total_bytes+=bsize
    return np.array(pos),np.array(rank),keys,np.array(doc),dict(max_live_keys=maxlive,max_raw_unique_spelling_bytes_excluding_overheads=peak_bytes,total_distinct_spelling_bytes_across_pages=total_bytes)
def lex_rows(keys,ys):
    z={}
    for w,y in zip(keys,ys):z.setdefault(w,Counter())[int(y)]+=1
    return z
def uvar(n):
    b=[]
    while n>=128:b.append((n&127)|128);n>>=7
    return bytes(b+[n])
def enc_lex(m):
    b=bytearray(b'WLC1'+uvar(len(m)))
    for w,ct in sorted(m.items()):
        b.extend(uvar(len(w))+w+uvar(len(ct)))
        for j,c in sorted(ct.items()):b.extend(bytes([j])+uvar(c))
    return bytes(b)
def lex_predict(keys,ys,ds,base,m):
    out=[np.ones_like(base) for _ in range(3)];z=None;local=None
    for k,(w,y,t,p) in enumerate(zip(keys,ys,ds,base)):
        if z!=t:z=t;local={}
        l=local.setdefault(w,Counter());s=m.get(w,{})
        for i,c in enumerate((s,l,Counter(s)+Counter(l))):
            if c:out[i][k]=(c.get(int(y),0)+len(c)*p)/(sum(c.values())+len(c))
            else:out[i][k]=p
        l[int(y)]+=1
    return out
def enc_native(g,d,q):
    if not g:return b''
    nn=len(q);dd=np.flatnonzero(d)
    b=bytearray(b'NRF1'+bytes([15,g])+uvar(nn)+uvar(len(dd)))
    for v in dd:b.extend(bytes([v,d[v]]))
    b.extend(uvar(sum(not np.array_equal(row,d) for row in q)))
    for i,row in enumerate(q):
        vw=np.flatnonzero(row!=d)
        if len(vw):b.extend(uvar(i)+uvar(len(vw)));[b.extend(bytes([v,row[v]])) for v in vw]
    return bytes(b)
def dec_native(b):
    if not b:return 0,np.zeros(256,int),np.empty((0,256),int)
    it=iter(b);assert bytes(next(it) for _ in range(4))==b'NRF1';assert next(it)==15;g=next(it)
    def v():
        x=shift=0
        while 1:
            c=next(it);x+=(c&127)<<shift
            if c<128:return x
            shift+=7
    n=v();d=np.zeros(256,int)
    for _ in range(v()):j=next(it);d[j]=next(it)
    q=np.tile(d,(n,1))
    for _ in range(v()):
        i=v()
        for _ in range(v()):j=next(it);q[i,j]=next(it)
    assert next(it,None) is None and d.sum()==15 and np.all(q.sum(1)==15)
    return g,d,q
def outprob(cp,r,y,B):
    g,d,q=dec_native(cp)
    if not g:return B
    x=np.array(d[y],float);ok=(r>=1)&(r<=len(q));x[ok]=q[r[ok]-1,y[ok]]
    return (1-g/15)*B+g/(15*15)*x
def strength(cp):
    g,d,q=dec_native(cp)
    if not g:return dict(active=False,worst_case_one_shot_key_cap=0,repeated_service_key_width=0)
    deficits=np.maximum(d-q,0).sum(0);sel=d>0
    actual=int(np.max((deficits[sel]+d[sel]-1)//d[sel]))
    return dict(active=True,gate=g,configured_rank_rows=len(q),worst_case_one_shot_key_cap=actual,expected_default_component_realized_exceptions=float(deficits.sum()/15),repeated_service_key_width=int(np.sum(np.any(q!=d,axis=1))))
def train():
    start=time.perf_counter();raw=corpus74('train');bg,meta,B=train_bg(corpus74('base'),raw,4096)
    ps,r,keys,ds,estate=events(raw);y=np.frombuffer(raw,np.uint8)[ps].astype(int);B=B[ps];n=int(r.max());ng=15;D=15
    groups=defaultdict(list)
    for j,(a,v) in enumerate(zip(r,y)):groups[int(a),int(v)].append(j)
    groups={k:B[np.asarray(d)] for k,d in groups.items()};selector={z:(0.,b'',{}) for z in ('cap0','cap1','unbounded')};unpen={z:(0.,b'',{}) for z in selector}
    menu=[];bg0=np.log(B).sum();nfull=len(raw)
    for g in range(1,15):
        I=[{} for i in range(n)];pooled={}
        for (a,v),b in groups.items():
            u=((15-g)*15/g)*b;w=np.log1p(1./(u[:,None]+np.arange(D)[None,:])).sum(axis=0)
            if a:I[a-1][v]=w
            if v not in pooled:pooled[v]=w.copy()
            else:pooled[v]+=w
        d=seat_row(pooled,D,np.zeros(256,int))
        for key,K in [('cap0',0),('cap1',1),('unbounded',n)]:
            q,info=fitrows(I,d,K);cp=enc_native(g,d,q);yy=outprob(cp,r,y,B);ll=float(np.log(yy).sum()-bg0);net=ll-len(cp)*8*math.log(2)
            model=dict(train_raw_gain_vs_bg_nats=ll,component_wire_bytes=len(cp),net_train_nats=net,**info,**strength(cp))
            menu.append(dict(k=key,**model))
            if net>selector[key][0]:selector[key]=(net,cp,model)
            if ll>unpen[key][0]:unpen[key]=(ll,cp,model)
    # Save actual selected components and any positive diagnostic; no tuned EVAL path.
    winner={k:base64.b64encode(cp).decode() for k,(_,cp,_) in selector.items()};diag={k:base64.b64encode(cp).decode() for k,(_,cp,_) in unpen.items()}
    data=dict(schema='NRF1 complete, exact prior WBX1 required',wb_zlib_base64=base64.b64encode(zlib.compress(bg,9)).decode(),wb_sha256=hashlib.sha256(bg).hexdigest(),selected=winner,unpen=diag)
    result=dict(preregistered=True,train_sha256=hashlib.sha256(raw).hexdigest(),nbytes=len(raw),eligible=len(ps),observed_old_queries=int(sum(r>0)),recency_rows=n,background=meta,wb_zlib_wire=len(zlib.compress(bg,9)),live_chart=estate,
       selected={k:(z[2] if z[1] else dict(active=False,net_train_nats=0)) for k,z in selector.items()},unpen={k:z[2] for k,z in unpen.items()},menu=menu,physical_cost_note='full retained spellings and recency chart shared at compile; stronger WB host and conditional source never claimed 1-register whole LM',cpu_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return data,result
def evaluate(chk):
    st=time.perf_counter();raw=corpus74('eval');tr=corpus74('train');bg=zlib.decompress(base64.b64decode(chk['wb_zlib_base64']));assert hashlib.sha256(bg).hexdigest()==chk['wb_sha256']
    tab,D,t=unroll(bg);ps0,pa0=all_laws(raw,tab,D,4096);B=ps0[:,D]*(1-t/256)+pa0[:,D]*t/256
    p,r,keys,ds,estate=events(raw);y=np.frombuffer(raw,np.uint8)[p].astype(int);b=B[p];oldlog=float(np.log(B).sum());results={}
    def met(v):
        dl=float(np.log(v).sum()-np.log(b).sum());return dict(full_bpb=-(oldlog+dl)/len(raw)/math.log(2),eligible_bpb=-float(np.log(v).mean())/math.log(2),gain_over_same_WB_nats=dl)
    results['WB']=met(b)
    for side in ('selected','unpen'):
        for nm,ser in chk[side].items():
            h=base64.b64decode(ser);results[side+':'+nm]=dict(**met(outprob(h,r,y,b)),component_wire=len(h),**strength(h))
    pt,rt,kt,td,_=events(tr);yt=np.frombuffer(tr,np.uint8)[pt];lm=lex_rows(kt,yt);v=lex_predict(keys,y,ds,b,lm);lw=enc_lex(lm)
    for j,nm in enumerate(('static_literal_WB','online_literal_WB','static_plus_online_literal_WB')):results[nm]=dict(**met(v[j]),extra_trained_wire_deflate=0 if j==1 else len(zlib.compress(lw,9)))
    return dict(eval_sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),eligible=len(p),old_queries=int(sum(r>0)),live_chart=estate,results=results,runtime_cpu_wall_sec=time.perf_counter()-st)

def load_frozen(path):
    from pathlib import Path
    p=Path(path);c=json.loads(p.read_text())
    if 'wb_zlib_base64' not in c:c['wb_zlib_base64']=''.join(p.with_name(name).read_text().strip() for name in c['wb_part_names'])
    assert hashlib.sha256(zlib.decompress(base64.b64decode(c['wb_zlib_base64']))).hexdigest()==c['wb_sha256']
    return c
if __name__=='__main__':
    from pathlib import Path
    import argparse
    a=argparse.ArgumentParser();a.add_argument('mode',choices=('train','eval'));a.add_argument('--output');a.add_argument('--frozen',default=Path(__file__).with_name('pretrain_architecture_nominal_flow_frozen_20261231.json'));opt=a.parse_args()
    if opt.mode=='train':
        c,r=train()
        if opt.output:Path(opt.output).write_text(json.dumps(c,separators=(',',':')))
        print(json.dumps(r,indent=2))
    else:print(json.dumps(evaluate(load_frozen(opt.frozen)),indent=2))
