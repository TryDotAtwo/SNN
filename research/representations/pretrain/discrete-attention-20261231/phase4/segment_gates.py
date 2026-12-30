"""Matched, causal sparse lookup gates for byte experts and whole-source segment experts.
All costs below are actual bytes for this declared compact incremental format;
the background and old source are shared. Selection is across listed proposals,
not a certificate for arbitrary interacting multi-row gates.
"""
import bisect,collections,math
from segment_adapter import _la,bytes_proposed,lcp_bounds
def uvar(n):
    v=[]
    while n>=128:v.append(128+n%128);n//=128
    return bytes(v+[n])
MODES=('strict','kmp','segment')
def pack(mode,o,event,den,cells):
    if not cells:return b''
    width=max(1,((257**o*(1+event)*den-1).bit_length()+7)//8)
    return bytes((1,MODES.index(mode),o,int(event),den))+uvar(len(cells))+b''.join((int(k)*den+v).to_bytes(width,'big') for k,v in sorted(cells.items()))
def unpack(data):
    if not data:return None
    version,m,o,ev,D=data[:5]
    if version!=1 or ev not in (0,1) or D<2:raise ValueError('unsupported gate wire')
    t=5;n=0;p=0
    while True:
        b=data[t];t+=1;n+=(b&127)<<p
        if b<128:break
        p+=7
    wid=max(1,((257**o*(1+ev)*D-1).bit_length()+7)//8)
    if len(data)!=t+wid*n:raise ValueError('wrong byte count')
    z=[int.from_bytes(data[i:i+wid],'big') for i in range(t,len(data),wid)]
    cells={k//D:k%D for k in z}
    if len(cells)!=n or any(not v or k>=257**o*(1+ev) for k,v in cells.items()):raise ValueError('invalid key')
    return MODES[m],o,ev,D,cells
def make_events(raw,q,ref,anchors,mode):
    prefix=[0.]
    for v in q:prefix.append(prefix[-1]-math.log(v))
    if mode=='segment':r=ref;matches=lcp_bounds(raw,r)
    else:
        x=bytes_proposed(raw,ref,anchors,mode);r=[None if y is None else bytes((y,)) for y in x]
        matches=[int(bool(v) and v[0]==b) for b,v in zip(raw,r)]
    rows=[]
    for t,v in enumerate(r):
        if v:
            end=min(len(raw),t+len(v));yes=(matches[t]==end-t)
            rows.append((t,end if yes else -1,prefix[end]-prefix[t] if yes else 0.,anchors[t]==t))
    return rows
def key(raw,t,order,event,start):
    k=0
    for j in range(t-order,t):k=257*k+(raw[j] if j>=0 else 256)
    return 2*k+int(start) if event else k
def compressed(rows):
    pos=[r[0] for r in rows]
    return [(bisect.bisect_left(pos,end) if end>=0 else -1,bonus) for t,end,bonus in rows]
def ratios(edge,weights,den):
    """Log of observed actual prefix probability ratio; rows sorted and nonempty."""
    v=[0.]*(len(edge)+1)
    for j in range(len(edge)-1,-1,-1):
        i,c=edge[j];m=weights[j]
        u=math.log1p(-m/den)+v[j+1]
        if i>=0:u=_la(u,math.log(m/den)+c+v[i])
        v[j]=u
    return v[0]
def one_row(ex,D):
    vals=[0.]*(D-1)
    for rows in ex:
        e=compressed(rows)
        for i in range(1,D):
            vals[i-1]+=ratios(e,[i]*len(e),D)
    return max(((z,i+1) for i,z in enumerate(vals)),key=lambda p:(p[0],-p[1]))
def joint(records,kvs,D):
    total=0.
    for doc in records:
        xs=[(t,end,c) for t,end,c,z in doc if z in kvs]
        if not xs:continue
        wt=[kvs[z] for _,_,_,z in doc if z in kvs]
        total+=ratios(compressed(xs),wt,D)
    return total
def fit_mode(docs,bgs,refs,starts,mode,D,budget,maxorder):
    events=[make_events(d,q,r,s,mode) for d,q,r,s in zip(docs,bgs,refs,starts)]
    best=dict(gain=0.,net=0.,wire_hex='',program_bytes=0,mode=mode,order=None,event=None,cells=0);aud=[]
    for o in range(maxorder+1):
      for ev in (False,True):
        bykey=collections.defaultdict(list);recs=[]
        for d,E in zip(docs,events):
            groups=collections.defaultdict(list);rows=[]
            for t,n,c,start in E:
                z=key(d,t,o,ev,start);groups[z].append((t,n,c));rows.append((t,n,c,z))
            for z,v in groups.items():bykey[z].append(v)
            recs.append(rows)
        rank=sorted(((g,z,m) for z,xs in bykey.items() for g,m in [one_row(xs,D)] if g>0),key=lambda z:(-z[0],z[1]))
        kv={};nsc=0;curves=[];best_1=0.
        for g,z,m in rank:
            kv[z]=m;wire=pack(mode,o,ev,D,kv);size=len(wire)
            if size>budget:break
            # Useful for preserving a candidate first row even if it alone cannot pay header.
            total=joint(recs,kv,D) if mode=='segment' else sum(x[0] for x in rank[:len(kv)])
            if len(kv)==1:best_1=total
            net=total-size*8*math.log(2);nsc+=1
            if net>best['net']:
                best=dict(gain=total,net=net,wire_hex=wire.hex(),program_bytes=size,mode=mode,order=o,event=ev,cells=len(kv))
            curves.append([size,total])
        aud.append(dict(order=o,event=ev,observed_keys=len(bykey),checked_prefixes=nsc,exact_best_single_raw=best_1,range_curve=curves))
    if best['wire_hex']:
        u=unpack(bytes.fromhex(best['wire_hex']));assert pack(*u).hex()==best['wire_hex']
    return best,aud

def logprobs(head,method,doc,bg):
    """Portable score from raw prefix, before emitting x[t]. bg[t]=Pr_B(x_t|x[:t]).
    head = {source: frozen relation head, readouts: {method: {wire_hex,...},...}}.
    Uses the coalesced exact-law online posterior, not retrospective Viterbi segmentation.
    """
    from segment_adapter import sources,Online
    data=bytes.fromhex(head['readouts'][method]['wire_hex'])
    if not data:return list(map(math.log,bg))
    mode,o,ev,D,cells=unpack(data)
    if mode!=method:raise ValueError('decoder method mismatch')
    d=bytes(doc);refs,anchors=sources(head['source']['op'],d);res=[]
    if mode!='segment':pred=bytes_proposed(d,refs,anchors,mode)
    state=Online()
    for t,x in enumerate(d):
        k=key(d,t,o,ev,anchors[t]==t);g=cells.get(k,0)/D
        if mode=='segment':q=state.observe(x,bg[t],refs[t],g)
        else:q=bg[t] if pred[t] is None else (1-g)*bg[t]+g*(pred[t]==x)
        res.append(math.log(q))
    return res
