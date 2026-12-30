"""Train native raw-value→arbitrary byte-continuation decoder for a frozen causal
parser/write/read structure. No labels, entity annotations or enumeration of strings.
Objective here: minimize total dataset codelength + complete compact JSON head
codelength, NOT a general substitute for downstream accuracy/latency. The independent
groups' optimal edits also form the menus for a separately specified global byte budget.
"""
import json,math
from raw_relations import RawRelations
from raw_synthesis import segments,gaingrid,logprobs
def wire(head):
    return json.dumps(head,separators=(',',':'),sort_keys=True,ensure_ascii=True).encode()
def uvar(n):
    out=bytearray()
    while n>=128:out.append(128|(n&127));n>>=7
    out.append(n);return bytes(out)
def packkey(v):
    if v is None:return b'\x00'
    if isinstance(v,tuple):return b'\x01'+uvar(v[1])
    return b'\x02'+uvar(len(v))+v
def entry(k,y):return packkey(k)+uvar(len(y))+y
def records(docs,bgs,cfg,dws):
    groups={}
    for doc,bg,w in zip(docs,bgs,dws):
        if not w:continue
        m=RawRelations(cfg);s=m.initial();ctx=()
        for lo,hi,closed in segments(doc,m.delims):
            r,h,start,t=s;assert lo==t==start
            v=m._eval(m.read,h,r)
            if v is None:k=None
            elif v<0:k=('t',-v-1)
            else:
                a,b=m.C.reps[v];k=bytes(m.C.raw[a:b])
            groups.setdefault(k,[]).append((doc[lo:hi],bg[lo:hi],w))
            for x in doc[lo:hi]:s=m.transitions(s,x,ctx)[0][0]
    return groups
def fit_one_readout(docs,bgs,op,denominator,*,doc_weights=None):
    D=denominator;docs=[bytes(d) for d in docs];bgs=list(bgs)
    if not isinstance(D,int) or D<2 or len(docs)!=len(bgs):raise ValueError("bad grid or data")
    if any(len(x)!=len(p) or any(not(0<q<=1) for q in p) for x,p in zip(docs,bgs)):raise ValueError("bad probability")
    w=[1.]*len(docs) if doc_weights is None else list(doc_weights)
    if len(w)!=len(docs) or any(i<0 or not math.isfinite(i) for i in w):raise ValueError("bad weight")
    if 'decoder_blob_hex' in op:raise ValueError("provide only the native structural operator")
    groups=records(docs,bgs,op,w);COST=8*math.log(2) # literal JSON-byte codelength, nat units
    grid=list(range(1,D));mass0=[0.]*(D-1);off={'denominator':D,'weight':0,'off':True}
    # totals for fixed fallback mode and gate probability, plus sparse chosen override bytes.
    G=[[0.]*(D-1) for _ in range(2)]; E=[[[] for _ in grid] for _ in range(2)];N=0
    for v,rr in groups.items():
        # Nodes represent all observed prefixes of prospective continuations; a node's child holds
        # positive gains for rows sharing that next byte, truncated rows incur no continuation cost.
        child=[{}];more=[0.];vis=[0.];good=[[0.]*(D-1)]
        literal=[0.]*(D-1)
        for block,q,dw in rr:
            if isinstance(v,bytes) and v:
                for j,g in enumerate(gaingrid(block,v,q,D)):literal[j]+=dw*g
            z=0
            for i,b in enumerate(block):
                more[z]+=dw;k=child[z].get(b)
                if k is None:
                    k=len(child);child[z][b]=k;child.append({});more.append(0.);vis.append(0.);good.append([0.]*(D-1))
                z=k;vis[z]+=dw
                for j,u in enumerate(grid):good[z][j]+=dw*math.log1p((u/D)*(1/q[i]-1))
        best=[(-math.inf,None,0.) for _ in grid];stack=[(0,b'',mass0)];N+=len(child)
        while stack:
            i,pref,gain=stack.pop()
            # Hex payload represents each actual binary entry byte by exactly two ASCII bytes.
            price=COST*2*len(entry(v,pref))
            for j,raw in enumerate(gain):
                if raw-price>best[j][0]:best[j]=(raw-price,pref,raw)
            for b,c in child[i].items():
                g=[gain[j]+good[c][j]+(more[i]-vis[c])*math.log1p(-u/D) for j,u in enumerate(grid)]
                stack.append((c,pref+bytes([b]),g))
        for f in range(2):
            for j in range(D-1):
                fallback=literal[j] if f else 0.;p,y,raw=best[j]
                if p>fallback:
                    E[f][j].append(entry(v,y));G[f][j]+=raw
                else:G[f][j]+=fallback
    # Header and network structure costs are counted once in the actual shipping JSON.
    # Explicit no-table alternatives avoid paying a fixed header when it is not worth installing.
    baseline_cost=len(wire(off));best=0.;winner=off;best_raw=0.;summary=[]
    for f in range(2):
        for j,k in enumerate(grid):
            if E[f][j]:
                blob=bytes([f])+b''.join(sorted(E[f][j]))
                cfg=dict(op,decoder_blob_hex=blob.hex());cc={'denominator':D,'weight':k,'off':False,'op':cfg}
            else:
                if not f: continue
                cc={'denominator':D,'weight':k,'off':False,'op':op}
            raw=G[f][j];objective=raw-COST*(len(wire(cc))-baseline_cost)
            summary.append((f,k,len(E[f][j]),len(wire(cc)),raw,objective))
            if objective>best:best=objective;winner=cc;best_raw=raw
    for k in grid:
        cc={'denominator':D,'weight':k,'off':False,'op':op}
        gain=0.
        # Direct replay unconditioned literal-copy with no header, regardless of profitable
        # individual overrides, to account for the new fixed header charge.
        for d,q,weight in zip(docs,bgs,w):
            if weight:gain+=weight*(math.fsum(logprobs(cc,d,q))-math.fsum(map(math.log,q)))
        obj=gain-COST*(len(wire(cc))-baseline_cost)
        summary.append((1,k,0,len(wire(cc)),gain,obj))
        if obj>best:best=obj;winner=cc;best_raw=gain
    return winner,dict(groups=len(groups),trie_nodes=N,train_gain_nats=best_raw,two_part_net_nats=best,
                       head_bytes=len(wire(winner)),off_bytes=baseline_cost,fixed_front_menu=summary)
