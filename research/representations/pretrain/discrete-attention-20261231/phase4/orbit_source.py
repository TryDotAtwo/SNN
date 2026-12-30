"""Complete deterministic name-equivariant window readout, plus optional actual OLD source.
Scope: frozen raw mask, k recent completed spans, per-orbit 1-source selection, per-orbit gate,
proper strict-prefix realization; no opaque atom content inspected in the selector.
"""
import math,itertools
from collections import defaultdict
from retriever_compiler import derive,compiled_sources
def patterns(k):
    yield ()
    def main(s,n):
        if s:yield s
        if len(s)<k:
            for i in range(n+1):yield from main(s+(i,),max(n,i+1))
    for v in main((),0):
        if v:yield v
def partition(h):
    m={};a=[]
    for v in h:
        if v not in m:m[v]=len(m)
        a.append(m[v])
    return tuple(a)
def chunks(d,ds):
    st=0
    for i,b in enumerate(d):
        if b in ds:
            yield st,i+1,d[st:i]
            st=i+1
    if st<len(d):yield st,len(d),None
def gain(z,v,q,D):
    i=0
    while i<min(len(z),len(v)) and z[i]==v[i]:i+=1
    wrong=i<min(len(z),len(v))
    return [math.fsum(math.log1p(g/D*(1/p-1)) for p in q[:i])+
            math.log1p(-g/D)*int(wrong) for g in range(1,D)]
def width(a):
    return 1+a[1] if a[0]=='h' else 0 if a[0]=='t' else max(width(a[1]),width(a[2]))
def uvar(v):
    b=bytearray()
    while v>=128:b.append(128+v%128);v//=128
    b.append(v);return bytes(b)
def pack(mask,k,D,table,ref):
    import json
    m=bytes(sorted(set(mask)))
    # Compact dense table: each orbit pays same number of bits whether it selects or abstains.
    # zero = OFF, else 1+(choice*(D-1)+rate-1). choice is first-occurrence class or external k.
    if ref is None:ext=b''
    elif ref.get('kind')=='lag':ext=b'\1'+uvar(ref['guard'])+uvar(ref['lag'])
    elif ref.get('kind')=='unary':ext=b'\2'+uvar(ref['key_lag'])+uvar(ref['payload_lag'])+uvar(ref['read_lag'])
    else:ext=b'\3'+json.dumps({key:v for key,v in ref.items() if key!='delimiters'},sort_keys=True,separators=(',',':')).encode()
    choices=k+int(ref is not None);bits=(choices*(D-1)).bit_length();z=0;nb=0
    for pat in patterns(k):
        idx,j=table.get(pat,(0,0));y=0 if j==0 else 1+idx*(D-1)+j-1
        z=(z<<bits)|y;nb+=bits
    return bytes([2])+uvar(k)+uvar(D)+uvar(len(m))+m+uvar(len(ext))+ext+z.to_bytes((nb+7)//8,'big')
def unpack(wire):
    import json
    data=bytes.fromhex(wire) if isinstance(wire,str) else bytes(wire);i=1
    if data[:1] not in (b'\1',b'\2'):raise ValueError('bad version')
    def rd():
        nonlocal i
        v=n=0
        while True:
            c=data[i];i+=1;v+=(c&127)<<n
            if c<128:return v
            n+=7
    k,D=rd(),rd();nm=rd();mask=tuple(data[i:i+nm]);i+=nm;ne=rd()
    end=i+ne
    if not ne:ref=None
    elif data[0]==1:ref=json.loads(data[i:end]);i=end
    else:
        tag=data[i];i+=1
        if tag==1:ref=dict(kind='lag',guard=rd(),lag=rd())
        elif tag==2:ref=dict(kind='unary',key_lag=rd(),payload_lag=rd(),read_lag=rd())
        elif tag==3:ref=json.loads(data[i:end]);i=end
        else:raise ValueError('bad source tag')
        ref['delimiters']=list(mask)
    if i!=end:raise ValueError('bad source payload')
    ps=list(patterns(k));t={}
    b=((k+int(ref is not None))*(D-1)).bit_length();z=int.from_bytes(data[i:],'big')
    if len(data)-i!=(len(ps)*b+7)//8:raise ValueError('bad table size')
    for pat in reversed(ps):
        code=z&((1<<b)-1);z>>=b
        if code:v,j=divmod(code-1,D-1);t[pat]=(v,1+j)
    if z:raise ValueError('padding')
    return mask,k,D,t,ref
def fit(docs,bgs,old,D):
    op=old['op'];k=max([width(op['read'])]+[width(a) for w in op['writes'] for a in w]);ps=list(patterns(k))
    cells=defaultdict(dict);novel=hits=steps=0;ds=frozenset(op['delimiters'])
    for d,q in zip(docs,bgs):
        refs,starts=compiled_sources(op,d);hist=[]
        for lo,hi,closed in chunks(d,ds):
            pat=partition(hist);vals=list(dict.fromkeys(hist));opts=list(enumerate(vals));r=refs[lo];steps+=1
            if r is not None:
                opts.append((k,r));novel+=r not in vals;hits+=1
            cache={}
            for j,v in opts:
                if v not in cache:cache[v]=gain(d[lo:hi],v,q[lo:hi],D)
                row=cells[pat].setdefault(j,[0.]*(D-1))
                for m,g in enumerate(cache[v]):row[m]+=g
            if closed:
                hist=[closed]+hist[:k-1] if k else []
    out=[]
    for take_bank in (False,True):
        tab={};G=0.
        for pat in ps:
            best,idx,rate=0.,0,0
            for i,ws in sorted(cells[pat].items()):
                if i==k and not take_bank:continue
                for m,v in enumerate(ws,1):
                    if v>best:best,idx,rate=v,i,m
            if rate:tab[pat]=(idx,rate)
            G+=best
        bank_used=any(i==k for i,m in tab.values())
        ref=(derive(op) or op) if bank_used else None
        wire=pack(ds,k,D,tab,ref)
        assert pack(*unpack(wire))==wire
        out.append(dict(gain_nats=G,bytes=len(wire),net_nats=G-8*len(wire)*math.log(2),wire_hex=wire.hex(),
                        bank_orbits=sum(i==k for i,m in tab.values()),active_rows=len(tab)))
    return dict(k=k,orbits=len(ps),opportunities=steps,available_bank=hits,bank_outside_window=novel,plain=out[0],with_bank=out[1])

def replay(wire,doc,q):
    from retriever_compiler import Compiled
    from segment_adapter import sources
    ds,k,D,table,ref=unpack(wire);d=bytes(doc);h=[];out=[];ext=None
    if ref is not None and 'kind' in ref:
        run=Compiled(ref);ext=[]
        for b in d:ext.append(run.source());run.observe(b)
    elif ref is not None:ext,_=sources(ref,d)
    for lo,hi,closed in chunks(d,ds):
        pat=partition(h);i,g=table.get(pat,(0,0));v=None
        if g:v=ext[lo] if i==k else list(dict.fromkeys(h))[i]
        ok=True
        for t in range(lo,hi):
            c=v[t-lo] if v and ok and t-lo<len(v) else None
            y=q[t] if c is None else (1-g/D)*q[t]+(g/D)*(d[t]==c)
            out.append(math.log(y))
            if c is not None and c!=d[t]:ok=False
        if closed:h=[closed]+h[:k-1] if k else []
    return out
