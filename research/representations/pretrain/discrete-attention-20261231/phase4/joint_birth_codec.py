"""Bitstream for conditional joint sparse readout; coding, not free model selection.
Version 1 codec assumes a preinstalled (slots=3, tags=1, max balanced G node count=2,
singleton delimiter, grid 1/4, source KMP, z=prev raw byte/BOS, v=source proposal)
ABI. If descriptor or runtime isn't already shared, include its additional cost.
"""
import itertools,json,math
S=3;H=2;D=4
A=[('h',i) for i in range(S)]+[('t',0)]
W=[(x,y,v) for x,y in itertools.combinations_with_replacement(A,2) for v in A[:S]]
G=[A]
for k in range(1,H+1):G.append([('g',a,b) for j in range(k) for a in G[j] for b in G[k-1-j]])
R=sum(G,[]);P=len(W)*len(R);B=(256*P-1).bit_length()
def tup(a):return tuple(tup(x) for x in a) if isinstance(a,(list,tuple)) else a
def encode(src,cp):
    gate={int(k):v for k,v in cp['gate'].items()};dec={int(k):v for k,v in cp['decoder'].items()}
    if not gate and not dec:return bytes(1),1
    if not gate or not dec or cp['D']!=D or src['slots']!=S or len(src['delimiters'])!=1:raise ValueError('not canonical model for ABI')
    items=[];bits=0;integer=0
    def put(x,n):
        nonlocal bits,integer
        if not isinstance(x,int) or x<0 or x>=1<<n:raise ValueError((x,n))
        integer=(integer<<n)|x;bits+=n
    put(1,1);sid=src['delimiters'][0]*P+W.index(tup(src['write']))*len(R)+R.index(tup(src['read']))
    if not 0<=src['delimiters'][0]<256:raise ValueError('delimiter byte')
    put(sid,B);put(len(gate),9);put(len(dec),9)
    for z,j in sorted(gate.items()):
        if not 0<=z<=256 or not 1<=j<D:raise ValueError('bad gate')
        put(z,9);put(j-1,2)
    for v,y in sorted(dec.items()):put(v,8);put(y,8)
    n=(bits+7)//8;return (integer<<(8*n-bits)).to_bytes(n,'big'),bits
def decode(blob):
    def fail():raise ValueError('invalid or noncanonical bitstream')
    n=8*len(blob);bits=0;whole=int.from_bytes(blob,'big')
    def get(k):
        nonlocal bits
        bits+=k
        if bits>n:fail()
        return (whole>>(n-bits))&((1<<k)-1)
    if get(1)==0:
        if blob!=bytes(1):fail()
        return None,{'D':D,'gate':{},'decoder':{}}
    sid=get(B)
    if sid>=256*P:fail()
    delim,p=divmod(sid,P);w,r=divmod(p,len(R))
    ng,nf=get(9),get(9)
    if not (0<ng<=257 and 0<nf<=256):fail()
    gs={};fs={};prev=-1
    for _ in range(ng):
        z,j=get(9),get(2)+1
        if z<=prev or z>256 or j>=D:fail()
        gs[str(z)]=j;prev=z
    prev=-1
    for _ in range(nf):
        v,y=get(8),get(8)
        if v<=prev:fail()
        fs[str(v)]=y;prev=v
    if n-bits>=8 or whole&((1<<(n-bits))-1):fail()
    return {'delimiters':[delim],'slots':S,'write':json.loads(json.dumps(W[w])),'read':json.loads(json.dumps(R[r]))},{'D':D,'gate':gs,'decoder':fs}
def logprobs(blob,base,doc):
    import categorical as cat
    import raw_residual_specialist as rr
    src,cp=decode(blob);old=rr.base_probs(base,2,doc);V=cat.trace(src,doc) if src else [None]*len(doc)
    out=[]
    for z,v,y,p in zip(rr._features(doc,1),V,doc,old):
        j=cp['gate'].get(str(z),0);l=cp['decoder'].get(str(v))
        out.append(math.log((1-j/D)*p+(j/D)*int(l==y)) if l is not None else math.log(p))
    return out
