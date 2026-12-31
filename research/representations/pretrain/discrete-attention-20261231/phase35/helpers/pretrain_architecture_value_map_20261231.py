"""Exact arbitrary deterministic whole-value transform pricing for one output use.
Aggregate source-weighted signed raw events per actual input literal. No global
effect monoid or controller topology restriction in unrestricted reward oracle.
Portable identity-default shared input trie codec, exact byte-budget DP.
"""
from fractions import Fraction as F
from collections import defaultdict
from dataclasses import dataclass

def var(n):
    a=[]
    while n>=128:a.append((n&127)|128);n>>=7
    return bytes(a+[n])
def literal(w):return var(len(w))+bytes(w)
def raw_reward(events,w):
    w=bytes(w);return sum((F(c)for (kind,x),c in events.items()if (w==x if kind=='stop'else w.startswith(x))),F(0))
def options(events,value):
    # Trie terminal or first absent-edge sink, shortest per literal size/reward.
    R=[{}];P=[F(0)];C=[F(0)];W=[b'']
    for (kind,w),c in events.items():
        assert kind in ('prefix','stop');w=bytes(w);c=F(c)
        if not c:continue
        q=0
        for x in w:
            if x not in R[q]:R[q][x]=len(R);R.append({});P.append(F(0));C.append(F(0));W.append(W[q]+bytes([x]))
            q=R[q][x]
        if kind=='prefix':P[q]+=c
        else:C[q]+=c
    B=raw_reward(events,value);gross=None;by={}
    def add(w,r):
        nonlocal gross
        gross=r if gross is None else max(gross,r)
        d=r-B
        if d<=0:return
        n=len(literal(w));a=by.get(n)
        if a is None or d>a[0]or d==a[0]and w<a[1]:by[n]=(d,w)
    for q,row in enumerate(R):
        for v in row.values():P[v]+=P[q]
        add(W[q],P[q]+C[q])
        if len(row)<256:
            x=next(a for a in range(256)if a not in row)
            add(W[q]+bytes([x]),P[q])
    assert gross is not None and gross>=B
    out=[];best=F(0)
    for n,(d,w)in sorted(by.items()):
        if d>best:out.append((n,d,w));best=d
    assert best==gross-B
    return B,gross,tuple(out)

class MapCodec:
    """VM1: a nonempty selected input trie, shared raw key prefixes.
    Each present node varuint(2*child_count+overrideFlag), optional literal
    output, each child one raw edge byte + child subtree. Empty CP=identity.
    """
    @staticmethod
    def pack(mapping):
        if not mapping:return b''
        T=[{}];V=[None]
        for w,z in sorted(mapping.items()):
            w=bytes(w);z=bytes(z);assert w!=z
            q=0
            for x in w:
                if x not in T[q]:T[q][x]=len(T);T.append({});V.append(None)
                q=T[q][x]
            V[q]=z
        out=[b'VM1'];stack=[('node',0)]
        while stack:
            kind,q=stack.pop()
            if kind=='byte':out.append(bytes([q]));continue
            d=V[q];out.append(var(2*len(T[q])+int(d is not None)))
            if d is not None:out.append(literal(d))
            for x,r in sorted(T[q].items(),reverse=True):
                stack.append(('node',r));stack.append(('byte',x))
        return b''.join(out)
    @staticmethod
    def decode_at(buf,offset=0):
        cp=bytes(buf);assert cp[offset:offset+3]==b'VM1';i=offset+3;M={}
        def take(n):
            nonlocal i
            x=cp[i:i+n];assert len(x)==n;i+=n;return x
        def uint():
            x=0;s=0
            while True:
                d=take(1)[0];x|=(d&127)<<s
                if d<128:return x
                s+=7
        def node(w):
            n=uint()
            if n&1:M[w]=take(uint())
            return [w,n>>1,set()]
        S=[node(b'')]
        while S:
            p=S[-1]
            if not p[1]:S.pop();continue
            a=take(1)[0];assert a not in p[2];p[2].add(a);p[1]-=1
            S.append(node(p[0]+bytes([a])))
        assert MapCodec.pack(M)==cp[offset:i]
        return M,i
    @staticmethod
    def unpack(cp):
        if not cp:return {}
        M,i=MapCodec.decode_at(cp);assert i==len(cp);return M
    @staticmethod
    def apply(cp,w):
        return MapCodec.unpack(cp).get(bytes(w),bytes(w))

def update(D,key,g,M):
    if key not in D or g>D[key][0]or g==D[key][0]and M<D[key][1]:D[key]=(g,M)
def pareto(D):
    out={};best=None
    for k,(g,M)in sorted(D.items()):
        if best is None or g>best:out[k]=(g,M);best=g
    return out

def fit_mapping(aggregated,budget=None,eta=F(0)):
    """aggregated[value] = {(kind, raw): exact signed coefficient}.
    Unrestricted arbitrary deterministic reward oracle exact. Exact
    optimization under this VM1 code byte cap and η per private byte.
    Shared key prefixes cost jointly; output literals not interned.
    """
    eta=F(eta);assert eta>=0
    assert budget is None or isinstance(budget,int)and budget>=0
    base=F(0);gross=F(0);O={};cnt=0
    for v,e in aggregated.items():
        v=bytes(v);b,g,r=options(e,v);base+=b;gross+=g;cnt+=len(r)
        # At minimum each override pays this output literal; optional
        # additional node header never decreases when override enabled.
        r=tuple((n,d,w)for n,d,w in r if d>eta*n)
        if r:O[v]=r
    if not O or budget is not None and budget<4:
        return dict(mapping={},checkpoint=b'',wire=0,baseline=base,unrestricted=gross,gain=F(0),objective=base,stats={'values':len(aggregated),'profitable_values':len(O),'literal_options':cnt,'dp_states':0})
    # If no byte cap, finite natural budget from all largest Pareto literals.
    # With positive cost use useful gross gain/η to avoid needless states.
    if budget is None:
        budget=len(MapCodec.pack({v:max(r,key=lambda x:x[0])[2]for v,r in O.items()}))
        if eta:budget=min(budget,(gross-base)//eta)
    B=max(0,budget-3)
    T=[{}];V=[None];K=[b'']
    for v in sorted(O):
        q=0
        for x in v:
            if x not in T[q]:T[q][x]=len(T);T.append({});V.append(None);K.append(K[q]+bytes([x]))
            q=T[q][x]
        V[q]=O[v]
    tables=[None]*len(T);states=0;trans=0;peak=0
    for q in reversed(range(len(T))):
        H={(0,0):(F(0),())} # child cost, retained child count
        for x,j in sorted(T[q].items()):
            D={}
            for (a,k),(p,M)in H.items():
                for b,(r,N)in tables[j].items():
                    v=a+b+int(b>0);trans+=1
                    if v<=B:update(D,(v,k+int(b>0)),p+r,tuple(sorted(M+N)))
            # Pareto only within equal child count (node header differs).
            G=defaultdict(dict)
            for (b,k),v in D.items():G[k][b]=v
            H={(b,k):v for k,U in G.items()for b,v in pareto(U).items()}
            tables[j]=None
        D={0:(F(0),())}
        for (b,k),(g,M)in H.items():
            # No override, include node only if a child is included.
            if k:
                n=b+len(var(2*k));trans+=1
                if n<=B:update(D,n,g,M)
            if V[q] is not None:
                for c,r,w in V[q]:
                    n=b+c+len(var(2*k+1));trans+=1
                    if n<=B:update(D,n,g+r,tuple(sorted(M+((K[q],w),))))
        tables[q]=pareto(D);states+=len(tables[q]);peak=max(peak,len(H),len(tables[q]))
    best=F(0);gain=F(0);wire=0;M=()
    for n,(g,Z)in tables[0].items():
        fee=n+3 if n else 0;v=g-eta*fee
        if fee<=budget and (v>best or v==best and fee<wire):best=v;gain=g;wire=fee;M=Z
    M=dict(M);cp=MapCodec.pack(M)
    assert len(cp)==wire and MapCodec.unpack(cp)==M
    actual=sum((raw_reward(e,M.get(v,v))for v,e in aggregated.items()),F(0))
    assert actual==base+gain and base+best<=gross
    return dict(mapping=M,checkpoint=cp,wire=wire,baseline=base,unrestricted=gross,gain=gain,objective=base+best,stats={'values':len(aggregated),'profitable_values':len(O),'literal_options':cnt,'input_trie_nodes':len(T),'dp_states':states,'dp_transitions':trans,'peak_records':peak,'budget':budget})

def selftest():
    import random,itertools,json,time
    R=random.Random(20261231);checks=0
    for z in range(12):
        D={}
        for v in [b'a',b'ab',b'ac',b'b',b'']:
            E={}
            for i in range(5):
                w=bytes(R.randrange(3)for _ in range(R.randrange(4)))
                E[['prefix','stop'][R.randrange(2)],w]=F(R.randrange(-3,5),R.randrange(1,5))
            D[v]=E
            b,g,o=options(E,v)
            brute=max(raw_reward(E,bytes(x))for n in range(5)for x in itertools.product(range(4),repeat=n))
            assert g==brute;checks+=1
        # Full exact map choices, arbitrary shared key prefixes.
        V=list(D);opts=[[(v,None)]+[(v,w)for n,d,w in options(D[v],v)[2]]for v in V]
        raw=[]
        for p in itertools.product(*opts):
            M={v:w for v,w in p if w is not None};cp=MapCodec.pack(M)
            assert MapCodec.unpack(cp)==M
            if cp:assert MapCodec.decode_at(b'xx'+cp+b'END',2)==(M,len(cp)+2)
            r=sum(raw_reward(e,M.get(v,v))for v,e in D.items())
            raw.append((r,len(cp),M));checks+=1
        for eta in [F(0),F(1,3),F(2)]:
            for B in range(0,25):
                x=fit_mapping(D,B,eta)
                y=max((r-eta*n for r,n,M in raw if n<=B))
                assert x['objective']==y,(D,B,eta,x,y);checks+=1
    # Explicit actual shared prefix saving vs separate single-key wire.
    d={b'abcdef0':{('stop',b'x'):F(5)},b'abcdef1':{('stop',b'y'):F(4)}}
    B=len(MapCodec.pack({b'abcdef0':b'x',b'abcdef1':b'y'}))
    x=fit_mapping(d,B);assert x['gain']==9 and x['wire']==B
    return dict(checks=checks,shared_map_wire=B,individual_wires=[len(MapCodec.pack({v:w}))for v,w in x['mapping'].items()],gain=str(x['gain']),min_nonidentity_onebyte_empty=len(MapCodec.pack({b'a':b''})))
if __name__=='__main__':
 import json
 print(json.dumps(selftest(),sort_keys=True))
