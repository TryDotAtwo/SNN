"""Finite-horizon, name-equivariant raw-memory policy. Baseline read-0 and exact replay.
No bank content is read during public writes. UNKNOWN-resource returns the best
completed lower-depth policy, with a flag; never claims full-depth optimum.
"""
from bisect import bisect_right
from collections import defaultdict,Counter
from math import log,log1p,fsum
import json
from orbit_source import patterns,partition,chunks,gain,uvar,width

class Bank:
    def __init__(self):self.events={}
    def put(self,i,a,b,c):
        x=self.events.get((a,b))
        if x is None:x=([],[]);self.events[(a,b)]=x
        x[0].append(i);x[1].append(c)
    def get(self,i,a,b):
        x=self.events.get((a,b))
        if x is None:return None
        ix=bisect_right(x[0],i)-1
        return None if ix<0 else x[1][ix]

class Row:
    __slots__=('t','ref','block','q','cache','D','bank')
    def __init__(self,t,ref,block,q,D,bank):
        self.t=t;self.ref=ref;self.block=block;self.q=q;self.cache={};self.D=D;self.bank=bank
    def reward(self,v):
        y=self.cache.get(v)
        if y is None:y=gain(self.block,v,self.q,self.D);self.cache[v]=y
        return y

def frames(docs,bgs,cfg,D):
    op=cfg['op']
    if any(a[0]!='h' for w in op['writes'] for a in w):raise ValueError('runner only supports exogenous h-field writes')
    k=max([width(op['read'])]+[width(e) for w in op['writes'] for e in w]);sets=defaultdict(list)
    ds=frozenset(op['delimiters'])
    for d,q in zip(docs,bgs):
        bank=Bank();h=[];clock=0
        for lo,hi,closed in chunks(d,ds):
            names=tuple(dict.fromkeys(h));z=Row(clock,names,d[lo:hi],q[lo:hi],D,bank)
            sets[partition(h)].append((z,names))
            if closed:
                h=([closed]+h)[:k];clock+=1
                for a,b,c in op['writes']:
                    if max(a[1],b[1],c[1])<len(h):bank.put(clock,h[b[1]],h[a[1]],h[c[1]])
    return k,sets

def maskbits(z,n):return z.to_bytes((n+7)//8,'big')
def encode(p,m):
    if p is None:return b''
    if p[0]=='s':return b'\1'+uvar(p[1])+uvar(p[2])
    _,i,j,children=p
    mask=sum(1<<z for z,p in children.items() if p is not None)
    return b'\2'+uvar(i)+uvar(j)+maskbits(mask,m+2)+b''.join(encode(children[z],m+int(z==m+1)) for z in sorted(children) if children[z] is not None)

class Limit(Exception):pass
def train_tree(rows,m,r,D,cap,cnt,used=frozenset()):
    """Node children: 0 missing; 1..m existing class; m+1 new."""
    cnt['nodes']+=1;cnt['visited_rows']+=len(rows)
    if cap is not None and cnt['visited_rows']>cap:raise Limit
    ln2=log(2);best=(0.,0.,0,None,0) # net, raw gain, encoded bytes, policy, reads on these rows
    for i in range(m):
        scores=[0.]*(D-1)
        for z,names in rows:
            for k,v in enumerate(z.reward(names[i])):scores[k]+=v
        for b,v in enumerate(scores,1):
            p=('s',i,b);n=len(encode(p,m));net=v-8*ln2*n
            if net>best[0]:best=(net,v,n,p,0)
    if r<=0:return best
    for i in range(m):
      for j in range(m):
        if (i,j) in used:continue
        cnt['training_lookup_calls']+=len(rows)
        parts=defaultdict(list)
        for z,names in rows:
            v=z.bank.get(z.t,names[i],names[j])
            if v is None:c=0;n2=names
            else:
                try:c=names.index(v)+1;n2=names
                except ValueError:c=m+1;n2=names+(v,)
            parts[c].append((z,n2))
        if len(parts)==1 and m+1 not in parts:continue
        sub={c:train_tree(s,m+int(c==m+1),r-1,D,cap,cnt,used|{(i,j)}) for c,s in parts.items()}
        p=('p',i,j,{c:v[3] for c,v in sub.items() if v[3] is not None})
        n=len(encode(p,m));v=fsum(t[1] for t in sub.values());net=v-8*ln2*n
        reads=len(rows)+sum(t[4] for t in sub.values())
        if (net,-reads)>(best[0],-best[4]):best=(net,v,n,p,reads)
    return best

def infer(p,row,names):
    n0=len(names);path=0;linked=False
    while p is not None and p[0]=='p':
        _,i,j,cs=p;linked|=max(i,j)>=n0;path+=1
        v=row.bank.get(row.t,names[i],names[j])
        if v is None:c=0
        elif v in names:c=1+names.index(v)
        else:c=len(names)+1;names=names+(v,)
        p=cs.get(c)
    return ((None,0) if p is None else (names[p[1]],p[2])),path,linked

def fit(docs,bgs,cfg,D,max_reads,*,visits=None,max_orbits=None,max_raw_bytes=None):
    # Caller may supply independently justified resource bounds. A partial result
    # never upgrades to a full-depth certificate; background needs no fitted wire.
    if D<2 or max_reads<0:raise ValueError('invalid grid or exploration limit')
    if max_raw_bytes is not None and sum(map(len,docs))>max_raw_bytes:
        return dict(status='UNKNOWN',reason='input byte budget',completed=[],fallback_wire_hex='',search={})
    op=cfg['op'];k0=max([width(op['read'])]+[width(e) for w in op['writes'] for e in w])
    if max_orbits is not None:
        import itertools
        if max_orbits<0:raise ValueError('invalid orbit budget')
        if sum(1 for _ in itertools.islice(patterns(k0),max_orbits+1))>max_orbits:
            return dict(status='UNKNOWN',reason='orbit budget',completed=[],fallback_wire_hex='',search={})
    k,sets=frames(docs,bgs,cfg,D);ps=list(patterns(k))
    res=[];cnt=Counter();cost=8*log(2)
    src=cfg['op'];ws=src['writes']
    # Public bank construction and text framing included explicitly in transport format.
    header=b'AP1'+uvar(k)+uvar(D)+uvar(len(src['delimiters']))+bytes(src['delimiters'])+uvar(len(ws))
    header+=b''.join(uvar(x[1]) for w in ws for x in w)
    if visits is not None and visits<0:raise ValueError('negative work allowance')
    for d in range(max_reads+1):
        try:
            tabs={pat:train_tree(rs,len(set(pat)),d,D,visits,cnt) for pat,rs in sets.items()}
        except Limit:return dict(status='UNKNOWN',reason='row visit budget',completed=res,fallback_wire_hex=(res[-1]['wire_hex'] if res else ''),search=dict(cnt))
        ts={pat:t[3] for pat,t in tabs.items() if t[3] is not None}
        forest=header+maskbits(sum(1<<ix for ix,p in enumerate(ps) if p in ts),len(ps))
        forest+=b''.join(encode(ts[p],len(set(p))) for p in ps if p in ts)
        raw=fsum(t[1] for t in tabs.values());net=raw-len(forest)*cost
        if net<=0:ts={};forest=b'';raw=net=0.
        depth=Counter();rl=ml=0;replayed=0.
        for pat,rs in sets.items():
            for row,names in rs:
                (v,g),n,linked=infer(ts.get(pat),row,names);depth[n]+=1
                rl+=linked;ml+=int(linked and v is not None and g>0)
                if v is not None:replayed+=row.reward(v)[g-1]
        if abs(replayed-raw)>1e-6:raise ArithmeticError('policy replay mismatch')
        res.append(dict(limit=d,raw_gain_nats=raw,net_nats=net,program_bytes=len(forest),wire_hex=forest.hex(),
             actual_depth=dict(depth),branches_use_retrieved_as_address=rl,those_stop_active=ml,
             dynamic_reads_total=sum(i*n for i,n in depth.items()),policy_replay_nats=replayed))
    return dict(status='OPTIMAL_IN_SCOPE',completed=res,search=dict(cnt))

def decode(wire):
    b=bytes.fromhex(wire) if isinstance(wire,str) else bytes(wire)
    if not b:return None
    if b[:3]!=b'AP1':raise ValueError('bad version')
    pos=3
    def vi():
        nonlocal pos
        n=s=0
        while True:
            v=b[pos];pos+=1;n+=(v&127)<<s
            if v<128:return n
            s+=7
    def mask(n):
        nonlocal pos
        w=(n+7)//8;v=int.from_bytes(b[pos:pos+w],'big');pos+=w
        if v>>n:raise ValueError('padding')
        return v
    def tree(m):
        nonlocal pos
        tag=b[pos];pos+=1;i=vi()
        if i>=m:raise ValueError('unknown visible slot')
        if tag==1:
            g=vi()
            if not 0<g<D:raise ValueError('invalid gate')
            return ('s',i,g)
        if tag!=2:raise ValueError('bad instruction')
        j=vi()
        if j>=m:raise ValueError('unknown address slot')
        ms=mask(m+2)
        return ('p',i,j,{z:tree(m+int(z==m+1)) for z in range(m+2) if ms>>z&1})
    k,D,nd=vi(),vi(),vi();ds=b[pos:pos+nd];pos+=nd
    writes=[(vi(),vi(),vi()) for _ in range(vi())];ps=list(patterns(k));ms=mask(len(ps))
    ts={p:tree(len(set(p))) for ix,p in enumerate(ps) if ms>>ix&1}
    if pos!=len(b):raise ValueError('trailing data')
    return k,D,set(ds),writes,ts
def raw_logprobs(wire,doc,bg):
    c=decode(wire)
    if c is None:return list(map(log,bg))
    k,D,ds,writes,ts=c;bank=Bank();h=[];clock=0;out=[]
    for lo,hi,closed in chunks(doc,ds):
        names=tuple(dict.fromkeys(h))
        row=Row(clock,names,None,None,D,bank)
        (v,g),_depth,_linked=infer(ts.get(partition(h)),row,names);ok=True
        for t in range(lo,hi):
            y=v[t-lo] if v and ok and t-lo<len(v) else None
            z=bg[t] if y is None else (1-g/D)*bg[t]+(g/D)*(doc[t]==y)
            out.append(log(z))
            if y is not None and y!=doc[t]:ok=False
        if closed:
            h=([closed]+h)[:k];clock+=1
            for a,b,c in writes:
                if max(a,b,c)<len(h):bank.put(clock,h[b],h[a],h[c])
    return out
