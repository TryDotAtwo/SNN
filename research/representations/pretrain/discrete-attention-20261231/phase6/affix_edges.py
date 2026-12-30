from collections import defaultdict,Counter
def maximal_alignment(x,y):
    # All diagonal maximal positive exact matches including endpoints.
    for i in range(len(x)):
        for j in range(len(y)):
            if x[i]!=y[j] or (i and j and x[i-1]==y[j-1]):continue
            n=1
            while i+n<len(x) and j+n<len(y) and x[i+n]==y[j+n]:n+=1
            yield (x[:i],x[i+n:],y[:j],y[j+n:]),x[i:i+n]
def proposed(docs,mask):
    from lexical_edges import closed
    occ={};support={};comparisons=0
    for raw in docs:
        prior=set()
        for _,y in closed(raw,mask):
            for x in prior:
                if x==y:continue
                pair=x,y
                if pair in occ:continue
                occ[pair]=1;comparisons+=1
                for r,c in maximal_alignment(x,y):
                    if r not in support:support[r]=c
                    elif support[r] is not None and support[r]!=c:support[r]=None
            prior.add(y)
    return [r for r,c in support.items() if c is None],comparisons,len(support)

import math
ID=(b'',b'',b'',b'')
def applyrule(r,x):
    a,b,c,d=r
    if len(x)<=len(a)+len(b) or not x.startswith(a) or not x.endswith(b):return None
    core=x[len(a):len(x)-len(b)]
    return c+core+d
def baserows(ds):
    tab=defaultdict(Counter)
    for raw in ds:
        h=(256,256)
        for x in raw:
            for z in ((),h[-1:],h):tab[z][x]+=1
            h=(h[-1],x)
    return {z:(sum(c.values()),len(c),c) for z,c in tab.items()}
def pb(rows,h,x):
    n,k,c=rows[()];p=(c[x]+.5)/(n+128)
    for z in (h[-1:],h):
        if z in rows:
            n,k,c=rows[z];p=(c[x]+k*p)/(n+k)
    return p
def measures(rows,raw,D):
    # (full word/non-delimiter prefix, completed, P_B(spelling incl any D for completed))
    h=(256,256);lo=0;ll=0.
    for t,x in enumerate(raw):
        if x in D:
            yield raw[lo:t],True,ll+math.log(sum(pb(rows,h,d) for d in D))
            lo=t+1;ll=0.
        else:ll+=math.log(pb(rows,h,x))
        h=(h[-1],x)
    if lo<len(raw):yield raw[lo:],False,ll
def trace(docs,rows,D,rules,log_mode=False):
    import numpy as np
    D=set(D);ev=[list(measures(rows,d,D)) for d in docs];T=sum(map(len,ev))
    ratios=np.full((len(rules),T),0. if log_mode else 1.);active=np.zeros((len(rules),T),dtype=bool)
    for j,r in enumerate(rules):
        t=0
        for doc in ev:
            found=Counter();n=0
            for w,closed,logp in doc:
                if n:
                    active[j,t]=True
                    hits=found[w] if closed else sum(v for x,v in found.items() if x.startswith(w))
                    val=math.log(hits/n)-logp if hits else -math.inf
                    ratios[j,t]=val if log_mode else math.exp(val)
                if closed and w:
                    y=applyrule(r,w)
                    if y is not None:found[y]+=1;n+=1
                t+=1
    return ratios,active,ev
def wire(rule):
    from lexical_edges import var
    return b''.join(var(len(x))+x for x in rule)
def enc(r):return [x.hex() for x in r]
def dec(r):return tuple(bytes.fromhex(x) for x in r)
def modelwire(m):
    from lexical_edges import var
    out=b'AE1'+var(len(m['mask']))+bytes(m['mask'])+bytes([m['identity_gate']])+var(len(m['layers']))
    return out+b''.join(wire(dec(r))+bytes([g]) for r,g in m['layers'])
def fit(docs,rows,mask,cap=None):
    import numpy as np
    from lexical_edges import var
    p,comparisons,aligns=proposed(docs,mask)
    rules=[ID]+sorted(p,key=wire)
    q,active,_=trace(docs,rows,mask,rules,log_mode=True)
    cur=np.zeros(q.shape[1]);m={'mask':list(mask),'identity_gate':0,'layers':[]};l0=len(modelwire(m))
    if cap is not None and cap<l0:raise ValueError('cap below minimal checkpoint length')
    ln2=math.log(2);hist=[]
    def choose(i):
        # exact maximization on the 8-bit mixture grid by discrete concavity; no arbitrary solver tolerance.
        take=active[i];z=q[i,take]-cur[take]
        def value(k):return float(np.logaddexp(math.log1p(-k/256),math.log(k/256)+z).sum()) if k else 0.
        a,b=0,255
        while a<b:
            mid=(a+b)//2
            if value(mid+1)>value(mid):a=mid+1
            else:b=mid
        return a,value(a)
    def update(i,k):
        take=active[i]
        if k:cur[take]=np.logaddexp(math.log1p(-k/256)+cur[take],math.log(k/256)+q[i,take])
    k,g=choose(0);m['identity_gate']=k;update(0,k);id_gain=g
    available=set(range(1,len(rules)));ln2=math.log(2);nbytes=l0
    while available:
        best=(0.,0,0,0.)
        for i in sorted(available):
            bw=len(wire(rules[i]))+1+len(var(len(m['layers'])+1))-len(var(len(m['layers'])))
            if cap is not None and nbytes+bw>cap:continue
            k,g=choose(i);net=g-bw*8*ln2
            if net>best[0]:best=net,i,k,g
        net,i,k,g=best
        if not i:break
        available.remove(i);m['layers'].append((enc(rules[i]),k));nbytes=len(modelwire(m))
        update(i,k);hist.append(dict(rule=enc(rules[i]),rate=k,gain_nats=g,net_nats=net))
    return m,dict(prior_unique_ordered_pairs=comparisons,maximal_align_signatures=aligns,productive_rules=len(p),source_curve_events=q.shape[1],dense_ratio_and_bool_bytes=q.nbytes+active.nbytes,identity_gain=id_gain,raw_gain=float(cur.sum()),layers=hist,total_wire_bytes=len(modelwire(m)),incremental_wire_bytes=len(modelwire(m))-l0)
def score(m,rows,ds):
    import numpy as np
    rg=[(ID,m['identity_gate'])]+[(dec(r),k) for r,k in m['layers']]
    q,a,ev=trace(ds,rows,m['mask'],[r for r,_ in rg],log_mode=True)
    cur=np.zeros(q.shape[1]);result=[]
    for i,(r,k) in enumerate(rg):
        take=a[i]
        if k:cur[take]=np.logaddexp(math.log1p(-k/256)+cur[take],math.log(k/256)+q[i,take])
        result.append(float(cur.sum()))
    return result
class Handles:
    """Compare raw closed spellings through learned one-hole maps only on currently observed words.
    Never alters earlier observations or uses numeric/name-order identity. Returned links are optional,
    not globally forced semantic synonyms. One-hop direct links or cautious union outside this API.
    """
    def __init__(self,m):
        self.rules=[dec(r) for r,k in m['layers']];self.prior=set();self.wait=defaultdict(set)
    def close(self,w):
        if not w or w in self.prior:return ()
        pairs={(x,w,j) for x,j in self.wait.pop(w,())}
        for j,r in enumerate(self.rules):
            y=applyrule(r,w)
            if y is None or y==w:continue
            if y in self.prior:pairs.add((w,y,j))
            else:self.wait[y].add((w,j))
        self.prior.add(w)
        return sorted(pairs)

class Predictor:
    """Reference proper autoregressive byte law for the entire trained checkpoint and its shared BG.
    Positive base; no reusable future/cross-document state. Price includes alive spellings.
    """
    def __init__(self,m,rows):
        self.rows=rows;self.D=frozenset(m['mask']);self.h=(256,256)
        self.rs=[(ID,m['identity_gate'])]+[(dec(r),k) for r,k in m['layers']]
        self.maps=[Counter() for r,k in self.rs];self.tot=[0]*len(self.rs);self.pref=b'';self.logb=0.
    def dist(self):
        beta=1.;ws=[0.]*len(self.rs)
        for j in reversed(range(len(self.rs))):
            if self.tot[j]:
                w=self.rs[j][1]/256;ws[j]=w*beta;beta*=1-w
        pr=[pb(self.rows,self.h,x) for x in range(256)]
        sd=sum(pr[d] for d in self.D)
        lp=self.logb+math.log(beta);other=[0.]*256;ends=0.
        for j,w in enumerate(ws):
            if not w:continue
            z=w/self.tot[j]
            for val,c in self.maps[j].items():
                if val.startswith(self.pref):
                    if len(val)==len(self.pref):ends+=z*c
                    else:other[val[len(self.pref)]]+=z*c
        # If no live transformed candidate, base is exactly the full conditional law even for very long tails.
        total=math.fsum(other)+ends
        if total==0:return pr
        base=math.exp(lp)
        if ends:
            for d in self.D:other[d]+=ends*pr[d]/sd
        return [(base*p+u)/(base+total) for p,u in zip(pr,other)]
    def push(self,b):
        if b in self.D:
            if self.pref:
                for j,(r,k) in enumerate(self.rs):
                    y=applyrule(r,self.pref)
                    if y is not None:self.maps[j][y]+=1;self.tot[j]+=1
            self.pref=b'';self.logb=0.
        else:self.pref+=bytes([b]);self.logb+=math.log(pb(self.rows,self.h,b))
        self.h=(self.h[-1],b)

    def logdist(self):
        """Reference strictly positive next-byte log probabilities even when exp(logp) underflows."""
        def lse(v):
            mx=max(v,default=-math.inf)
            return mx+math.log(math.fsum(math.exp(a-mx) for a in v)) if mx>-math.inf else mx
        pr=[pb(self.rows,self.h,x) for x in range(256)];sd=sum(pr[d] for d in self.D)
        cells=[[] for _ in range(256)];ends=[];lb=0.
        for j in reversed(range(len(self.rs))):
            if not self.tot[j] or not self.rs[j][1]:continue
            g=self.rs[j][1]/256;lw=lb+math.log(g)-math.log(self.tot[j]);lb+=math.log1p(-g)
            for v,c in self.maps[j].items():
                if not v.startswith(self.pref):continue
                h=lw+math.log(c)
                if len(v)==len(self.pref):ends.append(h)
                else:cells[v[len(self.pref)]].append(h)
        le=lse(ends)
        for i,p in enumerate(pr):
            cells[i].append(lb+self.logb+math.log(p))
            if le>-math.inf and i in self.D:cells[i].append(le+math.log(p/sd))
        lm=[lse(v) for v in cells];tot=lse(lm);return [v-tot for v in lm]

def decodewire(buf):
    n=len(buf);i=3
    if buf[:3]!=b'AE1':raise ValueError('signature')
    def take(k):
        nonlocal i
        if i+k>n:raise ValueError('truncated')
        z=bytes(buf[i:i+k]);i+=k;return z
    def var():
        q=s=0
        while True:
            x=take(1)[0];q|=(x&127)<<s
            if x<128:return q
            s+=7
    mask=list(take(var()));g=take(1)[0];layers=[]
    for j in range(var()):layers.append(([take(var()).hex() for k in range(4)],take(1)[0]))
    m={'mask':mask,'identity_gate':g,'layers':layers}
    if i!=n or sorted(set(mask))!=mask or modelwire(m)!=bytes(buf):raise ValueError('noncanonical wire')
    return m
