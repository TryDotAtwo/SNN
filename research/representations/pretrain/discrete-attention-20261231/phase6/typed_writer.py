"""Typed mention cue graph. Learns writer/type by full raw-word marginal, no gold events."""
from collections import defaultdict,Counter
from itertools import combinations,product
from affix_edges import ID,dec,enc,applyrule,trace,wire
from lexical_edges import var,closed
import math,numpy as np
def types(m):
    # Finite native family generated from the available measured transductions, not punctuation.
    # A source shape accepts maximal matched affix; export the variable content, not the surface output.
    p=sorted(set((dec(r)[0],dec(r)[1]) for r,k in m['layers'] if any(dec(r)[:2])))
    fam=set((z,) for z in p);fam.add(tuple(p))
    for pos in (0,1):
        for a in {row[pos] for row in p}:
            fam.add(tuple(z for z in p if z[pos]==a))
    return sorted((x for x in fam if x),key=lambda x:(len(x),x))
def typewire(shape):return var(len(shape))+b''.join(var(len(a))+a+var(len(b))+b for a,b in shape)
def canon(shape,w,known):
    if not w:return None
    # If already known literally prefer that actual opaque core; no unsupported transitive merging.
    if w in known:return w
    best=-1;found=set()
    for a,b in shape:
        if len(w)<=len(a)+len(b) or not w.startswith(a) or not w.endswith(b):continue
        n=len(a)+len(b);v=w[len(a):len(w)-len(b)]
        if n>best:found={v};best=n
        elif n==best:found.add(v)
    if len(found)==1:return next(iter(found))
    return None
class Writer:
    """On completion produces physical incidence of each intervening token, not gold labels."""
    def __init__(self,shape):
        self.shape=shape;self.prev=self.last=self.word=None;self.known=set();self.body=[]
    def see(self,w):
        if not w:return []
        v=canon(self.shape,w,self.known);self.word=w
        if v is None:
            if self.last is not None:self.body.append(w)
            return []
        out=[(self.last,b,v) for b in self.body] if self.last is not None else []
        self.known.add(v);self.prev,self.last=self.last,v;self.body.clear()
        return out
def events(shape,doc,mask):
    w=Writer(shape)
    for t,s in closed(doc,mask):
        for x,c,y in w.see(s):yield t,x,c,y
def getsh(state):return tuple((bytes.fromhex(x),bytes.fromhex(y)) for x,y in state)
def setsh(sh):return [(x.hex(),y.hex()) for x,y in sh]
def programs():
    for o in range(3):
        fields=[j for j in range(3) if j!=o]
        for n in range(3):
            for keys in combinations(fields,n):
                for regs in product(range(3),repeat=n):yield o,keys,regs
def baseevents(ds,rows,m):
    rs=[(ID,m['identity_gate'])]+[(dec(r),k) for r,k in m['layers']]
    q,a,ev=trace(ds,rows,m['mask'],[r for r,k in rs]);T=q.shape[1];cur=np.ones(T)
    for j,(_,k) in enumerate(rs):cur[a[j]]+=(k/256)*(q[j,a[j]]-cur[a[j]])
    return ev,np.concatenate([np.array([p for w,end,p in d]) for d in ev])+np.log(cur)
def measurements(sh,ev,logbase):
    progs=list(programs());K=len(progs);T=len(logbase);rat=np.ones((K,T));flags=np.zeros((K,T),dtype=bool)
    forms=sorted(set((o,keys) for o,keys,regs in progs));slots={z:j for j,z in enumerate(forms)}
    which=[slots[o,keys] for o,keys,r in progs];t=0;ntrip=nh=0
    for d in ev:
        wr=Writer(sh);maps=[{} for z in forms];tot=[Counter() for z in forms]
        for w,complete,lp in d:
            vals=(wr.last,wr.prev,wr.word);memo={}
            for j,((o,keys,regs),k) in enumerate(zip(progs,which)):
                regvals=tuple(vals[z] for z in regs);key=(k,regvals)
                h=memo.get(key)
                if h is None:
                    den=tot[k][regvals]
                    if den:
                        cc=maps[k][regvals]
                        num=cc[w] if complete else sum(v for x,v in cc.items() if x.startswith(w))
                        h=0. if not num else math.exp(math.log(num/den)-logbase[t])
                    else:h=-1.
                    memo[key]=h
                if h>=0:rat[j,t]=h;flags[j,t]=True
            if w and complete:
                es=wr.see(w);ntrip+=len(es);nh+=int(wr.last is not None and not wr.body)
                for e in es:
                    for k,(o,keys) in enumerate(forms):
                        z=tuple(e[i] for i in keys)
                        if z not in maps[k]:maps[k][z]=Counter()
                        maps[k][z][e[o]]+=1;tot[k][z]+=1
            t+=1
    return progs,rat,flags,(ntrip,nh)
def gate(z):
    def val(k):return float(np.log1p((k/256)*z).sum())
    a,b=0,255
    while a<b:
        i=(a+b)//2
        if val(i+1)>val(i):a=i+1
        else:b=i
    return a,val(a)
def evalone(sh,ev,base):
    p,q,aa,z=measurements(sh,ev,base);out=[]
    for i,(o,keys,regs) in enumerate(p):
        r=q[i,aa[i]]-1
        k,g=gate(r)
        # 3B version + mask assumed *shared with required full affix LM*, type encoded literally, program rank 1B, gate 1B.
        wire_bytes=3+len(typewire(sh))+2
        out.append(dict(net=g-8*math.log(2)*wire_bytes,gain=g,wire=wire_bytes,program=(o,keys,regs),prank=i,gate=k,active=int(aa[i].sum()),shape=setsh(sh),triples=z[0],mentions=z[1]))
    return out
def train(ds,rows,aff):
    ev,base=baseevents(ds,rows,aff);paths=types(aff);res=[]
    for sh in paths:res.extend(evalone(sh,ev,base))
    bests={str(k):max((x for x in res if len(x['program'][1])==k),key=lambda r:r['net']) for k in range(3)}
    best=max(res,key=lambda r:r['net'])
    return (best if best['net']>0 else None),dict(shapes=len(paths),programs=len(res),best_by_number_declared_keys=bests)
def score(head,ds,rows,aff):
    if head is None:return 0.
    sh=getsh(head['shape']);ev,base=baseevents(ds,rows,aff);p,q,aa,z=measurements(sh,ev,base);i=head['prank']
    return float(np.log1p(head['gate']/256*(q[i,aa[i]]-1)).sum())
