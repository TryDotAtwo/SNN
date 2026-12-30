"""Parameterized raw span language model. Per-suffix shape low-bit pointer/escape atoms.
Shared frozen byte model B (BOS-aware Witten--Bell) from raw_residual_specialist.
No target annotations, entity names, whitespace conventions, or future parser signals.
"""
import math,json,heapq
from collections import defaultdict,Counter
from functools import lru_cache
def pieces(doc,D):
    lo=0
    for i,x in enumerate(doc):
        if x in D:
            yield doc[lo:i],x
            lo=i+1
    if lo<len(doc):yield doc[lo:],None
def gamma(n):return 2*n.bit_length()-1
def maskcode(raw,ds):
    from collections import Counter
    from math import lgamma,log,ceil
    D=frozenset(ds);words=Counter();marks=Counter()
    for d in raw:
        for w,x in pieces(d,D):
            words[w]+=1
            if x is not None:marks[x]+=1
    def rank(C):
        return sum(gamma(v+1) for v in C.values())+ceil((lgamma(sum(C.values())+1)-sum(lgamma(v+1) for v in C.values()))/log(2))
    return gamma(len(ds)+1)+8*len(ds)+gamma(len(words)+1)+sum(gamma(len(w)+1)+8*len(w) for w in words)+rank(words)+rank({x:marks[x] for x in ds})

def selectmask(raw):
    import byte_classes as b
    masks,_=b.masks(raw)
    if not masks:raise ValueError('no nontrivial observed byte class')
    return min(masks,key=lambda d:(maskcode(raw,d),len(d),d))

class Background:
    def __init__(self,base,order,markers):
        self.base=base;self.order=order;self.markers=tuple(markers);self.set=frozenset(markers)
        self.BOS=(256,)*order
    def nxt(self,c,x):return (*c[1:],x) if self.order else ()
    @lru_cache(maxsize=None)
    def dist(self,c):
        r=self.base[''];p=[(r.get(str(x),0)+.5)/(sum(r.values())+128) for x in range(256)]
        for k in range(1,self.order+1):
            rr=self.base.get(','.join(map(str,c[-k:])))
            if rr:
                t=len(rr);n=sum(rr.values())+t
                p=[(rr.get(str(x),0)+t*v)/n for x,v in enumerate(p)]
        return p
    @lru_cache(maxsize=None)
    def weight(self,c,w,end=True):
        p=1.
        for x in w:p*=self.dist(c)[x];c=self.nxt(c,x)
        if end:p*=math.fsum(self.dist(c)[d] for d in self.markers)
        if p<=0:raise ArithmeticError('word probability underflow; log/interval backend needed')
        return p

def shape(hist,k,kind):
    # hist = prior fully committed (nonmarker word, its following marker); no raw target.
    seq=hist[-k:];idx={};out=[]
    for i,(w,c) in enumerate(seq):
        if kind=='pattern':out.append(0 if w not in idx else i-idx[w])
        out.append(c);idx[w]=i
    return ','.join(map(str,out))

def makeevents(docs,bg):
    out=[]
    for doc in docs:
        h=[];c=bg.BOS
        for w,term in pieces(doc,bg.set):
            mass=bg.weight(c,w,term is not None)
            out.append((h.copy(),c,w,term,mass))
            if term is not None:
                h.append((w,term))
                for x in (*w,term):c=bg.nxt(c,x)
    return out

def ratios(history,c,w,term,mass,k,bg,aliases=False):
    # Q_d/B for role programs on the observed complete word or censored prefix.
    # d>0 is latest within suffix, role0=fresh spelling conditioned outside named set.
    ref={};prior={};vals={}
    for j,(v,marker) in enumerate(reversed(history[-k:]),1):
        if v not in ref:
            ref[v]=j;prior[v]=bg.weight(c,v)
    z=1-math.fsum(prior.values())
    # Since base gives every nonmarker finite word positive probability, z>0 mathematically.
    if z<=0:raise ArithmeticError('fresh mass cancellation; use complement trie/intervals')
    if term is not None:
        if w in ref:vals[ref[w]]=1/mass
        else:vals[0]=1/z
    else:
        same=[(u,j) for u,j in ref.items() if u.startswith(w)]
        for u,j in same:vals[j]=1/mass
        f=(1-math.fsum(prior[u]/mass for u,j in same))/z
        if f<0:raise ArithmeticError('censored mass cancellation')
        if f:vals[0]=f
    if aliases:
        for j,(u,_) in enumerate(reversed(history[-k:]),1):
            if ref[u] in vals:vals[j]=vals[ref[u]]
    return vals

def allocate(rows,D):
    # Completed words have disjoint role labels. For fixed background ticks,
    # remaining log marginals decrease separately per role; exact real-arithmetic optimum.
    if not rows:return D,{}
    groups=defaultdict(list)
    for prev,vals in rows:
        if len(vals)!=1:raise ValueError('nonexclusive role targets')
        (d,r),=vals.items();groups[d].append(r/prev)
    best=0.;choice=D,{}
    for m in range(1,D):
        value=len(rows)*math.log(m/D);q=[];counts={}
        for d,ls in groups.items():heapq.heappush(q,(-math.fsum(math.log1p(g/m) for g in ls),d))
        for _ in range(D-m):
            gain,d=heapq.heappop(q);value-=gain;n=counts[d]=counts.get(d,0)+1
            heapq.heappush(q,(-math.fsum(math.log1p(g/(m+n*g)) for g in groups[d]),d))
        if value>best:best=value;choice=m,counts
    return choice

def allocate_alias(rows,D):
    # Fixed small-grid fallback for overlapping REF atoms in layout-only states.
    # No assumption that the same literal occurs at only one address.
    import numpy as np,itertools
    if not rows:return D,{}
    roles=sorted({d for prev,qs in rows for d in qs})
    lookup={d:i for i,d in enumerate(roles)};A=np.zeros((len(roles),len(rows)))
    for i,(p,qs) in enumerate(rows):
        for d,v in qs.items():A[lookup[d],i]=v/p
    win=0.;ans=D,{}
    for k in range(1,D):
        for which in itertools.combinations_with_replacement(range(len(roles)),k):
            val=float(np.log((D-k+sum(A[j] for j in which))/D).sum())
            if val>win:win=val;ans=(D-k,dict(Counter(roles[j] for j in which)))
    return ans

def wirebits(k,key,m,ticks,D,kind,markers):
    # A self-delimiting record in a shared model ABI. Actual artifact also reports JSON.
    # gamma(k), fixed-width marker ranks, gamma(prev_dist+1) in pattern; count and units.
    fields=list(map(int,key.split(',')));a=fields[::2] if kind=='pattern' else []
    return gamma(k)+k*((len(markers)-1).bit_length())+sum(gamma(x+1) for x in a)+gamma(len(ticks)+1)+sum(gamma(d+1)+gamma(n) for d,n in ticks.items())
def loc(m,counts,vals,prev,D):
    return (m*prev+math.fsum(n*vals.get(d,0.) for d,n in counts.items()))/D

def fit(docs,base,order,markers,kind,D=4,priced=True):
    # No candidate-depth cutoffs from a fitted test. Later, longer states are proposed
    # even if every earlier depth failed: no false dead-support truncation.
    if kind not in ('pattern','layout') or not 1<D or not markers or len(markers)>=256:raise ValueError('invalid')
    bg=Background(base,order,markers);ev=makeevents(docs,bg);rr=[1.]*len(ev);trees={}
    totals=[];nb=0;ncomplete=sum(e[3] is not None for e in ev)
    for k in range(1,1+max((len(e[0]) for e in ev),default=0)):
        buckets=defaultdict(list)
        for i,(h,c,w,t,b) in enumerate(ev):
            if len(h)>=k:buckets[shape(h,k,kind)].append((i,ratios(h,c,w,t,b,k,bg,aliases=kind=='layout')))
        stage={};gain=0.;bits=0
        for z,obs in buckets.items():
            m,ts=(allocate_alias if kind=='layout' else allocate)([(rr[i],v) for i,v in obs if ev[i][3] is not None],D)
            if not ts:continue
            cand=[loc(m,ts,v,rr[i],D) for i,v in obs]
            g=math.fsum(math.log(v/rr[i]) for v,(i,_) in zip(cand,obs))
            bit=wirebits(k,z,m,ts,D,kind,markers)
            if g<=0 or (priced and g<=bit*math.log(2)):continue
            stage[z]={str(d):n for d,n in ts.items()};bits+=bit;gain+=g;nb+=1
            for new,(i,v) in zip(cand,obs):rr[i]=new
        if stage:trees[str(k)]=stage
        totals.append([k,len(buckets),len(stage),gain,bits])
    cp={'format':'pattern-open-name-v1','order':order,'markers':list(markers),'kind':kind,'D':D,'rows':trees}
    return cp,dict(events=len(ev),complete=ncomplete,rows=nb,fit_gain=math.fsum(math.log(x) for x in rr),approx_code_bits=sum(x[4] for x in totals),stages=totals)

def replay(cp,docs,base):
    bg=Background(base,cp['order'],cp['markers']);ev=makeevents(docs,bg)
    ks=sorted(map(int,cp['rows']));out=[]
    for h,c,w,term,mass in ev:
        p=1.
        for k in ks:
            if k>len(h):break
            ts=cp['rows'][str(k)].get(shape(h,k,cp['kind']))
            if ts:
                v=ratios(h,c,w,term,mass,k,bg,aliases=cp['kind']=='layout');ticks={int(d):n for d,n in ts.items()}
                p=loc(cp['D']-sum(ticks.values()),ticks,v,p,cp['D'])
        out.append(math.log(p))
    return out

def score(cp,doc,base):
    import raw_residual_specialist as R
    return math.fsum(math.log(p) for p in R.base_probs(base,cp['order'],doc))+math.fsum(replay(cp,[doc],base))

class Scorer:
    def __init__(self,cp,base):
        self.cp=cp;self.bg=Background(base,cp['order'],cp['markers']);self.ks=sorted(map(int,cp['rows']))
    def gain(self,h,c,w,term):
        r=1.;D=self.cp['D'];m=self.bg.weight(c,w,term is not None)
        for k in self.ks:
            if k>len(h):break
            a=self.cp['rows'][str(k)].get(shape(h,k,self.cp['kind']))
            if a:
                roles=ratios(h,c,w,term,m,k,self.bg,aliases=self.cp['kind']=='layout');q={int(d):n for d,n in a.items()}
                r=loc(D-sum(q.values()),q,roles,r,D)
        return math.log(r)
    def prefix(self,doc):
        # Committed source history, byte start/current context, partial word. No
        # learned gate affects segmentation or future memory. No lookahead.
        h=[];c=self.bg.BOS;cur=c;part=bytearray()
        for x in doc:
            cur=self.bg.nxt(cur,x)
            if x in self.bg.set:
                h.append((bytes(part),x));part.clear();c=cur
            else:part.append(x)
        return h,c,cur,bytes(part)
    def continuation(self,state,continuation):
        h,c,cur,pending=state;h=h.copy();part=bytearray(pending);p=0.
        if pending:p-=self.gain(h,c,pending,None)
        for x in continuation:
            p+=math.log(self.bg.dist(cur)[x]);cur=self.bg.nxt(cur,x)
            if x in self.bg.set:
                w=bytes(part);p+=self.gain(h,c,w,x);h.append((w,x));part.clear();c=cur
            else:part.append(x)
        if part:p+=self.gain(h,c,bytes(part),None)
        return p

    def distribution(self,state):
        """All 256 next bytes without candidate list or current unknown byte.
        Uses a losslessly signed expansion of a positive segment probability law;
        reference double. Raise rather than silently renormalize negative masses.
        """
        h,c,cur,w=state;D=self.cp['D'];bg=self.bg
        prior={};coeff={};A=1.
        for k in self.ks:
            if k>len(h):break
            ts=self.cp['rows'][str(k)].get(shape(h,k,self.cp['kind']))
            if not ts:continue
            qs={int(i):v for i,v in ts.items()};scale=1-sum(qs.values())/D;A*=scale
            coeff={u:x*scale for u,x in coeff.items()}
            fresh=qs.pop(0,0)/D
            if fresh:
                seen={x for x,m in h[-k:]}
                for x in seen:
                    if x not in prior:prior[x]=bg.weight(c,x)
                Z=1-math.fsum(prior[x] for x in seen)
                if Z<=0:raise ArithmeticError('complement cancellation')
                scale=fresh/Z;A+=scale
                for x in seen:coeff[x]=coeff.get(x,0.)-scale*prior[x]
            for d,n in qs.items():
                u=h[-d][0];coeff[u]=coeff.get(u,0.)+n/D
        prefix=bg.weight(c,w,False);p=bg.dist(cur);pred=[A*prefix*v for v in p];ends=0.
        for u,a in coeff.items():
            if u.startswith(w):
                if len(u)==len(w):ends+=a
                else:pred[u[len(w)]]+=a
        endmass=math.fsum(p[x] for x in bg.markers)
        for x in bg.markers:pred[x]+=ends*p[x]/endmass
        Z=math.fsum(pred)
        if min(pred)<0 or not Z>0:raise ArithmeticError('cancellation; fall back to positive prefix evaluation')
        return [x/Z for x in pred]
    def advance(self,state,x):
        h,c,cur,w=state;cur=self.bg.nxt(cur,x)
        return (h+[(w,x)],cur,cur,b'') if x in self.bg.set else (h,c,cur,w+bytes([x]))
