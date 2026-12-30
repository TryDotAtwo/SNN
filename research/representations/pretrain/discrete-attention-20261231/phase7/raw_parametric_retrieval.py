"""Open-name suffix retrieval with train-selected literal vs parameterized representation.
Positive exact-string arithmetic in event traces; numerical log-likelihood fit. No answer mask.
"""
import math,collections,itertools,time,sys,json,base64,struct
import numpy as np
from record_fold import bgtrain,trace_bg,bgp
from record_fold_deploy import ladd
from raw_orbit_pointer import pieces
def events(doc,mask):
    return list(pieces(doc,frozenset(mask)))
# threshold is the minimum exposure count for a static token. 0 means wholly literal.
# In the compiled inference API fixed vocabulary membership replaces freq threshold.
def pairs_at(seq,t,freq):
    cur=seq[t] if t<len(seq) else None;offers=[]
    for j in range(1,t):
        # Most recent aligned position first; no future token or marker in membership.
        m={};inv={};q=0;need=0;trail=[]
        target,mark=seq[j]
        for h in range(1,j+1):
            a,ma=seq[j-h];b,mb=seq[t-h]
            if ma!=mb or (not a)!=(not b):break
            if a!=b:
                if not a:break
                need=max(need,1+freq.get(a,0),1+freq.get(b,0))
            if (a in m and m[a]!=b) or (b in inv and inv[b]!=a):break
            m[a]=b;inv[b]=a
            u=m.get(target,None);z=(target,mark) if u is None else (u,mark)
            # Retain last (longest) valid suffix at each affordability threshold.
            v=(need,h,z,u is not None,z!=(target,mark))
            if trail and trail[-1][0]==need:trail[-1]=v
            else:trail.append(v)
        if trail:offers.append(trail)
    return offers
def resolve(offers,tspec):
    out={}
    for th in tspec:
        depth=0;src=[]
        for tr in offers:
            # each trail small in practice; last endpoint meeting required thaw bound.
            for need,h,z,bound,renamed in reversed(tr):
                if need<=th:
                    if h>depth:depth=h;src=[]
                    if h==depth:src.append((z,bound,renamed))
                    break
        out[th]=src
    return out
def ratio_for(src,target,p,restriction):
    if restriction=='bound':src=[x for x in src if x[1]]
    if not src:return 1.,False,0,0
    w,ma=target
    def hit(y):
        a,b=y
        return (a==w and b==ma) if ma is not None else (a+bytes((b,))).startswith(w)
    n=len(src);h=sum(hit(y) for y,_,_ in src);mh=sum(hit(y) and ren for y,_,ren in src)
    return (h/n)/p,True,sum(ren for y,_,ren in src),mh
def data(docs,bg,mask,freq,tspec):
    modes=[(th,act) for th in tspec for act in (('literal',) if th==0 else ('bound','copy'))]
    per={k:[] for k in modes};stats={k:[0,0,0,0] for k in modes};cost=[0,0,0]
    for d in docs:
        rr=events(d,mask);lp=trace_bg(bg,d);off=0
        for t,r in enumerate(rr):
            n=len(r[0])+(r[1] is not None);pp=math.exp(math.fsum(lp[off:off+n]));off+=n
            offers=pairs_at(rr,t,freq);sol=resolve(offers,tspec)
            cost[0]+=t;cost[1]+=sum(len(x) for x in offers);cost[2]+=1
            for th,act in modes:
                rho,used,m,mhit=ratio_for(sol[th],r,pp,act);per[th,act].append(rho)
                a=stats[th,act];a[0]+=used;a[1]+=m>0;a[2]+=mhit>0;a[3]+=rho>0 and used
    return {k:np.array(v) for k,v in per.items()},stats,cost
def wire(mask,stat,action,rate,prec):
    if not rate:return b''
    # Explicit byte selector: literal baseline no dictionary, all dynamic dictionary length zero;
    # learned anchor list length and each literal size have self-delimiting framing.
    action={'literal':0,'bound':1,'copy':2}[action];D=sorted(mask);w=bytearray(b'PS1'+bytes([action,prec,len(D)-1])+bytes(D))
    w+=rate.to_bytes((prec+7)//8,'big')
    def var(n):
        z=bytearray()
        while n>=128:z.append((n&127)|128);n>>=7
        z.append(n);return z
    w+=var(len(stat))
    for x in sorted(stat):w+=var(len(x))+x
    return bytes(w)
def best_rate(ratio,mask,stat,act):
    # True concave relaxed likelihood; evaluate only the at-most-two dyadics bracketing
    # its maximizer for each precision, compare shipped wire bytes rather than float parameter.
    r=ratio-1.;gain=lambda x:float(np.log1p(x*r).sum());best=(0.,0.,b'',0,0)
    if r.sum()<=0:return best
    hi=np.nextafter(1.,0.);lo=0.
    for _ in range(sys.float_info.mant_dig+1):
        u=(lo+hi)/2
        if u==lo or u==hi:break
        if np.sum(r/(1+u*r))>0:lo=u
        else:hi=u
    opt=(hi+lo)/2
    if opt>=1.:opt=np.nextafter(1.,0.)
    top=math.inf if (not np.isfinite(gain(opt))) else gain(opt)
    for k in range(1,sys.float_info.mant_dig):
        D=1<<k;jmin=max(1,min(D-1,int(opt*D)))
        minlen=len(wire(mask,stat,act,1,k))
        # No rate precision is pruned from a numerical approximation to the continuous maximum.
        # Near-optimal dyadic neighbors are numerical candidates, not an outward exact optimizer.
        for j in {jmin,min(D-1,jmin+1)}:
            w=wire(mask,stat,act,j,k);g=gain(j/D);net=g-8*math.log(2)*len(w)
            if net>best[0]:best=(net,g,w,j,k)
    return best
def fit(docs,bg,mask):
    freq=collections.Counter(w for d in docs for w,m in events(d,mask) if w)
    th=[0]+sorted({1+v for v in freq.values()})
    A,S,C=data(docs,bg,mask,freq,th);best={};allmeta=[]
    for (t,a),R in A.items():
        st=() if a=='literal' else tuple(w for w,c in freq.items() if c>=t)
        net,g,w,j,k=best_rate(R,mask,st,a);row=(net,g,w,[j,k],t,a)
        allmeta.append([t,a,net,g,len(w),S[t,a]])
        key='literal' if a=='literal' else 'active'
        if key not in best or row[0]>best[key][0]:best[key]=row
    return freq,best,allmeta,C
