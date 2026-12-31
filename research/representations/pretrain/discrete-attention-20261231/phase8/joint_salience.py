"""Joint low-bit salience and emission from signed causal retrieval and an already normalized byte backbone."""
import math,numpy as np
from collections import defaultdict,Counter
from affix_edges import pb,baserows
from lexical_edges import var
def hists(cache,s):
    n=0;x=Counter();f=Counter()
    for (v,mark),z in cache.items():
        if not v.startswith(s):continue
        b=v[len(s)] if len(v)>len(s) else mark
        x[b]+=z;f[v[-1]]+=z;n+=z
    return n,x,f
def raw_rows(ds,rows,markers):
    D=set(markers);out=[]
    for doc in ds:
        allv=Counter();by=defaultdict(Counter);prev=None;s=b'';h=(256,256)
        for x in doc:
            a=hists(allv,s);b=hists(by.get(prev,{}),s) if prev is not None else (0,{},{});p=pb(rows,h,x)
            meta=None
            if b[0] and a[0]:
                v=defaultdict(float)
                for j,k in a[2].items():v[j]-=k/a[0]
                for j,k in b[2].items():v[j]+=k/b[0]
                if any(abs(z)>1e-13 for z in v.values()):meta=(h,dict(a[1]),dict(b[1]),v)
            out.append((x,p,a[1].get(x,0)/a[0] if a[0] else -1.,b[1].get(x,0)/b[0] if b[0] else -1.,meta))
            if x in D:
                if s:
                    allv[(s,x)]+=1
                    if prev is not None:by[prev][s,x]+=1
                    prev=s
                s=b''
            else:s+=bytes([x])
            h=(h[-1],x)
    return out
def gate(z):
    def val(k):return float(np.log1p((k/256)*z).sum())
    a,b=0,255
    while a<b:
        i=(a+b)//2
        if val(i+1)>val(i):a=i+1
        else:b=i
    return a
def backbone(rows,B,rates=None):
    x=np.array([r[0] for r in rows]);p=np.array([r[1] for r in rows]);logb=float(np.log(p).sum());ks=[]
    for j in (2,3):
        q=np.array([r[j] for r in rows]);m=q>=0;k=gate(q[m]/p[m]-1) if rates is None else rates[j-2];ks.append(k);p[m]+=k/256*(q[m]-p[m])
    C=[];Y=[]
    for i,z in enumerate(rows):
        if z[-1] is None:continue
        h,anyv,keyv,vc=z[-1];P=np.array([pb(B,h,y) for y in range(256)])
        for k,v in zip(ks,(anyv,keyv)):
            Z=sum(v.values());P*=1-k/256
            for y,n in v.items():P[y]+=k/256*(n/Z)
        assert abs(P[x[i]]-p[i])<1e-13
        vv=np.zeros(256)
        for f,v in vc.items():vv[f]=v
        yy=-P;yy[x[i]]+=1;C.append(vv);Y.append(yy)
    return np.array(C).reshape(-1,256),np.array(Y).reshape(-1,256),ks,dict(bytes=len(rows),base_loglik=logb,lexical_cache_loglik=float(np.log(p).sum()),active=len(C))
def enc_cost(ks):
    return sum(8*len(var(k))+(math.comb(256,k)-1).bit_length() for k in ks)+4*8
def fit(C,Y):
    if not len(C):return None,dict(active=0)
    K=C.T@Y;u,sv,v=np.linalg.svd(K,full_matrices=False);support=np.where(abs(C).sum(0)>1e-12)[0]
    oi=support[np.argsort(u[support,0],kind='stable')];oj=np.argsort(v[0,:],kind='stable')
    KS=K[np.ix_(oi,oj)].cumsum(0).cumsum(1);U=C[:,oi].cumsum(1);V=Y[:,oj].cumsum(1)
    best=None;bestn=0.;sc=0;pr=0;peak=0.
    for i in range(len(oi)-1):
        for j in range(255):
            # Exact complement equivalence, also for support-restricted salience (c has support here).
            A=oi[:i+1] if i+1<=len(oi)//2 else oi[i+1:];B=oj[:j+1] if j+1<=128 else oj[j+1:]
            nbits=enc_cost((len(A),len(B)));gain_upper=abs(KS[i,j]);peak=max(peak,gain_upper)
            if gain_upper<=bestn+nbits*math.log(2):pr+=1;continue
            # Both signed native amplitudes. Since concave in eta about 0, take sign of derivative.
            sign=1 if KS[i,j]>=0 else -1;h=sign*U[:,i]*V[:,j]
            for rate in (.25,.5,.75,1.):
                L=float(np.log1p(np.clip(rate*h,-1,1)).sum());sc+=1;net=L-nbits*math.log(2)
                if net>bestn:
                    bestn=net;sgn=sign*(-1 if i+1>len(oi)//2 else 1)*(-1 if j+1>128 else 1)
                    best=dict(A=list(map(int,sorted(A))),B=list(map(int,sorted(B))),eta=sgn*rate,raw_gain=L,net=net,bits=nbits)
    return best,dict(active=len(C),input_support=len(oi),sigma=float(sv[0]),frobenius=float(np.linalg.norm(K)),spectral_all_binary_upper_nats=float(sv[0]*math.sqrt(len(oi)*256)/4),spectral_rect_proposal_max_linear_upper=peak,exact_rate_evals=sc,skipped_rects=pr,numerical_row_zero=float(np.abs(K.sum(1)).max()),numerical_col_zero=float(np.abs(K.sum(0)).max()))
def score(C,Y,h):
    if h is None:return 0.
    return float(np.log1p(h['eta']*C[:,h['A']].sum(1)*Y[:,h['B']].sum(1)).sum())

def sample_one(draw_base,draw_positive_cue,draw_control_cue,in_A,in_B,eta,rng):
    """Exact in law for exact independent draw callbacks and exact Bernoulli(|eta|).
    rng() -> ideal U[0,1); machine users may supply fixed-point integer Bernoulli for dyadics.
    """
    x=draw_base()
    # Gate before the cue reads, so with probability 1−|eta| zero graph work.
    if eta==0 or rng()>=abs(eta):return x
    a=int(in_A(draw_positive_cue()))-int(in_A(draw_control_cue()))
    sign=(1 if eta>0 else -1)*a
    if sign==0 or (in_B(x)==(sign>0)):return x
    y=draw_base()
    return y if in_B(y)==(sign>0) else x

def spectral_sketch_row(k_positive,k_control,y,y_negative,table):
    # Four signed increments, exact expectation c(h)(e_y-P_h)^T under independent samples.
    for z,sg in ((k_positive,1),(k_control,-1)):
        table[z,y]+=sg;table[z,y_negative]-=sg
