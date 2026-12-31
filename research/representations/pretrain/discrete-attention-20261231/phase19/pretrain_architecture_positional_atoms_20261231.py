"""Relative raw-position atom estimation. Requires WBX1 definitions in positional_background."""
import struct,math
import numpy as np
def packpos(w):
    if not w:return b''
    a=bytearray(b'PRA1'+vb(len(w)))
    for (mode,d),z in sorted(w.items()):a+=vb(2*(d-1)+mode)+bytes([z])
    return bytes(a)
def unpackpos(bb):
    if not bb:return {}
    if bb[:4]!=b'PRA1':raise ValueError('pos header')
    it=iter(bb[4:])
    def u():
        x=b=0
        for v in it:
            x|=(v&127)<<b
            if v<128:return x
            b+=7
        raise ValueError('truncation')
    n=u();w={}
    for _ in range(n):
        j=u();e=(j%2,j//2+1);z=next(it)
        if not z or e in w:raise ValueError('duplicate/zero atom')
        w[e]=z
    if any(True for _ in it) or sum(w.values())>=256:raise ValueError('tickets')
    return w
def atom(raw,b,page,key,cut=None):
    # cut sends kernel mass at age >cut to BG; fixed-weight ablation, no refitting.
    mode,d=key;x=np.frombuffer(raw,'uint8').reshape(-1,page);B=b.reshape(x.shape)
    if cut is not None and d>cut:return b.copy()
    if not mode:
        z=B.copy();z[:,d:]=(x[:,d:]==x[:,:-d]);return z.ravel()
    out=B.copy();lim=(page-1)//d
    if cut is not None:lim=min(lim,cut//d)
    # geometric: no contribution beyond 1074th lag can alter an individually materialized binary64 coefficient.
    m=np.minimum(np.arange(page)//d,lim);out*=np.exp2(-m.astype(float))
    for k in range(1,min(1074,lim)+1):
        h=k*d;out[:,h:]+=np.ldexp(1.,-k)*(x[:,h:]==x[:,:-h])
    return out.ravel()
def gradients(raw,b,q,P):
    X=np.frombuffer(raw,'uint8').reshape(-1,P);Q=q.reshape(X.shape);sq=2*P
    # support-restricted raw alphabet per page and Fourier norm for linear-lag correlation
    spec=np.zeros(sq//2+1,dtype=complex)
    for x,pr in zip(X,Q):
        for y in np.unique(x):
            v=(x==y)
            spec+=np.fft.rfft(v/pr,sq)*np.conj(np.fft.rfft(v,sq))
    s=np.fft.irfft(spec,sq)[:P];br=(b/q).reshape(-1,P).sum(axis=0)
    f=s-np.cumsum(br[::-1])[::-1];f[0]=0
    h=np.zeros(P)
    for n in range(1,min(P,1075)):
        length=(P-1)//n
        h[1:1+length]+=np.ldexp(1.,-n)*f[n::n]
    return np.stack([f,h])
def mixture(raw,b,page,w,cut=None):
    out=b*((256-sum(w.values()))/256)
    for k,z in sorted(w.items()):out+=atom(raw,b,page,k,cut)* (z/256)
    return out
def actions(a,one):
    yield from ((i,int(np.argmax(a[i,1:]))+1) for i in range(1 if one else 2))
def fitpos(raw,b,P,one=False,seed=None):
    w=dict(seed or {});q=mixture(raw,b,P,w);L=float(np.log(q).sum());log=[];cache={};steps=0
    while True:
        F=gradients(raw,b,q,P);top=set(actions(F,one))|set(w)|{None}
        H=lambda j:0. if j is None else F[j]
        # Minimal one-per-mode proposal first; if rejected, this is NOT an exhaustive optimum.
        # Gradient counts all delays, so the independent FW certificate covers also unproposed ones.
        def get(j):
            if j is None:return b
            if j not in cache:cache[j]=atom(raw,b,P,j)
            return cache[j]
        best=None;price=len(packpos(w));base=256-sum(w.values())
        for j in sorted(top,key=lambda k:(-1,0) if k is None else k):
            for src,n in [(None,base-1)]+list(w.items()):
                if j==src or n<=0:continue
                f=(get(j)-get(src))/q/256
                left,right=0,n
                while right-left>1:
                    mid=(left+right)//2
                    if (f/(1+mid*f)).sum()>0:left=mid
                    else:right=mid
                for k in sorted({1,left,right,n}):
                    if k<1:continue
                    v=w.copy()
                    if j is not None:v[j]=v.get(j,0)+k
                    if src is not None:
                        v[src]-=k
                        if not v[src]:del v[src]
                    # direct, stable evaluated mixture under positive common base reserve
                    trial=q+(get(j)-get(src))*(k/256)
                    if np.any(trial<=0):trial=mixture(raw,b,P,v)
                    new=float(np.log(trial).sum()-math.log(2)*8*(len(packpos(v))-price)-L)
                    if new>0 and (best is None or new>best[0]):best=(new,v,j,src,k)
        if best is None:break
        _,w,j,src,k=best;q=mixture(raw,b,P,w);L=float(np.log(q).sum());steps+=1
        log.append(dict(move=[src,j,k],net_step=best[0],nll=-L))
    # F is the gradient relative to the base law; constrained continuous simplex with b >= 1/256.
    ub=255/256*max(0,float(F[:1 if one else 2].max()))-sum(z/256*float(F[k]) for k,z in w.items())
    return w,dict(steps=steps,trace=log,raw_nats=-L,wire=len(packpos(w)),fw_gap_float_nats=ub,
                  weights=[[i,d,z] for (i,d),z in sorted(w.items())],whex=packpos(w).hex())
