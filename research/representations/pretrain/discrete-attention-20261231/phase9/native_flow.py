"""Proper heterogeneous proposal arbiter + sparse discrete full-raw-likelihood fitting. No Monte Carlo likelihood."""
import math,struct,time
import numpy as np
from collections import Counter,defaultdict
from joint_salience import baserows,hists,gate
from sample_transport import exact_back
from scipy.optimize import minimize
V=256; L2=math.log(2)
def prepare(ds,B,D):
 D=set(D);n=sum(map(len,ds));P=np.empty((n,V));C=np.zeros((n,V));xs=np.zeros(n,dtype=np.uint8);active=np.zeros(n,dtype=bool);cache={};i=0
 for raw in ds:
    tab=defaultdict(Counter);prev=None;s=b'';h=(256,256)
    for x in raw:
        if h not in cache:
            v,d=exact_back(B,h);cache[h]=np.array(v,dtype=float)/d
        P[i]=cache[h];xs[i]=x
        if prev is not None:
            n0,c,_=hists(tab.get(prev,{}),s)
            if n0:
                active[i]=True
                for j,z in c.items():C[i,j]=z/n0
        if x in D:
            if s:
                if prev is not None:tab[prev][s,x]+=1
                prev=s
            s=b''
        else:s+=bytes([x])
        h=(h[-1],x);i+=1
 return P,C,xs,active
def mix_data(X,r=None):
 P,C,x,a=X;t=np.arange(len(x));p=P[t,x];c=C[t,x]
 if r is None:r=gate(c[a]/p[a]-1)
 m=p.copy();m[a]+=(r/256)*(c[a]-p[a]);return m,r
def cats(X,mode):
 P,C,x,a=X
 # Outside cache Q always P. Drop those rows for arbiter; scores are relative to same full baseline.
 P=P[a];C=C[a];x=x[a];t=np.arange(len(x));p=P[t,x];c=C[t,x];groups=[np.where(x==j)[0] for j in range(V)]
 def grad(q):
    if mode=='base':return (c/q)@P-np.bincount(x,weights=p/q,minlength=V)
    if mode=='cache':return np.bincount(x,weights=c/q,minlength=V)-(p/q)@C
    out=np.zeros((V,V))
    for j,t in enumerate(groups):
        if not len(t):continue
        out[:,j]+=(c[t]/q[t])@P[t]
        out[j,:]-=(p[t]/q[t])@C[t]
    np.fill_diagonal(out,0);return out.ravel()
 def axis(i):
    if mode=='base':return None,P[:,i]*(c-(x==i))
    if mode=='cache':return None,C[:,i]*((x==i)-p)
    u,v=divmod(i,V)
    if u==v:return groups[u],np.zeros(len(groups[u]))
    a,b=groups[u],groups[v]
    return np.concatenate((a,b)),np.concatenate((-P[a,u]*C[a,v],P[b,u]*C[b,v]))
 return p,c,grad,axis
def wire(mode,entries):
    if not entries:return b''
    # 64k-1 possible nondiagonal pair keys. Root supplies common base rates.
    op={'base':1,'cache':2,'pair':3,'bias':4}[mode]
    return bytes([op])+len(entries).to_bytes(2,'big')+b''.join(k.to_bytes(2 if mode=='pair' else 1,'big')+bytes([v+128 if mode=='bias' else v]) for k,v in sorted(entries.items()))
def maxint(f,a,b):
    while a<b:
        k=(a+b)//2
        if f(k+1)>f(k):a=k+1
        else:b=k
    return a
def flow(X,r,mode,model=None):
    p,c,grad,axis=cats(X,mode);m=(1-r/256)*p+(r/256)*c;q=m.copy();time0=time.perf_counter()
    if model is not None:
        for i,v in model.items():
            t,A=axis(i);q[:]+=((v-r)/256)*A if t is None else 0
            if t is not None:q[t]+=((v-r)/256)*A
        return float(np.log(q/m).sum())
    bits=24 if mode=='pair' else 16;entries={};N=V*V if mode=='pair' else V;iters=0;scans=0
    while True:
        iters+=1;G=grad(q);U=np.maximum((255-r)*G,-r*G)/256-bits*L2
        for i,v in entries.items():U[i]=max((255-v)*G[i],-v*G[i],(r-v)*G[i]+256*bits*L2)/256
        # A sweep ordered by initial tangent; don't treat stale bounds as rigorous.
        order=np.argsort(-U,kind='stable');changed=False
        # Worklist = currently admissible single edits; later sweeps recompute bounds on all keys.
        for ii in order[U[order]>1e-9]:
            i=int(ii);old=entries.get(i,r);t,A=axis(i);qq=q if t is None else q[t];z=(A/qq)/256
            d=float(np.sum(z));bound=max((255-old)*d,-old*d,(r-old)*d+(bits*L2 if old!=r else 0))-(bits*L2 if old==r else 0)
            if bound<=1e-9:continue
            vals={old:0.}
            def obj(v):
                if v not in vals:vals[v]=float(np.log1p((v-old)*z).sum())
                return vals[v]
            top=maxint(obj,0,255)
            delta=lambda v:obj(v)+((old!=r)-(v!=r))*bits*L2
            best=max((old,r,top),key=delta);scans+=1
            if delta(best)>1e-9:
                if t is None:q+=(best-old)/256*A
                else:q[t]+=(best-old)/256*A
                if best==r:entries.pop(i,None)
                else:entries[i]=best
                changed=True
        if not changed:break
    gain=float(np.log(q/m).sum());blob=wire(mode,entries);net=gain-len(blob)*8*L2
    return dict(mode=mode,entries=entries if net>0 else {},gain=gain if net>0 else 0,wire_bytes=len(blob) if net>0 else 0,net=max(0.,net),search_iters=iters,exact_1d_calls=scans,seconds=time.perf_counter()-time0)
def mixed(X,r):
 P,C,x,a=X
 M=P.copy();M[a]=(1-r/256)*P[a]+r/256*C[a]
 return M,x
def biasfit(X,r,model=None):
    M,x=mixed(X,r);n=np.bincount(x,minlength=V);t=np.arange(len(x));base=M[t,x];w=np.ones(V);Z=np.ones(len(x))
    if model is not None:
        for i,v in model.items():w[i]=2.**(v/16)
        return float((np.log(w[x])-np.log(M@w)).sum())
    entries={};steps=0;t0=time.perf_counter()
    while True:
        change=False;steps+=1
        G=n-w*((1/Z)@M);order=np.argsort(-np.abs(G),kind='stable')
        for ii in order:
            i=int(ii);old=entries.get(i,0);p=M[:,i]*w[i]/Z;vals={old:0.}
            def obj(v):
                if v not in vals:
                    h=(v-old)*L2/16;vals[v]=n[i]*h-float(np.log1p(np.expm1(h)*p).sum())
                return vals[v]
            top=maxint(obj,-128,127);delta=lambda v:obj(v)+((old!=0)-(v!=0))*16*L2
            val=max((old,0,top),key=delta)
            if delta(val)>1e-9:
                ww=2.**(val/16);Z+=(ww-w[i])*M[:,i];w[i]=ww
                if val:entries[i]=val
                else:entries.pop(i,None)
                change=True
        if not change:break
    gain=float((np.log(w[x])-np.log(Z)).sum());b=wire('bias',entries)
    def f(u):
        ww=np.exp(u);zz=M@ww
        return float(np.log(zz).sum()-n@u),ww*((1/zz)@M)-n
    opt=minimize(f,np.zeros(V),method='L-BFGS-B',jac=True,bounds=[(-20.,20.)]*V,options={'maxiter':250,'ftol':1e-11})
    return dict(mode='bias',entries=entries if gain>len(b)*8*L2 else {},gain=gain,wire_bytes=len(b),net=max(0.,gain-len(b)*8*L2),steps=steps,seconds=time.perf_counter()-t0,dense_u=opt.x.tolist(),dense_train_gain=-float(opt.fun),dense_converged=bool(opt.success),dense_max_abs_grad=float(max(abs(opt.jac))))
