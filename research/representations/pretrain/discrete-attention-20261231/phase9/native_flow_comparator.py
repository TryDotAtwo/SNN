"""Two proper normalized categorical source experts; train coordinate optima with a concavity-envelope grid search."""
import numpy as np,math,time
from native_flow import mix_data,L2
def sourcecat(X,rate,mode='source',mdl=True,model=None):
    P,C,x,a=X;P=P[a];C=C[a];x=x[a];idx=np.arange(len(x));r=rate/256;p=P[idx,x];c=C[idx,x];m=(1-r)*p+r*c
    H=C if mode=='source' else C-P
    if model is not None:
        # Efficient direct reconstruction: positive full-law interpolation update (incl. shared P floor).
        d=np.zeros(256)
        for key,val in model.items():d[int(key)]=(val-rate)/256
        N=m+d[x]*H[idx,x];Z=1+H@d
        return float(np.log(N/(Z*m)).sum())
    N=m.copy();Z=np.ones(len(x));npar={};sweeps=0;neval=0;t0=time.perf_counter()
    while True:
        sweeps+=1;changed=False
        grad=np.bincount(x,weights=H[idx,x]/N,minlength=256)-((1/Z)@H)
        order=np.argsort(-np.abs(grad),kind='stable')
        for j in order:
            j=int(j);old=npar.get(j,rate);row=H[:,j];at=(x==j)&(row!=0);active=row!=0
            if not np.any(active):continue
            sn=row[at]/N[at]/256;sz=row[active]/Z[active]/256
            av={old:0.};bv={old:0.}
            def A(v):
                if v not in av:av[v]=float(np.log1p((v-old)*sn).sum())
                return av[v]
            def B(v):
                if v not in bv:bv[v]=float(np.log1p((v-old)*sz).sum())
                return bv[v]
            raw=lambda v:A(v)-B(v)
            cost=16*L2*mdl
            objective=lambda v:raw(v)-(v!=rate)*cost
            best=max((old,rate),key=objective);best_val=objective(best)
            q=[(0,255)]
            while q:
                l,u=q.pop();v=(l+u)//2
                for k in {l,u,v}:
                    val=objective(k)
                    if val>best_val+1e-10:best_val=val;best=k
                if u-l<=2:continue
                slope=float((sn/(1+(v-old)*sn)).sum())
                ub=max(A(v)+(l-v)*slope-B(l),A(v)+(u-v)*slope-B(u))
                # Treat the one no-price distinguished state (rate) separately. It was already evaluated.
                if ub-cost<=best_val+1e-10:continue
                q.extend([(l+1,v-1),(v+1,u-1)])
            neval+=len(av)+len(bv)
            if best!=old and best_val>objective(old)+1e-9:
                d=(best-old)/256;Z+=d*row;N[at]+=d*row[at]
                if best==rate:npar.pop(j,None)
                else:npar[j]=best
                changed=True
        if not changed:break
    gain=float(np.log(N/(Z*m)).sum());b=3+2*len(npar) if npar else 0;net=gain-b*8*L2*mdl
    return dict(entries=npar if net>0 else {},gain=gain,net=max(0.,net),wire_bytes=b,sweeps=sweeps,evals=neval,seconds=time.perf_counter()-t0)
