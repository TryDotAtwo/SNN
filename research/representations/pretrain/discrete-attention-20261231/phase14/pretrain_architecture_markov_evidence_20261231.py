"""Learn/verify a raw native integer evidence register and properly normalized approximate-h Doob mixture."""
import math,numpy as np,scipy.special as ss
from pretrain_architecture_finite_actions_20261231 import var,L2
from pretrain_architecture_fiber_growth_20261231 import route_bits
from pretrain_architecture_markov_evidence_geometry_20261231 import trace,geometry,proposal,kernels,PF
def packev(B,m,q,p,H):
 live=[i for i,x in enumerate((255-p,p)) if x];z=np.asarray(H)[live].astype(int).ravel().tolist()
 bits=max(z).bit_length() if max(z)>1 else 0
 I=sum(int(a)<<(bits*i) for i,a in enumerate(z)) if bits else 0
 return b'MEV1'+var(len(B))+B+bytes([q,p])+route_bits(m)+bytes([bits])+I.to_bytes((bits*len(z)+7)//8,'little')
def scale(T,A,q,H):
 u1=q/(256-q);u=np.array([1/u1,u1]);h=np.asarray(H,float);z=np.stack([((T+(v-1)*A)@k)/k for v,k in zip(u,h)]);lam=(z.min(1)+z.max(1))/2
 return np.log(u),np.log(h),np.log(lam),np.log(z/lam[:,None])
def steps(mask,tape):
 X,S,Y,t,ids,rawN,end=tape;hits=mask[X].astype(int);pre=np.r_[0,np.cumsum(hits)[:-1]]
 n=pre-pre[np.arange(len(t))-t];return hits,n,rawN@mask
def endpoint(sc,tape,docK):
 X,S,Y,t,ids,N,ends=tape;u,h,l,r=sc;return docK[None,:]*u[:,None]+h[:,ends]-h[:,0,None]-N.sum(1)[None,:]*l[:,None]
def elaw(Z,p):
 if p==0:return Z[0].sum()
 if p==255:return Z[1].sum()
 return np.logaddexp(Z[0]+math.log1p(-p/255),Z[1]+math.log(p/255)).sum()
def pchoice(Z):
 lo=0;hi=255
 while lo<hi:
    m=(lo+hi)//2
    if elaw(Z,m+1)>elaw(Z,m):lo=m+1
    else:hi=m
 return lo
def gains(sc,p,tape,step,D=None):
 X,S,Y,t,ids,rawN,end=tape;hits,n,docK=step;u,h,l,r=sc;start=np.zeros(len(X),int);age=t
 if D is not None:
    age=np.minimum(t,D);i=np.arange(len(t))-age;start=S[i];n=n-n[i]
 ratio=u[:,None]*hits+h[:,Y]-h[:,S]-l[:,None]
 if p in (0,255):
    k=int(p==255);return ratio[k]-r[k,S]
 g=np.array([math.log1p(-p/255),math.log(p/255)])[:,None]+u[:,None]*n+h[:,S]-h[:,start]-l[:,None]*age
 return np.logaddexp(g[0]+ratio[0],g[1]+ratio[1])-np.logaddexp(g[0]+r[0,S],g[1]+r[1,S])
def fit(ds,F,P,B):
 tape=trace(ds,F);G=geometry(ds,F,P,tape);props=proposal(G);N=sum(map(len,ds));best=(0.,B,None);pure=(0.,B,None);nreplay=0;bitsT=[];scs=[]
 for mask,q,C,fisher in props:
    a=kernels(F,P,mask);u=q/(256-q);hs=np.stack([PF(G['T'],a,z)[1] for z in (1/u,u)]);step=steps(mask,tape);per={};used=set()
    for bits in range(0,17):
        hs0=np.ones_like(hs,int) if bits==0 else np.maximum(1,np.rint(hs/hs.max(1)[:,None]*(2**bits-1))).astype(int)
        # Gauge invariance: scale each complete component by its integer common divisor.
        H=hs0//np.gcd.reduce(hs0,axis=1)[:,None];key=H.tobytes()
        if key in used:continue
        used.add(key);sc=scale(G['T'],a,q,H);Z=endpoint(sc,tape,step[2]);eps=np.abs(sc[-1]).max(1)
        pm=pchoice(Z)
        for p in set((0,255,pm)):
            typ='mix' if p not in (0,255) else ('positive' if p else 'negative');live=[i for i,x in enumerate((255-p,p)) if x]
            cp=packev(B,mask,q,p,H);ep=float(elaw(Z,p));err=float(eps[live].max());lb=ep-N*err-8*L2*(len(cp)-len(B))
            if typ not in per or lb>per[typ][0]:per[typ]=(lb,p,cp,sc,H.copy(),ep,err)
    for typ,(lb,p,cp,sc,H,ep,eps) in per.items():
        ll=float(gains(sc,p,tape,step).sum());nreplay+=1
        if abs(ep-ll)>N*eps+1e-7:raise ValueError('Approximate harmonic defect exceeded')
        paid=ll-8*L2*(len(cp)-len(B));rec=dict(train_gain=ll,priced_gain=paid,wire=len(cp),feature_bytes=int(mask.sum()),tilt=q,prior=p,potential_max=int(H.max()),harmonic_eps=eps,endpoint_gain=ep,guarantee_radius=N*eps,curvature=C,stationary_variance=fisher)
        if paid>best[0]:best=(paid,cp,rec)
        if typ!='mix' and paid>pure[0]:pure=(paid,cp,rec)
 # Fresh same-components recalibration; exact complete static likelihood (its prior may differ from posterior base).
 return best,pure,dict(seed_prop_count=len(props),true_replays=nreplay,top_curvature=G['top'],base_states=len(F),train_bytes=N,documents=len(ds))
