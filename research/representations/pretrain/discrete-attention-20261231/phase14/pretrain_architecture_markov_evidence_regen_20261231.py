"""Regenerate deterministic h using bit-exact integer transfer; keep actual full startup/work and wire separate."""
import time,numpy as np,math
from pretrain_architecture_finite_actions_20261231 import var,L2
from pretrain_architecture_fiber_growth_20261231 import route_bits
from pretrain_architecture_markov_evidence_geometry_20261231 import kernels,trace,geometry,proposal
from pretrain_architecture_markov_evidence_20261231 import scale,endpoint,steps,gains,pchoice,elaw
def packgen(B,mask,q,p,b,it,static=False):
 live=[i for i,x in enumerate((255-p,p)) if x]
 return (b'MGS1' if static else b'MEG1')+var(len(B))+B+bytes([q,p])+route_bits(mask)+bytes([b])+bytes(it[i] for i in live)
def compile1(M,b):
 m=len(M);limit=(1<<b)-1;h=np.ones(m,np.int64);best=None;seen=set();clock=time.perf_counter()
 for i in range(256):
    key=h.tobytes()
    if key in seen:break
    seen.add(key);g=M@h;assert g.min()>0;r=g/h;lo=int(r.argmin());hi=int(r.argmax())
    # Check extrema by exact products in int64 (bounded by 65536*255*(2^16-1)^2). Float used only as initial hint.
    while (g*h[lo]<g[lo]*h).any():lo=int(np.nonzero(g*h[lo]<g[lo]*h)[0][0])
    while (g*h[hi]>g[hi]*h).any():hi=int(np.nonzero(g*h[hi]>g[hi]*h)[0][0])
    num=int(g[hi])*int(h[lo]);den=int(g[lo])*int(h[hi])
    if best is None or num*best[1]<den*best[0]:best=(num,den,i,h.copy())
    v=g.max();h=np.maximum(1,(2*limit*g+v)//(2*v))
 return best[3],best[2],len(seen)
def fitgen(ds,F,P,B):
 tape=trace(ds,F);G=geometry(ds,F,P,tape);props=proposal(G);N=sum(map(len,ds));Tn=np.rint(G['T']*65536).astype(np.int64)
 best=(0.,B,None);pure=(0.,B,None);unpriced=None;nreplay=0;compiled=0;best_nonoff=None
 for mask,q,C,fisher in props:
    a=kernels(F,P,mask);An=np.rint(a*65536).astype(np.int64);step=steps(mask,tape);per={}
    for b in (8,16):
        HH=[];II=[]
        for num,den in ((256-q,q),(q,256-q)):
            M=Tn*den+(num-den)*An;h,i,count=compile1(M,b);HH.append(h);II.append(i);compiled+=count
        HH=np.array(HH);sc=scale(G['T'],a,q,HH);Z=endpoint(sc,tape,step[2]);eps=np.abs(sc[-1]).max(1)
        for p in set((0,255,pchoice(Z))):
            typ='mix' if p not in (0,255) else ('positive' if p else 'negative');live=[i for i,x in enumerate((255-p,p)) if x]
            cp=packgen(B,mask,q,p,b,II);ep=float(elaw(Z,p));err=float(eps[live].max());lb=ep-N*err-8*L2*(len(cp)-len(B))
            # Tie = sequentially first lowest native width; startup vs footprint exposed downstream.
            if typ not in per or lb>per[typ][0]:per[typ]=(lb,p,cp,sc,b,II[:],ep,err)
    for typ,(lb,p,cp,sc,b,II,ep,eps) in per.items():
        ll=float(gains(sc,p,tape,step).sum());nreplay+=1;paid=ll-8*L2*(len(cp)-len(B))
        if abs(ep-ll)>N*eps+1e-7:raise ValueError('harmonic defect')
        rec=dict(train_gain=ll,priced_gain=paid,wire=len(cp),feature_bytes=int(mask.sum()),tilt=q,prior=p,precision_bits=b,iterations=II,harmonic_eps=eps,endpoint_gain=ep,guarantee_radius=N*eps,curvature=C,stationary_variance=fisher)
        if best_nonoff is None or paid>best_nonoff['priced_gain']:best_nonoff=rec
        if unpriced is None or ll>unpriced['train_gain']:unpriced=rec
        if paid>best[0]:best=(paid,cp,rec)
        if typ!='mix' and paid>pure[0]:pure=(paid,cp,rec)
 return best,pure,dict(seed_prop_count=len(props),true_replays=nreplay,potential_vectors_tried=compiled,top_curvature=G['top'],base_states=len(F),train_bytes=N,documents=len(ds),best_nonoff=best_nonoff,highest_unpriced=unpriced)
