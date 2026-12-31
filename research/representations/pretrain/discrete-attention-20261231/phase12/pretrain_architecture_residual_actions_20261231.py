"""Code-priced learning of reusable discrete input actions conditional on a strong raw suffix law."""
import math, numpy as np,time
from collections import defaultdict
from pretrain_architecture_finite_actions_20261231 import var,emitwire,opwire,pack,trace,L2
from pretrain_architecture_finite_actions_suffix_20261231 import fit as fit_suffix
from pretrain_architecture_residual_actions_codec_20261231 import Model
def suffixwire(model):
 p,T=model;row=lambda z:emitwire(np.rint((np.exp(z)*65536-1)/256).astype(np.uint8))
 return b'SFX1'+row(p)+len(T).to_bytes(2,'little')+b''.join(var(len(k))+k+row(v) for k,v in sorted(T.items()))
def statewire(F):
 e=np.zeros((F.shape[1],256),np.uint8);e[:,0]=255
 return pack(F,e)
def wire(B,F,E):
 f=statewire(F);s,y=np.nonzero(E)
 return b'RAC1'+var(len(B))+B+var(len(f))+f+var(len(s))+b''.join(var(int(i))+bytes([int(j),127+int(E[i,j])]) for i,j in zip(s,y))
def rawctx(raw,B,width):
 b=Model(B);c=[]
 for t,x in enumerate(raw):
    if t%width==0:b.reset()
    c.append(b.ctx());b.observe(x)
 return np.array(c,dtype=int),np.array(b.P)/65536
def counts(S,x,c,m,C):
 n=np.bincount(S*256+x,minlength=m*256).reshape(m,256);d=np.bincount(S*C+c,minlength=m*C).reshape(m,C)
 return n,d
def lgz(E,P):return np.log(np.exp2(E.astype(float))@P.T)
def gain(n,d,E,P):return float(L2*(n*E).sum()-(d*lgz(E,P)).sum())
def opt(n,d,P,init=None):
 """Independent readout rows. Scored proposals: unit changes, shrink to 0, observed-vs-predicted odds jump. Not global MLE."""
 E=np.zeros(n.shape,np.int16) if init is None else init.copy()
 for st,ni in enumerate(n):
    alive=d[st]>0
    if not alive.any():E[st]=0;continue
    F=P[alive];v=d[st,alive];T=v.sum();prior=8*L2*(2+len(var(st)))
    while 1:
        w=np.exp2(E[st].astype(float));q=F*w; q/=q.sum(1)[:,None];exp=v@q
        # Proposed odds jump from pooled one-vs-rest counts, not an exact stationary condition under varying contexts.
        a=np.clip(ni,0,T);target=np.log2((a+.5)/(T-a+.5))-np.log2((exp+.5)/(T-exp+.5))
        opts=(np.ones(256,int),-np.ones(256,int),np.rint(target).astype(int),-E[st])
        best,g0=0.,None
        for diff in opts:
            dest=np.clip(E[st]+diff,-127,127);move=dest-E[st]
            # logaddexp of complementary probability and moved mass; positive finite model.
            with np.errstate(divide='ignore',invalid='ignore'):
                ds=ni*move*L2-v@np.logaddexp(np.log1p(-np.minimum(q,1.)),np.log(q)+move*L2)
            ds-=prior*((dest!=0).astype(int)-(E[st]!=0).astype(int));i=int(np.argmax(ds))
            if ds[i]>best+1e-8:best=float(ds[i]);g0=(i,int(dest[i]))
        if g0 is None:break
        i,j=g0;E[st,i]=j
 return E
def proposals(F,S,E,c,x,P,width):
 m=F.shape[1];C=len(P);ok=np.arange(1,len(x))%width!=0;a=x[:-1][ok];u=S[:-1][ok];y=x[1:][ok];cc=c[1:][ok]
 V=np.bincount((a*m+u)*256+y,minlength=256*m*256).reshape(256,m,256)
 D=np.bincount((a*m+u)*C+cc,minlength=256*m*C).reshape(256,m,C)
 U=(V@(E.astype(float).T))*L2 - D@lgz(E,P).T;g=defaultdict(list)
 for i,z in enumerate(F):g[tuple(z)].append(i)
 used=set()
 for groups in (list(g.values()),[[int(a)] for a in np.unique(x)]):
    orders=[]
    for X in groups:
        h=U[X].sum(0);old=F[X[0]];new=np.argmax(h,1);dg=h[np.arange(m),new]-h[np.arange(m),old];new[dg<1e-9]=old[dg<1e-9]
        if dg.sum()>1e-8:orders.append((-float(dg.sum())/(len(opwire(new))+len(X)),tuple(X),new))
    z=F.copy()
    for _,X,new in sorted(orders,key=lambda p:(p[0],p[1])):
        z[list(X)]=new;t=z.tobytes()
        if t not in used:used.add(t);yield z.copy()
def report(raw,B,F,E,width=4096):
 c,P=rawctx(raw,B,width);x=np.frombuffer(raw,np.uint8).astype(np.int64);S=trace(raw,F,width);l0=np.log(P[c,x]);r=E[S,x]*L2-lgz(E,P)[S,c]
 D=Model(B).D;cs=np.zeros_like(S)
 for j in range(D,0,-1):
    t=np.arange(j,len(x));ok=t%width>=j;t=t[ok];cs[t]=F[x[t-j],cs[t]]
 r2=E[cs,x]*L2-lgz(E,P)[cs,c]
 return dict(n=len(raw),ll=float(l0.sum()+r.sum()),suffix_ll=float(l0.sum()),d_truncated_ll=float(l0.sum()+r2.sum()),d=D,states_differ=int((S!=cs).sum()),residual_nat=float(r.sum()))
def fit(raw,cap,seedF,prevF,width=4096,seconds=90):
 st=time.perf_counter();sm,ss=fit_suffix(raw,cap,width);B=suffixwire(sm);assert len(B)==ss['wire'];x=np.frombuffer(raw,np.uint8).astype(np.int64)
 c,P=rawctx(raw,B,width);base=float(np.log(P[c,x]).sum());C=len(P);off=base-len(B)*8*L2
 def found(F,init=None,S=None):
    if S is None:S=trace(raw,F,width)
    n,d=counts(S,x,c,F.shape[1],C);E=opt(n,d,P,init);blob=wire(B,F,E);g=gain(n,d,E,P);return (base+g-8*L2*len(blob),base+g,F.copy(),E,S,blob)
 inputs=[found(seedF),found(prevF)]
 best=max(inputs,key=lambda z:z[0]);trial=0;history=[];reason='proposal_exhausted';candidate_scored=0
 while time.perf_counter()-st<seconds:
    inc=best;bestF=None;bestS=None;bestP=best[0];F,E=best[2:4]
    for zz in proposals(F,best[4],E,c,x,P,width):
        if time.perf_counter()-st>seconds:reason='time_cap';break
        S=trace(raw,zz,width);n,d=counts(S,x,c,zz.shape[1],C);g=gain(n,d,E,P);z=base+g-8*L2*len(wire(B,zz,E));trial+=1
        if z>bestP+1e-8:bestF=zz;bestS=S;bestP=z
    if bestF is None:break
    zz=found(bestF,E,bestS);candidate_scored+=1
    if zz[0]<=best[0]+1e-8:break
    best=zz;history.append((zz[0],zz[1],len(zz[-1])))
 if time.perf_counter()-st>=seconds:reason='time_cap'
 picked=best[0]>off
 return B,(best[-1] if picked else B),inputs[0][-1],dict(seconds=time.perf_counter()-st,base=base,base_bytes=len(B),base_suffix=ss,seed_priced=inputs[0][0],seed_gain=inputs[0][1]-base,seed_bytes=len(inputs[0][-1]),donor_priced=inputs[1][0],donor_gain=inputs[1][1]-base,donor_bytes=len(inputs[1][-1]),selected=picked,full_bytes=(len(best[-1]) if picked else len(B)),full_ll=(best[1] if picked else base),residual_positions=int((best[3]!=0).sum()),whole_replay_proposals=trial,accepted=history,reason=reason,states=F.shape[1] if trial else best[2].shape[1])
