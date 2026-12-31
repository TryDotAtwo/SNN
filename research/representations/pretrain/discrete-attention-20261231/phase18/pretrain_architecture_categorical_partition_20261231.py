"""Causal exact all-merge representation optimizer (FP selection, integer deployment)."""
import math,numpy as np,time
from pretrain_architecture_categorical_partition_codec_20261231 import group,groupcost,pack_part
def mergeparts(P,i,j):
    return [g for h,g in enumerate(P) if h not in (i,j)]+[P[i]|P[j]]
def price(P,i,j):
    n=sum(len(g)>1 for g in P);a=P[i];b=P[j];r=n+1-(len(a)>1)-(len(b)>1)
    def vlen(x):return max(1,(int(x).bit_length()+6)//7)
    return len(group(a|b))-len(group(a))-len(group(b))+vlen(r)-vlen(n)
def labs_f(P):
    return {a:i for i,g in enumerate(P) for a in g}
class PartTrace:
 def __init__(self,model,raw,page):
    self.model=model;self.page=page;x=np.frombuffer(raw,np.uint8).astype(int);self.y=x;self.q=np.roll(x,1);self.q[::page]=256
    self.n=len(x);self.offset=np.arange(len(x))%page;self.states=np.zeros(len(x),int);self.b=np.empty(len(x))
    for t,y in enumerate(x):
        if t%page==0:model.reset()
        self.states[t]=model.state;self.b[t]=model.mass(y)/65536.;model.observe(y)
    self.E=(1+256*np.array(model.e))/65536.;self.mem=self.offset>0
    self.K0=[{int(v)} for v in np.unique(self.q)];self.V0=[{int(v)} for v in np.unique(x)]
 def gather(self,K,V,e,axis):
    mk=labs_f(K);mv=labs_f(V);q=np.array([mk[i] for i in self.q]);y=np.array([mv[i] for i in self.y]);k,v=len(K),len(V)
    # Never drop background mass of unseen raw values: singleton unseen have zero attention on this stream;
    # B(C_y) exact over members of observed (or previously trained) C_y.
    B=np.column_stack([self.E[:,list(g)].sum(axis=1) for g in V]);bc=B[self.states,y]
    cols=k if axis=='K' else v;typ=np.min_scalar_type(max(min(self.page,self.n),1));H=np.empty((self.n,cols),dtype=typ);D=np.empty_like(H) if axis=='K' else None
    tot=np.empty(self.n,int);num=np.empty(self.n,int);deq=np.empty(self.n,int)
    if axis=='V':eqV=np.empty_like(H)
    for t,(j,a) in enumerate(zip(q,y)):
        if t%self.page==0:
            cc=np.zeros(k,typ);vv=np.zeros(v,typ);mat=np.zeros((k,v),typ)
        num[t]=mat[j,a];tot[t]=vv[a];deq[t]=cc[j]
        if axis=='K':H[t]=mat[:,a];D[t]=cc
        else:H[t]=vv;eqV[t]=mat[j]
        cc[j]+=1;vv[a]+=1;mat[j,a]+=1
    # use nonnegative inside and outside, no subtraction of huge FP values for negative score.
    u=2.**e;dn=(self.offset-deq)+u*deq;nn=(tot-num)+u*num
    av=np.divide(nn,dn,out=bc.copy(),where=dn>0);ratio=av/bc
    d=dict(q=q,y=y,B=B,bc=bc,h=H,d=D,tot=tot,num=num,deq=deq,ratio=ratio)
    if axis=='V':d['allv']=np.divide((H-eqV).astype(float)+u*eqV,dn[:,None],out=np.zeros(H.shape,float),where=dn[:,None]>0)
    return d
 def rates(self,ratio):
    h=ratio-1;lo=0;hi=256
    while hi-lo>1:
        t=(lo+hi)//2
        if (h/(1+(t/256)*h)).sum()>0:lo=t
        else:hi=t
    e=lambda t:float(np.log1p((t/256)*h).sum())
    a=e(lo);b=e(hi) if hi<256 else -math.inf
    return (lo,a) if a>=b else (hi,b)
 def opt(self,d):
    n=d['num'];nt=d['tot'];c=d['deq'];bc=d['bc'];ht=self.offset;cache={};best=(-math.inf,0,0)
    def eval(e):
        if e not in cache:
            u=2.**e;den=(ht-c)+u*c;w=np.divide((nt-n)+u*n,den,out=bc.copy(),where=den>0)/bc
            t,g=self.rates(w);cache[e]=(w,t,g)
        return cache[e]
    def save(e):
        nonlocal best
        _,t,g=eval(e)
        if g>best[0]+1e-9 or (abs(g-best[0])<=1e-9 and abs(e)<abs(best[1])):best=(g,e,t)
    for e in (-128,0,127):save(e)
    todo=[(-128,127)]
    while todo:
        l,r=todo.pop()
        if r-l<=1:continue
        _,upper=self.rates(np.maximum(eval(l)[0],eval(r)[0]))
        if upper<=best[0]+1e-9:continue
        m=(l+r)//2;save(m);todo+= [(l,m),(m,r)]
    return best
 def deltas(self,axis,P,d,t,e):
    z=t/256;u=2.**e;r=d['ratio'];old=np.log1p(z*(r-1));n=len(P);G=np.zeros((n,n));kbin=d['q'] if axis=='K' else d['y']
    for i in range(n):
        h=np.where(kbin==i)[0]
        if not len(h):continue
        if axis=='K':
            hh=d['num'][h,None]+d['h'][h];dd=d['deq'][h,None]+d['d'][h]
            # Diagonal revisits i twice; it is not a candidate. Clamp its column to original.
            hh[:,i]=d['num'][h];dd[:,i]=d['deq'][h]
            dn=(self.offset[h,None]-dd)+u*dd
            nr=(d['tot'][h,None]-hh)+u*hh;bc=d['bc'][h,None]
            rat=np.divide(nr,dn,out=np.broadcast_to(bc,nr.shape).copy(),where=dn>0)/bc
        else:
            aa=d['allv'][h];bb=d['B'][self.states[h]]
            rat=(aa[:,i,None]+aa)/(bb[:,i,None]+bb)
            rat[~self.mem[h]]=1
        G[i]=np.log1p(z*(rat-1)).sum(axis=0)-old[h].sum()
    return G+G.T
def fitparts(z,cap):
    K=z.K0.copy();V=z.V0.copy();t0=time.perf_counter();d=z.gather(K,V,0,'K');g,e,t=z.opt(d);log=[]
    def wire():return pack_part(t,e,K,V)
    controls=dict(equality=dict(wire=wire().hex(),gain=g))
    for phase in ('K','V','joint'):
        while True:
            best=(0.,None);axes=(phase,) if phase!='joint' else ('K','V')
            for axis in axes:
                P=K if axis=='K' else V;d=z.gather(K,V,e,axis);dg=z.deltas(axis,P,d,t,e)
                for i in range(len(P)):
                    for j in range(i):
                        gain=float(dg[i,j]);bytesg=price(P,i,j);net=gain-8*math.log(2)*bytesg
                        if net>best[0]+1e-8 and len(wire())+bytesg<=cap:best=net,(axis,i,j,gain,bytesg)
            if not best[1]:break
            net,(axis,i,j,gain,cost)=best
            if axis=='K':K=mergeparts(K,i,j)
            else:V=mergeparts(V,i,j)
            g+=gain;log.append(dict(phase=phase,axis=axis,delta=gain,delta_bytes=cost,net=net))
        # Full score/exponent/gate refit on actual new representation, not on labels.
        d=z.gather(K,V,e,'K');fixed=float(np.log1p(t/256*(d['ratio']-1)).sum());assert abs(g-fixed)<1e-5,(g,fixed)
        g,e,t=z.opt(d)
        controls[phase]=dict(wire=wire().hex(),gain=g)
    return dict(controls=controls,merges=log,train_seconds=time.perf_counter()-t0)
