"""Two-state exact normalized innovation adapter for arbitrary causal base P and binary action features."""
import math,numpy as np
from affix_edges import Predictor,pb
from source_role import feat
from unmarked_writer import Writer
from lexical_edges import var
from gap_prototypes import gains
class Prior(Predictor):
    def __init__(self,A,R,B):super().__init__(A,B);self.selected=set(R['bytes']);self.axis=R['axis'];self.mul=1<<R['shift']
    def push(self,x):
        if x in self.D and self.pref:
            mult=self.mul if feat(self.pref,self.axis) in self.selected else 1
            from affix_edges import applyrule
            for j,(r,k) in enumerate(self.rs):
                y=applyrule(r,self.pref)
                if y is not None:self.maps[j][y]+=mult;self.tot[j]+=mult
            self.pref=b'';self.logb=0.;self.h=(self.h[-1],x)
        else:super().push(x)
def arrays(ds,rows,aff,role,stride=None):
    N=sum(map(len,ds));V=np.empty((N,256));ids=[];redges=[];ends=[];t=0;cur=-1;open=True;G=set(aff['mask']);docid=[];n=0;ll=0.
    for n,raw in enumerate(ds):
        z=Prior(aff,role,rows);w=Writer((role,aff,1));docid.extend([n]*len(raw));open=True
        for b in raw:
            if open:cur+=1;open=False
            ids.append(cur);p=z.dist();ll+=math.log(p[b]);V[t]=-np.asarray(p);V[t,b]+=1.
            if b in G and z.pref:
                prev=w.last;w.see(z.pref)
                if w.last is not None and not w.body:
                    if prev is not None:redges.append((t,cur,prev,w.last))
                    open=True
            z.push(b);t+=1
        ends.append(t)
    if stride is None:stride=max(1,round(N/(cur+1)))
    index=np.empty(N,dtype=int);i=0;k=0
    for t in ends:
        j=np.arange(t-i);index[i:t]=k+j//stride;k+=(t-i+stride-1)//stride;i=t
    return dict(V=V,labels={'mentions':np.array(ids),'document':np.array(docid),'stride':index},edges=redges,stride=stride,base_ll=ll)
def fit(E,mode):
    V=E['V'];idx=E['labels'][mode];ng=int(idx.max()+1);s=np.zeros((ng,256));np.add.at(s,idx,V)
    H=s.T@s-V.T@V;value,U=np.linalg.eigh(H);order=list(map(int,np.argsort(U[:,-1],kind='stable')))
    # Only byte-axis group, complement label-swap equivalent. Cost bit-coded rank among subsets of size k.
    mass=np.zeros(len(idx));S=set();best=None;gross=None;bestnet=0.;G=-math.inf
    for i in order[:-1]:
        S.add(i);mass+=V[:,i];kk=min(len(S),256-len(S))
        bits=8*(4+len(var(kk))+(len(var(E['stride'])) if mode=='stride' else 0))+(math.comb(256,kk)-1).bit_length()
        for eps in (.25,.5,.75,1.):
            gain,_=gains(idx,ng,mass,eps);net=gain-bits*math.log(2)
            if gain>G:
                G=gain;gross=dict(gain=gain,n=kk,eps=eps,price_bits=bits)
            if net>bestnet:
                bestnet=net;J=S if len(S)<=128 else set(range(256))-S
                best=dict(mode=mode,bytes=sorted(J),eps=eps,net=net,gain=gain,conditional_bits=bits,stride=E['stride'])
    return best,dict(groups=ng,curvature=float(value[-1]),gross=gross,training_bytes=V.shape[0])
def score(E,h):
    if h is None:return 0.,[]
    i=E['labels'][h['mode']];n=int(i.max()+1);d=E['V'][:,h['bytes']].sum(axis=1)
    g,odds=gains(i,n,d,h['eps']);return g,[(t,u,v,float(odds[j])) for t,j,u,v in E['edges']] if h['mode']=='mentions' else []
