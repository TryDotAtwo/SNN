"""Two frozen causal experts; a latent expert identity may be shared across all visits to a learned address in one page."""
import numpy as np,math,struct,time,hashlib
from pretrain_experiments_numeric_gru_20261231 import ids,vec,unpack,DOC
from pretrain_experiments_numeric_decoder_20261231 import Decoder,DEN
def features(raw,gru,suffix):
 a,h,p=unpack(gru);x,y=ids(raw,a);n=len(a);K=n+int(n<256);state=np.zeros((x.shape[1],h),np.float32);B=np.arange(len(state));d=Decoder(suffix)
 H=np.empty((x.shape[1],DOC,h+1),dtype=np.uint16);ll0=np.empty((x.shape[1],DOC));ll1=np.empty_like(ll0)
 for t,(xt,yt) in enumerate(zip(x,y)):
    state,_,_,_,_,probs=vec(p,state,xt);pp=probs.astype(float);pp/=pp.sum(axis=1,keepdims=True)
    q=pp[B,yt];q[yt==n]/=(256-n) if n<256 else 1
    ll0[:,t]=np.log(q);H[:,t,1:]=np.clip(np.floor((state+1)*128),0,255).astype('uint16')
 for j in range(x.shape[1]):
    d.reset();prev=256
    for t,b in enumerate(raw[j*DOC:(j+1)*DOC]):
        H[j,t,0]=prev;ll1[j,t]=math.log(d.mass(b)/DEN);d.observe(b);prev=b
 return H,ll0,ll1
def val(S,t):
 if t==0:return np.zeros_like(S,dtype=float)
 if t==255:return S
 return np.logaddexp(math.log1p(-t/255),math.log(t/255)+S)
def wire(m):
 if m['feature'] is None:return b'X'+bytes([m['leaves'][0][0],m['leaves'][0][1]])
 f,k=m['feature'],m['cut']
 return b'Y'+bytes([f,k])+b''.join(bytes(t) for t in m['leaves'])
def fit(H,log0,log1):
 L=log1-log0;n,_,F=H.shape;score={};t0=time.perf_counter();T=256
 baseL=np.array([[val(L,k).sum() for k in range(T)],[val(L.sum(axis=1),k).sum() for k in range(T)]])
 # Shared support per doc every group; absent group S=0 contributes log 1=0.
 def cons(L,R,scope,kind):
    allow=[0,1] if kind=='mixed' else ([0] if kind=='static' else [1])
    b=max(((float(baseL[a].max()),int(a),int(baseL[a].argmax())) for a in allow),key=lambda z:z[0])
    key=(scope,kind);h0=dict(feature=None,cut=None,leaves=[(b[1],b[2])]);score[key]=(b[0]-len(wire(h0))*8*math.log(2),b[0],h0)
 for scope in ('none','raw','hidden','all'):
    for kind in ('static','stored','mixed'):cons(None,None,scope,kind)
 coords=list(range(F)); flatL=L.ravel();evidence=[val(flatL,k) for k in range(T)]
 docs=np.repeat(np.arange(n),H.shape[1])
 for f in coords:
    v=H[:,:,f].ravel();K=int(v.max())+1
    if K<2:continue
    # rows for each possible feature ticket and evidence of current page
    S=np.bincount(docs*K+v,weights=flatL,minlength=n*K).reshape(n,K).cumsum(1)[:,:-1]
    E=L.sum(axis=1)[:,None]-S
    # For each ticket, obtain all possible global threshold scores. Never replay mutated downstream posterior per threshold.
    A=np.empty((2,T,K-1));B=np.empty_like(A)
    for k,y in enumerate(evidence):
        w=np.bincount(v,weights=y,minlength=K).cumsum()[:-1]
        A[0,k]=w;B[0,k]=y.sum()-w;A[1,k]=val(S,k).sum(axis=0);B[1,k]=val(E,k).sum(axis=0)
    present=np.bincount(v,minlength=K).cumsum()[:-1]
    for kind,sy in [('static',[0]),('stored',[1]),('mixed',[0,1])]:
        aa=A[sy].reshape(-1,K-1);bb=B[sy].reshape(-1,K-1);la=aa.argmax(0);lb=bb.argmax(0)
        u=aa[la,np.arange(K-1)]+bb[lb,np.arange(K-1)];u[(present==0)|(present==len(v))]=-np.inf;k=int(u.argmax())
        h=dict(feature=f,cut=k,leaves=[(sy[int(t)//T],int(t)%T) for t in (la[k],lb[k])]);raw=float(u[k]);net=raw-len(wire(h))*8*math.log(2)
        for scope in (('raw','all') if f==0 else ('hidden','all')):
            if net>score[scope,kind][0]+1e-8:score[scope,kind]=(net,raw,h)
 return {'/'.join(k):dict(net=v[0],raw_gain=v[1],head=v[2],bytes=len(wire(v[2]))) for k,v in score.items()},time.perf_counter()-t0
def eval_head(H,base,other,h,details=False):
 L=other-base;f=h['feature'];groups=np.zeros_like(L,dtype=np.uint8) if f is None else (H[:,:,f]>h['cut'])
 d=np.zeros(len(L));ec=[]
 for j,(mode,k) in enumerate(h['leaves']):
    Z=np.where(groups==j,L,0);A=val(Z,k).sum(axis=1) if mode==0 else val(Z.sum(axis=1),k)
    d+=A;ec.append(dict(mode=mode,prior=k,evidence_count=int((groups==j).sum()),positive_pages=int((A>0).sum())))
 return dict(gain=float(d.sum()),bpb=-float((d.sum()+base.sum())/(base.size*math.log(2))),rows=list(map(float,d)),leaves=ec) if details else float(d.sum())
def replay(H,base,other,h):
 L=other-base;f=h['feature'];out=0.
 for d in range(len(L)):
    S=[0.]*len(h['leaves'])
    for t,z in enumerate(L[d]):
        j=0 if f is None else int(H[d,t,f]>h['cut']);mode,k=h['leaves'][j]
        if mode==0:out+=float(val(np.array(z),k))
        elif k in (0,255):out+=z if k==255 else 0
        else:
            # posterior odds = prior odds * cumulative product of past likelihood ratios in this cell; update AFTER scoring
            o=math.log(k/(255-k))+S[j];out+=float(np.logaddexp(0,o+z)-np.logaddexp(0,o));S[j]+=z
 return out
