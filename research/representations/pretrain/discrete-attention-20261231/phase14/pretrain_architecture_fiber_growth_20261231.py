"""A native state-fiber learner. Proposal-only spectral direction; actual tied segment evidence and IR decide."""
import numpy as np,math,time
from pretrain_architecture_finite_actions_20261231 import var,pack,trace,L2
from pretrain_architecture_residual_actions_20261231 import opt,gain,lgz
def route_bits(mask):
 n=len(mask);w=max(1,((n-1).bit_length()+7)//8)
 if mask.all():return b'1'
 if not mask.any():return b'0'
 vals=[b'd'+np.packbits(mask).tobytes()]
 for ch,ids in [(b'p',np.nonzero(mask)[0]),(b'm',np.nonzero(~mask)[0])]:
    # Compare length before serializing potentially enormous sparse forms.
    size=1+len(var(len(ids)))+w*len(ids)
    if size<=len(vals[0]):vals.append(ch+var(len(ids))+b''.join(int(i).to_bytes(w,'little') for i in ids))
 return min(vals,key=len)
def lengths(K):
 a=np.arange(K+1);w=max(1,((K-1).bit_length()+7)//8)
 # All FWA alphabets here have K <= 256^2 + 256 (< 2^21); use actual variable length general.
 s=np.array([1+len(var(int(k)))+w*k for k in a],dtype=int)
 z=np.minimum(np.minimum(s,s[::-1]),1+(K+7)//8);z[0]=z[-1]=1;return z
def packed(B,a,mask,E):
 form=b'u' if a is None else (b'b'+var(a)+route_bits(mask))
 i,y=np.nonzero(E);return b'FIB1'+var(len(B))+B+form+var(len(i))+b''.join(bytes([int(s),int(j),127+int(E[s,j])]) for s,j in zip(i,y))
def grouptrace(x,F,S,a,width):
 T=len(x);m=F.shape[1];eligible=np.flatnonzero(F.ravel()==a);lu=np.empty(F.size,int);lu[eligible]=np.arange(len(eligible))
 k=np.full(T,-1,int);latest_type=np.full(T,-1,int);hit=np.nonzero((S[1:]==a)&(np.arange(1,T)%width!=0))[0]+1
 latest_type[hit]=lu[x[hit-1]*m+S[hit-1]];k[hit]=hit
 for t in range(0,T,width):
    z=k[t:t+width];j=np.maximum.accumulate(z);ok=j>=0;z[ok]=latest_type[j[ok]]
 obs,ids=np.unique(k,return_inverse=True);assert obs[0]==-1
 return len(eligible),obs,ids
def group_counts(ids,x,S,m):
 H=ids.max()+1;n=np.bincount(ids*256+x,minlength=H*256).reshape(H,256);d=np.bincount(ids*m+S,minlength=H*m).reshape(H,m);return n,d
def assign(D,obs,K,C):
 # All K legal ingress types, including unseen. For fixed expert scores the best mask of cardinality k picks the k largest gains.
 g=np.zeros(K);g[obs[1:]]=D[1:];order=np.argsort(-g,kind='stable');p=np.r_[0.,np.cumsum(g[order])]-C*8*L2;k=int(np.argmax(p));b=np.zeros(K,bool);b[order[:k]]=True
 assert len(route_bits(b))==C[k];return b
def optimize_anchor(x,F,S,P,B,a,width):
 m=F.shape[1];K,obs,ids=grouptrace(x,F,S,a,width);n,d=group_counts(ids,x,S,m)
 if len(obs)<=1:return None
 C=lengths(K);N=n.sum(1);ex=d@P;res=n-ex;U=res[1:]/np.sqrt(N[1:,None]*np.maximum(ex.sum(0)[None,:],np.finfo(float).tiny))
 # Conditional residual correspondence contrast, no supervised boundary or output type; a single top contrast is just a proposal.
 if not np.any(U):seeds=[np.zeros(len(obs)-1,bool)]
 else:
    if len(U)<=256:
        _,e=np.linalg.eigh(U@U.T);seq=e[:,-1]/np.sqrt(N[1:])
    else:
        _,v=np.linalg.eigh(U.T@U);seq=(U@v[:,-1])/np.sqrt(N[1:])
    seeds=[seq>0,seq<=0]
 inc=None
 for init in seeds:
    mask=np.zeros(K,bool);mask[obs[1:]]=init;E=None;previous=-np.inf;seen=set()
    while True:
        bits=np.r_[False,mask[obs[1:]]];nm=np.stack([n[~bits].sum(0),n[bits].sum(0)]);dm=np.stack([d[~bits].sum(0),d[bits].sum(0)])
        E=opt(nm,dm,P,E);score=gain(nm,dm,E,P);cp=packed(B,a,mask,E);p=score-8*L2*(len(cp)-len(B))
        if inc is None or p>inc[0]:inc=(p,score,cp,mask.copy(),E.copy(),a)
        if p<=previous+1e-8:break
        previous=p;z=lgz(E,P);D=L2*(n@(E[1]-E[0]).astype(float))-d@(z[1]-z[0]);new=assign(D,obs,K,C)
        k=new.tobytes()
        if k in seen or np.array_equal(new,mask):break
        seen.add(k);mask=new
 return inc
def fit(raw,F,E,width=4096):
 clock=time.perf_counter();B=pack(F,E);x=np.frombuffer(raw,np.uint8).astype(int);S=trace(raw,F,width);P=(1+256*E.astype(float))/65536.
 n=np.bincount(x,minlength=256)[None,:];d=np.bincount(S,minlength=len(E))[None,:];U=opt(n,d,P);g=gain(n,d,U,P);cb=packed(B,None,None,U)
 best=(0.,0.,B,None,None,None);head=(g-(len(cb)-len(B))*8*L2,g,cb,None,U,None)
 if head[0]>best[0]:best=head
 cand=[];anchorbest=None
 for a in range(len(E)):
    y=optimize_anchor(x,F,S,P,B,a,width)
    if y is None:continue
    cand.append(dict(a=a,gain=y[1],priced=y[0],wire=len(y[2]),eligible=len(y[3]),set=int(y[3].sum())))
    if anchorbest is None or y[0]>anchorbest[0]:anchorbest=y
    if y[0]>best[0]:best=y
 return best[2],cb,dict(base_bytes=len(B),full_bytes=len(best[2]),raw_gain=best[1],priced_gain=best[0],selected_anchor=best[-1],selected_mode=('off' if best[2]==B else ('calibrate' if best[-1] is None else 'fiber')),calibration_raw_gain=g,calibration_bytes=len(cb),anchor_search=cand,scope='one conditional write anchor; learned ingress partition; two shared readouts; not global',seconds=time.perf_counter()-clock)
