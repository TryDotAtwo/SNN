import numpy as np,json,time,hashlib,resource,base64
from pretrain_architecture_finite_actions_bench_20261231 import arrays,corpus
from pretrain_architecture_finite_actions_20261231 import logrow
from pretrain_architecture_endogenous_edits_20261231 import indexed,exogenous,replay
def run(name,obj,stop=4096):
 raw=corpus(name,'train')[:stop];assert len(raw)%4096==0
 F,E=arrays(obj['cp']);P=np.array([logrow(w) for w in E]);m=F.shape[1];arr=np.frombuffer(raw,np.uint8).astype(int)
 pages=[];acc=np.zeros((256,m,m));seg=[]
 for j in range(0,len(raw),4096):
    x=arr[j:j+4096];L=P[:,x].T;i,v=indexed(x,F,L);e,w=exogenous(x,F,L)
    d=float(np.abs(i-e).max());assert d<1e-8 and v['triggers']==w['triggers']
    orig=replay(x,F,L,0,0,F[0,0]);best=np.unravel_index(np.argmax(i),i.shape);g=replay(x,F,L,*best)-orig;assert abs(g-i[best])<1e-7
    acc+=i;pages.append(dict(index=v,gap=w,max_abs=d,direct_best_abs=abs(g-i[best]),nonzero=int(np.count_nonzero(i)),page_best_gain=float(i[best])))
 ix=np.unravel_index(acc.argmax(),acc.shape);orig=alt=0.
 for j in range(0,len(raw),4096):
    x=arr[j:j+4096];L=P[:,x].T;orig+=replay(x,F,L,0,0,F[0,0]);alt+=replay(x,F,L,*ix)
 return dict(source=name,observed_sha=hashlib.sha256(raw).hexdigest(),len=len(raw),m=m,nontrivial_neighbors=256*m*(m-1),positive_train_edits=int((acc>1e-7).sum()),best_frozen_emission_gain=float(acc[ix]),best_coordinate=tuple(map(int,ix)),best_direct_error=abs((alt-orig)-acc[ix]),pages=pages,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
