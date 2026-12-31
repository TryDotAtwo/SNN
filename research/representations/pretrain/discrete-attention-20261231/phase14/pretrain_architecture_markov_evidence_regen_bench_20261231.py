"""Preregistered TRAIN, frozen scoring, and standalone rational decoder cross-check."""
import numpy as np,json,hashlib,base64,time,math,resource
from pretrain_architecture_markov_evidence_base_20261231 import data,joined_sha,basecap,fit_suffix,closed
from pretrain_architecture_markov_evidence_geometry_20261231 import trace,kernels
from pretrain_architecture_markov_evidence_20261231 import fit,packev,gains,scale,steps
from pretrain_architecture_markov_evidence_codec_20261231 import Model
from pretrain_architecture_markov_evidence_regen_20261231 import fitgen,packgen
def unpack(B,P,F,cp):
 z=Model(cp);q=z.tilt;p=z.prior;H=np.ones((2,len(F)),int);k=0
 for j,wt in enumerate((255-p,p)):
    if wt:H[j]=z.H[k];k+=1
 mask=np.asarray(z.mask,bool);T=kernels(F,P,np.ones(256));A=kernels(F,P,mask);return q,p,H,mask,scale(T,A,q,H)
def score(ds,B,cp,D=None):
 F,V=closed(B);P=V/65536;t=trace(ds,F);x,S,Y,ages,ids,N,ends=t;l0=np.log(P[S,x]);n=len(x)
 if cp[:4]==b'SFX1':
    if cp!=B:
        f,v=closed(cp);t=trace(ds,f);x,S,*_=t;l0=np.log(v[S,x]/65536)
    g=np.zeros(n)
 else:
    q,p,H,mask,sc=unpack(B,P,F,cp);g=gains(sc,p,t,steps(mask,t),0 if cp[:4] in (b'MES1',b'MGS1') else D)
 lp=l0+g;return dict(bpb=float(-lp.mean()/math.log(2)),ll=float(lp.sum()),gain_to_supplied_base=float(g.sum()),wire=len(cp)),g
def train():
 ds=data('train');start=time.perf_counter();cap=basecap(ds);B,bs=fit_suffix(ds,cap);F,V=closed(B);P=V/65536;prepared=time.perf_counter()-start
 best,pure,stats=fitgen(ds,F,P,B);full=best[1];control=pure[1];train_time=time.perf_counter()-start-prepared
 if full[:4]==b'MEG1':
    q,p,H,mask,sc=unpack(B,P,F,full);tape=trace(ds,F);st=steps(mask,tape);stbest=(-np.inf,None,None)
    for k in (range(256) if 0<p<255 else [p]):
        blob=packgen(B,mask,q,k,best[2]['precision_bits'],best[2]['iterations'],static=True);g=float(gains(sc,k,tape,st,D=0).sum());v=g-8*math.log(2)*(len(blob)-len(B))
        if v>stbest[0]:stbest=(v,blob,g)
    static=stbest[1];static_train_gain=stbest[2]
 else:static=B;static_train_gain=0.
 sx,ss=fit_suffix(ds,len(full))
 if bs['train_ll']>ss['train_ll'] and len(B)<=len(full):sx,ss=B,bs
 blobs=dict(base=B,full=full,pure=control,static=static,suffix=sx)
 return dict(train_sha=joined_sha(ds),stats=stats,selected=best[2],best_single=pure[2],static_gain=static_train_gain,base_stats=bs,suffix_stats=ss,base_prepare_seconds=prepared,model_search_seconds=train_time,total_seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,shas={k:hashlib.sha256(v).hexdigest() for k,v in blobs.items()},cp={k:base64.b64encode(v).decode() for k,v in blobs.items()})
def test(j):
 ds=data('eval');bl={k:base64.b64decode(v) for k,v in j['cp'].items()}
 for k,v in bl.items():assert hashlib.sha256(v).hexdigest()==j['shas'][k]
 out={};base=bl['base'];D=j['suffix_stats']['maxdepth'];keep={}
 for k,v in bl.items():out[k],keep[k]=score(ds,base,v)
 out['truncated'],cut=score(ds,base,bl['full'],D)
 d=keep['full']-cut;by=np.add.reduceat(d,np.cumsum([0]+list(map(len,ds[:-1]))))
 # Independent exact positive integer decoder on entire first available eval doc; never uses future doc length.
 z=Model(bl['full']);cp_ll=0.
 for x in ds[0]:
    w,t=z.masses();assert sum(w)==t and min(w)>0;cp_ll+=math.log(w[x])-math.log(t);z.observe(x)
 l0=score(ds[:1],base,bl['full'])[0]['ll']
 return dict(eval_sha=joined_sha(ds),docs=len(ds),bytes=sum(map(len,ds)),D=D,models=out,long_history_gain=float(d.sum()),docs_full_wins=int((by>1e-8).sum()),docs_truncated_wins=int((by<-1e-8).sum()),long_score_range=[float(by.min()),float(by.max())],exact_rational_first_doc_bytes=len(ds[0]),exact_rational_vs_batch_abs=float(abs(cp_ll-l0)))
