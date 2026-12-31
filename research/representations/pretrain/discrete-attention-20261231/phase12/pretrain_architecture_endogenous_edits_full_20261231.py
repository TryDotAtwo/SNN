import numpy as np,base64,json,hashlib,time,resource
from pretrain_architecture_finite_actions_bench_20261231 import arrays,corpus
from pretrain_architecture_finite_actions_20261231 import pack,logrow
from pretrain_architecture_endogenous_edits_20261231 import indexed,exogenous,replay
from pretrain_architecture_endogenous_edits_wire_20261231 import deltas
def full(name,j):
 F,E=arrays(j['cp']);raw=corpus(name,'train');assert hashlib.sha256(raw).hexdigest()==j['train_sha'];x=np.frombuffer(raw,np.uint8).astype(int);m=F.shape[1]
 P=np.stack([logrow(w) for w in E]);agg=np.zeros((256,m,m));sumt=np.zeros(4);hits=lanes=0;maximum=0.;st=time.perf_counter()
 for i in range(0,len(raw),4096):
    y=x[i:i+4096];L=P[:,y].T;a,z=indexed(y,F,L);b,o=exogenous(y,F,L);err=float(np.abs(a-b).max());maximum=max(maximum,err);assert err<1e-7 and o['triggers']==z['triggers'];agg+=b;hits+=z['triggers'];lanes+=o['exogenous_lanes'];sumt+=[z['prepare'],z['evaluate'],o['prepare'],o['evaluate']]
 t=time.perf_counter();wire=deltas(F,E);price=agg-wire*8*np.log(2.);row=np.arange(256)[:,None];stids=np.broadcast_to(np.arange(m)[None,:],(256,m));price[row,stids,F]=-np.inf
 ix=np.unravel_index(price.argmax(),price.shape);gain=float(price[ix]);cost=int(wire[ix]);G=F.copy()
 if gain>0:G[ix[:2]]=ix[2]
 b=pack(G,E);old=base64.b64decode(j['cp']);assert len(b)-len(old)==(cost if gain>0 else 0)
 d=sorted(set(float(q) for q in price[np.isfinite(price)].ravel()),reverse=True)[:2];raw_g=float(agg[ix]);l0=l1=0.
 for i in range(0,len(x),4096):
    y=x[i:i+4096];L=P[:,y].T;l0+=replay(y,F,L,0,0,F[0,0]);l1+=replay(y,G,L,0,0,G[0,0])
 assert abs(l1-l0-(raw_g if gain>0 else 0))<1e-6
 return dict(name=name,train_sha=j['train_sha'],m=m,bytes=len(raw),nontrivial_coordinates=256*m*(m-1),positive_unpriced=int((agg>1e-7).sum()),positive_priced=int((price>1e-7).sum()),edit=tuple(map(int,ix)),chosen=(gain>0),true_gain_nat=l1-l0,wire_delta=cost,priced_gain=gain,top_distinct_priced=d,ties_at_top=int(np.count_nonzero(price==price[ix])),wire_before=len(old),wire_after=len(b),frozen_cp_sha=hashlib.sha256(b).hexdigest(),frozen_cp=base64.b64encode(b).decode(),direct_error=abs(raw_g-(l1-l0)),table_max_abs=maximum,triggers=hits,exogenous_lanes=lanes,index_build_score_gap_build_score_seconds=sumt.tolist(),pricing_and_independent_check_seconds=time.perf_counter()-t,elapsed_seconds=time.perf_counter()-st,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
