import json,hashlib,urllib.request,time,resource
import numpy as np,pyarrow as pa,pyarrow.parquet as pq
from pretrain_architecture_joint_salience_bench_20261231 import take
from raw_orbit_pointer import selectmask
from native_flow import prepare,mix_data,flow,biasfit,baserows,mixed
def data():
 rev='b08601e04326c79dfdd32d625aee71d232d685c3';url=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{rev}/wikitext-2-raw-v1/train-00000-of-00001.parquet'
 with urllib.request.urlopen(url,timeout=60) as r:a=r.read()
 seq=[s.encode() for s in pq.read_table(pa.BufferReader(a),columns=['text']).column(0).to_pylist()];m=len(seq)//2
 sort=lambda xs:sorted({s for s in xs if s.strip()},key=lambda s:hashlib.sha256(s).digest())
 l=sort(seq[:m]);r=sort(seq[m:]);seen=set()
 for i in range(3):
    tr=take((s for s in l if s not in seen),33108);seen.update(tr)
    te=take((s for s in r if s not in seen),28974);seen.update(te)
 return tr,te
def main():
 t0=time.perf_counter();tr,te=data();B=baserows(tr);D=selectmask(tr)
 X=prepare(tr,B,D);m,r=mix_data(X);p=X[0][np.arange(len(m)),X[2]];stats={}
 for mode in ('base','cache','pair'):
    h=flow(X,r,mode);stats[mode]=h
 h=biasfit(X,r);stats['bias']=h
 chosen=max(('off','base','cache','pair'),key=lambda k:0 if k=='off' else stats[k]['net'])
 dims={k:len(s['entries']) for k,s in stats.items()};Gtrain=float(np.log(m/p).sum());del X,p,m
 Y=prepare(te,B,D);mn,_=mix_data(Y,r);pp=Y[0][np.arange(len(mn)),Y[2]];stats['bias']['eval_gain']=biasfit(Y,r,stats['bias']['entries'])
 M,x=mixed(Y,r);u=np.array(stats['bias'].pop('dense_u'))
 stats['bias']['dense_eval_gain']=float((u[x]-np.log(M@np.exp(u))).sum())
 for mode in ('base','cache','pair'):
    stats[mode]['eval_gain']=flow(Y,r,mode,stats[mode]['entries'])
 # No long attached learned text, raw masks/rates are numeric checkpoint. Full mixture/common upstream weights regenerated via SHA.
 dg=lambda ss:hashlib.sha256(b''.join(len(s).to_bytes(8,'big')+s for s in ss)).hexdigest()
 return dict(train_sha=dg(tr),eval_sha=dg(te),training_docs=len(tr),eval_docs=len(te),train_bytes=sum(map(len,tr)),eval_bytes=sum(map(len,te)),r=r,mask=sorted(D),trained_native=chosen,nparams=dims,mixture_train_gain_vs_wb=Gtrain,mixture_eval_gain_vs_wb=float(np.log(mn/pp).sum()),stats=stats,ellapsed_seconds=time.perf_counter()-t0,peak_RSS_KiB_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(main()),flush=True)
