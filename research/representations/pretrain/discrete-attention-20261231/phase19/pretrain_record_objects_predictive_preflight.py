import json
import numpy as np,math,collections,base64,resource,time
from pretrain_record_objects_source import get,infer_sep
from pretrain_record_objects_codec import pack
from pretrain_record_objects_base import BG
from pretrain_record_objects_onebit import loadwire
from pretrain_record_objects_predictive_observe import observations
def run():
 D,_=get(2022,'6c8adaf2f318a29dca90ca62caf34ad6801ea9e26826038b4aa6f4d2b51e2878');bg=BG.fit(D,infer_sep(D)[0]);head=base64.b64decode('Uk8xDQIAAQQA/wQCAQkBHQQDAgQDhAcBAQcB5QcCAwABAgHKBwMDAAEDASIHBAIHBBQJAwEAA+IJBAA7dAoBAQoBDQoCAwABAgH/CgQDAAEEAf8KBQMJAwUE1Q==');t=time.monotonic();P,x,alt,y,f,d,values,previous,versions=observations(D,bg,head);clk=time.monotonic();ans={}
 for condition,X,keys,wh in [('keyed',x,values,'4642310106223137386f77'),('no_key',alt,previous,'46423101022231')]:
  A=loadwire(bytes.fromhex(wh));tbit=A[y];z=P[:,A].sum(axis=1);g0=np.log1p(f*((~tbit)/(1-z)-1));g1=np.log1p(f*(tbit/z-1))
  delta=g1-g0;baseline=float(g0.sum());score=baseline+np.dot(A[X],delta);deficit={}
  ## Oracle allows completely arbitrary deterministic partitions, no code price; per-doc oracle forbidden at deployment.
  for name,K in [('one_constant',['']*len(x)),('first_source_outcome',X),('entire_source_word',keys),('writer_version',versions),('per_read',range(len(x)))]:
   if condition=='no_key' and name in ('writer_version','per_read'):continue
   G=collections.defaultdict(float)
   for k,v in zip(K,delta):G[k]+=v
   best=baseline+sum(max(0.,v) for v in G.values())
   deficit[name]=(len(G),best,best-score)
  ans[condition]=dict(identity_train_gain=score,oracle=deficit)
 return dict(observations=len(x),result=ans,profile_seconds=clk-t,total_seconds=time.monotonic()-t,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run()))