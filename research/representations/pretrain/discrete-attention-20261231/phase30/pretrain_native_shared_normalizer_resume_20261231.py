"""Resume exact package selection from recorded FIT role pools; no repeated role fit.
The first run's sequential big-integer product was stopped after all role pools.
Certified directed product comparison retains actual decisions at same objective."""
import json,time,math,hashlib
from dataclasses import replace
import pretrain_native_shared_normalizer_deploy_20261231 as D
import pretrain_native_shared_normalizer_learner_20261231 as L
import pretrain_native_shared_normalizer_driver_20261231 as DR
import pretrain_native_shared_normalizer_cert_20261231 as C
from gsm_arithmetic_deploy import packbase
def loadpools(data,rows):
 Q={};checks=0
 for r in rows:
  if r.get('phase')!='role':continue
  j=r['role'];Q[j]=[]
  for z in r['candidates']:
   a=dict(z['provider'])
   for k in ('pre','sep','post'):a[k]=bytes.fromhex(a[k])
   p=D.Provider(**a);i=p.source;tag=z['tag'];maps=[]
   if tag.startswith('token:'):
    M=L.tokenmap(data,(i,j));name=tag.split(':',1)[1]
    v=dict(L.sparse_variants(data,(i,j),M))[name];maps=[v]
   elif tag.startswith('whole:'):
    M=L.wholemap(data,(i,j));name=tag.split(':',1)[1]
    if name=='changed':
     A={D.canonical(a[i]):r[i] for a,r in zip(data.toks,data.fields)}
     M={x:y for x,y in M.items() if y!=A[x]}
    maps=[M]
   elif tag.startswith('tuple:'):maps=[L.wholemap(data,(0,j),3)]
   w,meta=D.pack(maps,[p]);assert len(w)==z['bytes'] and hashlib.sha256(w).hexdigest()==z['sha']
   checks+=1;Q[j].append(dict(tag=tag,role=j,maps=maps,provider=p,raw=z['raw'],net=z['net'],wire=w,meta=meta,active=z['active'],hits=z['hits']))
 return Q,checks
def run(rows,seconds=180):
 start=time.perf_counter();end=start+seconds;data=L.Data();L.exactcmp=C.exactcmp
 bw=packbase(data.B,4);h=next(x for x in rows if x['phase']=='header')
 assert len(bw)==h['base_bytes'] and hashlib.sha256(bw).hexdigest()==h['base_sha']
 Q,checks=loadpools(data,rows);print(json.dumps(dict(phase='resume',verified_role_wires=checks,wall_s=time.perf_counter()-start)),flush=True)
 # Existing role pools are fixed; one remaining share for independent
 # package coordinate refinement, two for actual shared proposals.
 mid=time.perf_counter()+max(0,end-time.perf_counter())/3
 baseline,bi=DR.independent(data,Q,mid)
 print(json.dumps(dict(phase='independent',model=DR.summary(baseline),info=bi,wire=baseline['wire'].hex())),flush=True)
 best,si=DR.shared(data,baseline,end)
 print(json.dumps(dict(phase='final',independent=DR.summary(baseline),shared=DR.summary(best),shared_selected=best is not baseline,
  shared_info={k:v for k,v in si.items() if k!='trail'},elapsed=time.perf_counter()-start,best_wire=best['wire'].hex())),flush=True)
