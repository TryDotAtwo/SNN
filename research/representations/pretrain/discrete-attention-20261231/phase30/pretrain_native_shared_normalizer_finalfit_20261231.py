"""Final FIT-only stronger controls and exact joint variable-length edits.
No reserve. Independent and shared get same refinement families and budgets."""
import time,json,hashlib,math
import pretrain_native_shared_normalizer_deploy_20261231 as D
import pretrain_native_shared_normalizer_learner_20261231 as L
import pretrain_native_shared_normalizer_driver_20261231 as DR
import pretrain_native_shared_normalizer_resume_20261231 as R
import pretrain_native_shared_normalizer_cert_20261231 as C
import pretrain_native_shared_normalizer_edits_20261231 as E
import pretrain_native_shared_normalizer_merge_20261231 as G
import pretrain_native_shared_normalizer_independent_strong_20261231 as I
from gsm_arithmetic_deploy import packbase
def summ(z):
 model=D.Model(z['wire']);return dict(raw=z['raw'],net=z['net'],bytes=len(z['wire']),sha=hashlib.sha256(z['wire']).hexdigest(),decoded_bytes=model.decoded_bytes,
  providers=[p.__dict__|{'pre':p.pre.hex(),'sep':p.sep.hex(),'post':p.post.hex()} for p in model.P.values()],
  meta=z.get('meta',{}),detail=z.get('detail',{}))
def emit(tag,z,info):
 print(json.dumps(dict(phase=tag,model=summ(z),info=info,wire=z['wire'].hex())),flush=True)
def run(rows,wi,ws,strong_seconds=90,edit_seconds=75,merge_seconds=25):
 start=time.perf_counter();data=L.Data();L.exactcmp=C.exactcmp
 bw=packbase(data.B,4);q=next(x for x in rows if x['phase']=='header')
 assert len(bw)==q['base_bytes'] and hashlib.sha256(bw).hexdigest()==q['base_sha']
 pools,checks=R.loadpools(data,rows)
 copy=L.combine(data,[max([x for x in pools[j] if x['tag'].startswith('copy')],key=lambda x:x['net']) for j in data.roles])
 print(json.dumps(dict(phase='control_prepare',verified_role_wires=checks,wall_s=time.perf_counter()-start)),flush=True)
 emit('copy',copy,{})
 ind,info=I.run(data,wi,pools,strong_seconds);emit('independent_strong',ind,info)
 # Both arms use exactly same candidate rule operations and time allotment.
 arms={}
 for name,w in [('independent',ind['wire']),('shared',ws)]:
  z,info=E.refine(data,w,edit_seconds);emit(name+'_edits',z,info)
  b=z;trail=[]
  for overlap in (True,False):
   a=G.score(data,z,overlap,merge_seconds);r=dict(model=summ(a))
   if a['net']>b['net']:
    yes,c=E.exact(data,a,b);r['accepted']=yes;r['certificate']=c
    if yes:b=a
   else:r['accepted']=False
   trail.append(r)
  emit(name+'_topology',b,dict(trail=trail));arms[name]=b
 yes,c=E.exact(data,arms['shared'],arms['independent'])
 f0=data.factors_model(D.Model(b''))
 cert={}
 for name,z in [('copy',copy),*arms.items()]:
  ok,r=C.exactcmp(data.factors_model(D.Model(z['wire'])),f0,8*len(z['wire']))
  cert[name]=dict(positive=ok,**r)
 print(json.dumps(dict(phase='end',shared_better=yes,shared_vs_independent=c,against_off=cert,elapsed=time.perf_counter()-start)),flush=True)
