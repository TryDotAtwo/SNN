"""Stronger independent full-transducer package control: do not discard a
full per-role map solely due to its standalone code price. Global forest
and gzip share residual states of independent map roots."""
import itertools,time,hashlib,math
from collections import defaultdict
from dataclasses import replace
import pretrain_native_shared_normalizer_deploy_20261231 as D
import pretrain_native_shared_normalizer_learner_20261231 as L
import pretrain_native_shared_normalizer_edits_20261231 as E
def localparts(data,w):
 maps,P=E.decode_maps(w);Z={}
 for p in P:
  K=[k for k in (p.map,p.adapter) if k>=0];K=sorted(set(K));m=[maps[k] for k in K];I={k:i for i,k in enumerate(K)}
  q=replace(p,map=I.get(p.map,-1),adapter=I.get(p.adapter,-1))
  Y=data.predict(q,m);a=data.factors(q.role,Y,q.gate);raw=sum(L.logfrac(r) for r in a);wire,meta=D.pack(m,[q])
  Z[q.role]=dict(tag='incumbent',role=q.role,maps=m,provider=q,raw=raw,net=raw-len(wire)*8*L.LN2,wire=wire,meta=meta,
   active=sum(y is not None for y in Y),hits=sum(y==r[q.role] for y,r in zip(Y,data.fields)))
 return Z
def run(data,baseline,rolepools,seconds=90):
 start=time.perf_counter();deadline=start+seconds;base=localparts(data,baseline);b=L.combine(data,[base.get(j) for j in data.roles])
 assert b['wire']==baseline
 P={};core={}
 for j in data.roles:
  Q=[None,base.get(j)];C0=[base.get(j)]
  Q.extend(rolepools[j])
  # Every source full token map considered regardless standalone net.
  for i in range(j):
   if time.perf_counter()>=deadline:break
   z=next((z for z in rolepools[j] if z['tag']=='token:all' and z['provider'].source==i),None)
   if z is None:
    M=L.tokenmap(data,(i,j))
    if not M:continue
    z=L.fit_provider(data,j,[M],L.adapter_candidates(data,j,i,1,0),'token:all')
   Q.append(z);C0.append(z)
  U={}
  for z in Q:
   k=None if z is None else z['wire']
   if k not in U:U[k]=z
  P[j]=list(U.values());core[j]=list({None if z is None else z['wire']:z for z in C0}.values())
 # Complete product of retained family/source pools plus all full token
 # maps if work admitted. Order by data likelihood upper first; raw gain
 # <= incumbent net is a numeric priority/stop, not hard cert.
 opts=[];count=0;seen=set()
 def add(pool,stage):
  nonlocal count
  for z in itertools.product(*(pool[j] for j in data.roles)):
   key=tuple(None if x is None else x['wire'] for x in z)
   if key in seen:continue
   seen.add(key);raw=sum(x['raw'] for x in z if x is not None);count+=1
   if raw>b['net']:
    changed=sum((None if x is None else x['wire'])!=(None if base.get(j) is None else base[j]['wire']) for j,x in zip(data.roles,z))
    proxy=sum(x['net'] for x in z if x is not None)
    opts.append((stage,changed,-proxy,raw,z))
 add(core,0);add(P,1)
 opts.sort(key=lambda y:y[:3]);trail=[];tested=0;tested_core=0
 for stage,changed,proxy,raw,z in opts:
  if time.perf_counter()>=deadline:break
  if raw<=b['net']:continue
  p=L.combine(data,z);tested+=1;tested_core+=stage==0
  if p['net']>b['net']:
   yes,c=E.exact(data,p,b);trail.append(dict(net=p['net'],bytes=len(p['wire']),accepted=yes,certificate=c,
    options=[None if x is None else (x['tag'],x['provider'].source) for x in z]))
   if yes:b=p
 return b,dict(total_layouts=count,numeric_ready=len(opts),tested=tested,trail=trail,
  pool_sizes={j:len(x) for j,x in P.items()},core_sizes={j:len(x) for j,x in core.items()},tested_core=tested_core,wall_s=time.perf_counter()-start,complete=time.perf_counter()<deadline)
