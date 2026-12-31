"""Actual independent/shared causal provider comparison on FIT only.
Candidate pooling is heuristic; all accepted package improvements exact.
"""
from collections import defaultdict,Counter
from dataclasses import replace
from fractions import Fraction as F
import itertools,time,math,json,hashlib
import pretrain_native_shared_normalizer_learner_20261231 as L
import pretrain_native_shared_normalizer_deploy_20261231 as D
from gsm_arithmetic_deploy import packbase
def retained(Q):
 # Keep best candidate for each family and source. This is budgeted
 # shortlist, not proof of exclusion under joint compressed wire.
 H={}
 for z in Q:
  k=z['tag'].split(':')[0],z['provider'].source
  if k not in H or z['net']>H[k]['net']:H[k]=z
 return list(H.values())
def rolefit(data,j,deadline):
 Q=[];t=time.perf_counter()
 # Always strong all-source raw copy.
 for i in range(j):Q.append(L.local(data,j,[],D.Provider(j,i,0),f'copy{i}'))
 # Full positional/slice/reversal family, retain best per source.
 for i in range(j):
  L0=max(len(a[i]) for a in data.toks);z=None
  for p,s,q in data.formats[j]:
   for side in (0,1):
    for start in range(L0):
     for n in range(L0-start+1):
      if time.perf_counter()>=deadline:break
      v=D.Provider(j,i,4,pre=p,sep=s,post=q,side=side,start=start,length=n)
      a=L.local(data,j,[],v,'position')
      if z is None or a['net']>z['net']:z=a
  if z is not None:Q.append(z)
 # Each raw source transduction (token vs full-field literal map).
 # Map domains only actual FIT pairs; no filtering by external semantics.
 for i in range(j):
  if time.perf_counter()>=deadline:break
  m=L.tokenmap(data,(i,j))
  for name,v in L.sparse_variants(data,(i,j),m):
   if time.perf_counter()>=deadline:break
   p=L.fit_provider(data,j,[v],L.adapter_candidates(data,j,i,1,0),'token:'+name);Q.append(p)
  m=L.wholemap(data,(i,j))
  # Strong direct literal changed-only map plus all exact pairs.
  C={D.canonical(a[i]):r[i] for a,r in zip(data.toks,data.fields)}
  diff={x:y for x,y in m.items() if y!=C[x]}
  for name,v in [('all',m),('changed',diff)]:
   if not v or time.perf_counter()>=deadline:continue
   p=L.fit_provider(data,j,[v],L.adapter_candidates(data,j,i,2,0),'whole:'+name);Q.append(p)
 # Prior raw tuple lookup from all already closed fields.
 if time.perf_counter()<deadline:
  m=L.wholemap(data,(0,j),3)
  # Only opaque complete tuple keys.
  if m:
   p=L.fit_provider(data,j,[m],L.adapter_candidates(data,j,0,3,0),'tuple:all');Q.append(p)
 H=retained(Q);return H,dict(wall_s=time.perf_counter()-t,generated=len(Q),retained=len(H),candidates=[L.describe(z) for z in H],complete=time.perf_counter()<deadline)
def factor(data,pack):return data.factors_model(D.Model(pack['wire']))
def exactbetter(data,new,old):
 return L.exactcmp(factor(data,new),factor(data,old),8*(len(new['wire'])-len(old['wire'])))
def independent(data,pools,deadline):
 z=[None]*4
 # Start from individual code-priced winners, then exact global package
 # coordinate improvement paying shared output-pushed graph/gzip.
 for j,Q in pools.items():
  p=L.best_local(Q);z[j-1]=p if p and p['net']>0 else None
 b=L.combine(data,z);off=L.combine(data,[None]*4)
 yes,cert=exactbetter(data,b,off)
 if not yes:b=off;z=b['models']
 trail=[]
 while time.perf_counter()<deadline:
  improved=False
  for j,Q in pools.items():
   if time.perf_counter()>=deadline:break
   opts=[]
   for a in [None,*Q]:
    if a is z[j-1]:continue
    v=list(z);v[j-1]=a;opts.append(L.combine(data,v))
   if not opts:continue
   p=max(opts,key=lambda q:q['net'])
   if p['net']>b['net']:
    yes,c=exactbetter(data,p,b);trail.append(dict(role=j,accepted=yes,certificate=c))
    if yes:b=p;z=p['models'];improved=True
  if not improved:break
 return b,dict(initial_exact=cert,trail=trail,completed=time.perf_counter()<deadline)
def groups(data):
 # All pairs/triples/quads of nonconflicting singleton-source maps among
 # distinct causal target positions. Require at least one nonidentity
 # shared rule; otherwise no semantic shared mapping evidence.
 M={(i,j):L.singleton(data,(i,j)) for j in data.roles for i in range(j)}
 keys=tuple(sorted(M));out=[]
 for n in range(2,5):
  for Q in itertools.combinations(keys,n):
   if len({j for i,j in Q})!=n:continue
   C=defaultdict(set);hits=Counter()
   for k in Q:
    for x,y in M[k].items():C[x].add(y);hits[x,y]+=1
   duplicate=sum((v-1)*(len(D.field(x))+len(D.field(y))) for (x,y),v in hits.items() if v>1 and x!=y)
   if not duplicate:continue
   conflict=sum(len(y)>1 for y in C.values())
   # Common compatible cells; conflict keys abstain to identity here,
   # not inaccessible known semantics. Per-role fallback/adapter learns.
   T={x:next(iter(y)) for x,y in C.items() if len(y)==1 and x!=next(iter(y))}
   if T:out.append((duplicate,conflict,Q,T))
 out.sort(key=lambda z:(-z[0],z[1],z[2]));return out
def shared(data,baseline,deadline):
 Q=groups(data);best=baseline;trail=[];t=time.perf_counter()
 for duplicate,conflict,roles,M in Q:
  if time.perf_counter()>=deadline:break
  # One actual map object feeding all selected roles; adapters choose
  # causal source and abstain/fallback independently. Price shared once.
  P=[];loc=[]
  for i,j in roles:
   z=L.fit_provider(data,j,[M],L.adapter_candidates(data,j,i,1,0),'shared')
   P.append(z['provider']);loc.append(z)
  other=[z for z in baseline['models'] if z is not None and z['role'] not in {j for i,j in roles}]
  p=L.combine_shared(data,other,[M],P,dict(roles=roles,duplicate_proxy=duplicate,conflicts=conflict))
  info=dict(tag=p['tag'],net=p['net'],raw=p['raw'],bytes=len(p['wire']),meta=p['meta'],detail=p['detail'])
  if p['net']>best['net']:
   yes,c=exactbetter(data,p,best);info['accepted']=yes;info['certificate']=c
   if yes:best=p
  else:info['accepted']=False
  trail.append(info)
  print(json.dumps(dict(phase='shared_candidate',idx=len(trail),**info)),flush=True)
 return best,dict(eligible=len(Q),evaluated=len(trail),wall_s=time.perf_counter()-t,complete=time.perf_counter()<deadline,trail=trail)
def summary(pack):
 model=D.Model(pack['wire']);return dict(raw=pack['raw'],net=pack['net'],bytes=len(pack['wire']),meta=pack['meta'],
  sha=hashlib.sha256(pack['wire']).hexdigest(),providers=[p.__dict__|{'pre':p.pre.hex(),'sep':p.sep.hex(),'post':p.post.hex()} for p in model.P.values()],decoded_bytes=model.decoded_bytes,tag=pack.get('tag'))
def run(seconds=360):
 start=time.perf_counter();end=start+seconds;data=L.Data();bw=packbase(data.B,4)
 print(json.dumps(dict(phase='header',prep=data.prep,fit_digest=L.S.FIT,base_bytes=len(bw),base_sha=hashlib.sha256(bw).hexdigest(),budget_s=seconds)),flush=True)
 # Separate independent and shared phases; share remaining independent
 # time among still unprocessed roles, actual overrun reported.
 middle=time.perf_counter()+(end-time.perf_counter())/2;pools={}
 for j in data.roles:
  d=time.perf_counter()+max(0,middle-time.perf_counter())/(5-j)
  Q,info=rolefit(data,j,d);pools[j]=Q
  print(json.dumps(dict(phase='role',role=j,**info)),flush=True)
 baseline,bi=independent(data,pools,middle)
 print(json.dumps(dict(phase='independent',model=summary(baseline),info=bi)),flush=True)
 best,si=shared(data,baseline,end)
 print(json.dumps(dict(phase='final',independent=summary(baseline),shared=summary(best),shared_selected=best is not baseline,shared_info={k:v for k,v in si.items() if k!='trail'},
   elapsed=time.perf_counter()-start,independent_wire=baseline['wire'].hex(),best_wire=best['wire'].hex())),flush=True)
if __name__=='__main__':run()
