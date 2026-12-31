from pac_execution import *
from path_action_controller import Model,Data
from random import Random
from time import perf_counter
import json,resource
t0=perf_counter();g=Random(381);keys=tuple(bytes([65+i])for i in range(8));base=b'x'
def rows(P,nobs):
 out=[]
 for i in range(nobs):
  q=tuple(F(g.randint(1,7))for _ in range(3));y=g.randrange(3)
  if i%13:rr=[(F(g.randint(1,4),g.randint(1,4)),P[g.randrange(len(P))])for _ in range(1+i%7)]
  else:rr=[]
  out.append((q,y,rr,1+i%3))
 return out
paths=[tuple(g.choice(keys)for _ in range(g.randrange(0,18)))for i in range(48)]
D=Data(rows(paths,90),3);n=0
def M(a,b=3,T=(2,3,1)):return Model(base,3,{k:v for k,v in zip(keys,a)if v},b,T)
# Same raw laws and exact paid counted products on each path execution route.
for route in ('direct','bits','prefix-full','balanced-full'):
 C=Compiler(D,replays=4,force_prepare=True)
 for i in range(5):
  A=tuple(g.randrange(4)for _ in keys);m=M(A)
  e=C.run(m,force=route);assert C.candidate['S']==D.signature(m.actions);assert e==D.occupancy(C.candidate['S'])
  assert C.paid()==D.replay(m)
  laws=C.laws()
  for (b,y,I,c),q in zip(D.obs,laws):
   pp=[(w,D.raw_paths[p])for p,w in I];assert q==m.law(b,pp)
  C.commit();n+=1
# Simultaneous dirty update, zero/reused state, do not commit a refused candidate.
for mode in ('prefix','balanced'):
 C=Compiler(D,replays=8,force_prepare=True)
 a=[1,2,0,3,0,0,1,0];m=M(a);C.run(m,force=mode+'-full');C.commit()
 for j in range(12):
  i=g.randrange(len(keys));a[i]=(a[i]+g.randint(1,3))%4;m=M(a)
  e=C.run(m,force=mode+'-delta');assert C.candidate['S']==D.signature(m.actions) and C.paid()==D.replay(m);n+=1
  if j%3==0:C.commit()
  else:C.candidate=None # next edit relative to actual committed model
 # Readout only. Ensure repeated map but new proper tickets.
 x=C.current['A'];a=[x.get(i,0)for i in range(len(keys))];m=M(a,4,(1,5,3));e=C.run(m)
 assert C.candidate['route']=='reuse' and C.paid()==D.replay(m);n+=1
 C.commit()
 a[0]=(a[0]+1)%4;m=M(a)
 try:C.run(m,B=Budget(work=0),force=mode+'-delta');raise AssertionError("cap")
 except Refused:pass
 assert C.candidate is None
# Larger repeated-prefix structural fixture; known exact direct reference.
# All paths differ near tail; 9 bit choices in key sequence, not a particular target.
k2=tuple(('x%02d'%i).encode()for i in range(24))
prefix=tuple(k2[(i*7)%24]for i in range(80))
P=[prefix+tuple(k2[2*j+((i>>j)&1)]for j in range(9))for i in range(512)]
keys=k2;D=Data([(tuple(F(1,3)for _ in range(3)),i%3,[(F(1),p)for p in P],1)for i in range(3)],3)
A={k:1+(i%3)for i,k in enumerate(keys[:12])};m=Model(base,3,A,3,(2,1,3))
ts=perf_counter();C=Compiler(D,replays=6,force_prepare=True);prep=perf_counter()-ts
ts=perf_counter();S=D.signature(A);v=D.occupancy(S);direct_s=perf_counter()-ts
routes={}
for r in ('prefix-full','balanced-full','bits'):
 ts=perf_counter();assert C.run(m,force=r)==v and C.candidate['S']==S;routes[r]=perf_counter()-ts
# One same semantics changed key candidate and actual retained updates; charge prep.
C.run(m,force='prefix-full');C.commit();A=A.copy();A[keys[-1]]=1;m=Model(base,3,A,3,(2,1,3));ts=perf_counter();e=C.run(m);auto=perf_counter()-ts;assert C.candidate['S']==D.signature(A) and e==D.occupancy(C.candidate['S'])
print(json.dumps(dict(exact_cases=n,paths=len(D.paths),path_tokens=D.path_tokens,occupancy_records=D.weight_records,compiled_records=C.compiled_records,prep_s=prep,direct_s=direct_s,route_s=routes,auto_s=auto,auto_route=C.candidate['route'],plans=C.candidate['plans'],dag_nodes={k:len(v.node)for k,v in C.dags.items()},total_s=perf_counter()-t0,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
