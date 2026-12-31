"""Exact global variable-length rule edits for pooled normalization/role adapters.
Candidate generation from raw residual strings, no normalizer gold alignment.
"""
import time,math,itertools,hashlib
from collections import defaultdict,Counter
from dataclasses import replace
import numpy as np
import pretrain_native_shared_normalizer_deploy_20261231 as D
import pretrain_native_shared_normalizer_learner_20261231 as L
import pretrain_native_shared_normalizer_cert_20261231 as C
def decode_maps(w):
 # Exact finite acyclic prior graph, only before domain-extension merge.
 model=D.Model(w);out=[]
 for M in model.M:
  if isinstance(M,D.DictMap):out.append(dict(M.M));continue
  m={}
  def visit(q,x,y):
   f,E=M.S[q]
   if f is not None:m[x]=y+f
   for a,(p,j) in E.items():visit(j,x+bytes([a]),y+p)
  visit(M.r,b'',M.p);out.append(m)
 return out,list(model.P.values())
def solve_token(X,Y,a,M):
 """Exact one globally tied unknown output chunk for all occurrences of a."""
 Q=[];k=0;fixed=0
 for x in X:
  if x==a:Q.append(None);k+=1
  else:
   y=M.get(x);v=(x,) if y is None else tuple(y.split(b' ')) if y else ()
   Q.append(v);fixed+=len(v)
 if not k or len(Y)<fixed or (len(Y)-fixed)%k:return None
 n=(len(Y)-fixed)//k;pos=0;v=None
 for q in Q:
  if q is None:
   z=Y[pos:pos+n];pos+=n
   if v is None:v=z
   elif v!=z:return None
  else:
   if Y[pos:pos+len(q)]!=q:return None
   pos+=len(q)
 assert pos==len(Y) and v is not None
 return D.canonical(v)
def residual(X,Y):
 # Minimal differing span proposal plus boundary context for insertion.
 p=0
 while p<min(len(X),len(Y)) and X[p]==Y[p]:p+=1
 q=0
 while q<min(len(X),len(Y))-p and X[len(X)-1-q]==Y[len(Y)-1-q]:q+=1
 a=X[p:len(X)-q];b=Y[p:len(Y)-q]
 if a:
  if a!=b:yield D.canonical(a),D.canonical(b)
 elif b:
  if p:yield D.canonical(X[p-1:p]),D.canonical(X[p-1:p]+b)
  if p<len(X):yield D.canonical(X[p:p+1]),D.canonical(b+X[p:p+1])
class Overlay:
 def __init__(self,M,a,v):self.M=M;self.a=a;self.v=v
 def get(self,x):return self.v if x==self.a else self.M.get(x)
def local_log(data,j,i,y,g):
 if y is None:return 0.
 la=math.log1p(-g/256)
 return float(np.logaddexp(la,math.log(g/256)+data.logs[j][i])) if y==data.fields[i][j] else la
def full(data,maps,P):
 # Refit gates on actual full raw predictions and actual complete code.
 Q=[];raw=0.;detail={}
 for p in P:
  Y=data.predict(p,maps);g,v,a,h=data.fitgate(p.role,Y);Q.append(replace(p,gate=g));raw+=v
  detail[p.role]=dict(raw=v,active=a,hits=h,gate=g)
 w,meta=D.pack(maps,Q)
 return dict(maps=maps,providers=Q,wire=w,raw=raw,net=raw-len(w)*8*L.LN2,meta=meta,detail=detail)
def exact(data,a,b):
 return C.exactcmp(data.factors_model(D.Model(a['wire'])),data.factors_model(D.Model(b['wire'])),8*(len(a['wire'])-len(b['wire'])))
def token_proposals(data,maps,P,k):
 M=maps[k];users=[p for p in P if p.kind==1 and p.map==k and p.adapter<0]
 occ=defaultdict(set);cand=defaultdict(set)
 for p in users:
  j=p.role
  for i,row in enumerate(data.toks):
   X=tuple(row[p.source]);Y=tuple(row[j])
   for a in set(X):occ[a].add((j,i))
   U,_=D.expand(X,D.DictMap(M))
   if U==Y:continue
   for a in set(X):
    z=solve_token(X,Y,a,M)
    if z is not None:
     v=None if z==a else z
     if M.get(a)!=v:cand[a].add(v)
 for a in M:cand[a].add(None)
 return users,occ,cand
def adapter_proposals(data,maps,p,k):
 # Existing token normalization, role-specific variable-length phrase
 # adapter. Keep all actually occurring phrase keys, include newly
 # reachable longest matches, no old trace-only masking.
 M=maps[k];X=[];cand=defaultdict(set);occ=defaultdict(set)
 for i,row in enumerate(data.toks):
  q=tuple(row[p.source])
  if p.map>=0:q,_=D.expand(q,D.DictMap(maps[p.map]))
  X.append(q);y=tuple(row[p.role]);cur,_=D.phrase(q,D.DictMap(M))
  if cur==y:continue
  # Residual proposal on pre-adapter operand; actual candidates re-run
  # whole entire longest-match program, not assumed isolated residual.
  for a,v in residual(q,y):
   if M.get(a)!=v:cand[a].add(None if v==a else v)
 for a in M:cand[a].add(None)
 keys=set(cand)
 for i,q in enumerate(X):
  for s in range(len(q)):
   for t in range(s+1,len(q)+1):
    x=D.canonical(q[s:t])
    if x in keys:occ[x].add((p.role,i))
 # Pure unique-input literal insertions already matched by whole
 # lookup control. Reusable phrase proposals only in this search;
 # existing deletion/edits retained, not mathematical exclusion.
 cand={a:v for a,v in cand.items() if a in M or len({X[i] for j,i in occ[a]})>1}
 return [p],occ,cand
def edits(data,pack,k,users,occ,cand,deadline):
 maps=pack['maps'];M=maps[k];P={p.role:p for p in users};D0=[D.DictMap(x) for x in maps]
 base={j:{} for j in P};rank=[];tested=0;affected=0
 for a,values in sorted(cand.items()):
  if time.perf_counter()>=deadline:break
  rr=occ.get(a,())
  if not rr and a not in M:continue
  best=None
  for v in sorted(values,key=lambda x:(x is not None,x or b'')):
   if v==M.get(a):continue
   A=list(D0);A[k]=Overlay(M,a,v);delta=0.
   for j,i in rr:
    p=P[j];row=data.fields[i][:j]
    if i not in base[j]:base[j][i]=local_log(data,j,i,D.predict(p,row,D0),p.gate)
    new=D.predict(p,row,A);delta+=local_log(data,j,i,new,p.gate)-base[j][i]
   b=0 if v is None else len(D.field(a))+len(D.field(v));old=0 if a not in M else len(D.field(a))+len(D.field(M[a]))
   proxy=delta-8*L.LN2*(b-old);tested+=1;affected+=len(rr)
   z=(proxy,delta,a,v,rr)
   if best is None or (proxy,delta)>(best[0],best[1]):best=z
  if best is not None and (best[0]>0 or best[1]>0):rank.append(best)
 # Batch nonoverlapping raw event support: likelihood effects at fixed
 # gates additive, compressed code never assumed additive.
 rank.sort(key=lambda x:(-x[0],-x[1],x[2]));batches=[];seen=set()
 for name,filter in [('proxy',lambda z:z[0]>0),('raw',lambda z:z[1]>0)]:
  touched=set();Q=[]
  for z in rank:
   if not filter(z) or touched.intersection(z[4]):continue
   Q.append(z);touched.update(z[4])
  key=tuple((z[2],z[3]) for z in Q)
  if Q and key not in seen:seen.add(key);batches.append((name,Q))
 b=pack;trail=[]
 for name,Q in batches:
  if time.perf_counter()>=deadline:break
  N=dict(M)
  for proxy,delta,a,v,rr in Q:
   if v is None:N.pop(a,None)
   else:N[a]=v
  Z=list(maps);Z[k]=N;a=full(data,Z,pack['providers']);info=dict(name=name,edits=len(Q),raw=a['raw'],net=a['net'],bytes=len(a['wire']))
  if a['net']>b['net']:
   yes,cert=exact(data,a,b);info['accepted']=yes;info['certificate']=cert
   if yes:b=a
  else:info['accepted']=False
  trail.append(info)
 return b,dict(map_id=k,users=[p.role for p in users],candidate_keys=len(cand),evaluated=tested,affected_event_replays=affected,
  rank_candidates=len(rank),batches=trail,complete_proposals=time.perf_counter()<deadline)
def refine(data,w,seconds=90):
 start=time.perf_counter();end=start+seconds;maps,P=decode_maps(w)
 F0=data.factors_model(D.Model(w));v=sum(L.logfrac(r) for x in F0.values() for r in x)
 b=dict(maps=maps,providers=P,wire=w,raw=v,net=v-len(w)*8*L.LN2,meta={},detail={})
 a=full(data,maps,P);trail=[]
 if a['wire']!=w and a['net']>b['net']:
  yes,c=exact(data,a,b);trail.append(dict(type='initial_repack',accepted=yes,certificate=c))
  if yes:b=a
 elif a['wire']==w:b=a
 # Actual shared tokens first if any map served multiple roles; then all.
 K=sorted({p.map for p in P if p.kind==1 and p.map>=0},key=lambda k:-sum(p.map==k for p in P))
 for q,k in enumerate(K):
  t=time.perf_counter();d=t+max(0,end-t)/(len(K)-q+len(P))
  if any((p.map==k and p.kind!=1) or p.adapter==k or (p.map==k and p.adapter>=0) for p in b['providers']):continue
  U,O,C0=token_proposals(data,b['maps'],b['providers'],k)
  a,info=edits(data,b,k,U,O,C0,d);trail.append(dict(type='token',**info));b=a
 # Role-specific adapter birth on actual source field (copy/expansion)
 # or shared latent stream; direct independent model gets same option.
 for q,p0 in enumerate(b['providers']):
  if time.perf_counter()>=end:break
  p=next(p for p in b['providers'] if p.role==p0.role)
  if p.kind not in (0,1):continue
  if p.adapter>=0:continue
  k=len(b['maps']);M=list(b['maps'])+[{}];P=list(b['providers'])
  z=replace(p,kind=1,adapter=k)
  P=[z if x.role==p.role else x for x in P];a=full(data,M,P)
  t=time.perf_counter();d=t+max(0,end-t)/(len(P)-q)
  U,O,C0=adapter_proposals(data,M,z,k);a,info=edits(data,a,k,U,O,C0,d)
  yes,cert=exact(data,a,b) if a['net']>b['net'] else (False,None)
  info['birth_accepted']=yes;info['birth_exact']=cert;trail.append(dict(type='adapter',role=p.role,**info))
  if yes:b=a
 return b,dict(trail=trail,wall_s=time.perf_counter()-start,complete=time.perf_counter()<end)
