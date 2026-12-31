"""Approved indexed log-source compiler preflight, conditional full FIT only
if measured same-input throughput and cost forecast admit it. Exact source
replay of every candidate admission; no approximate committed likelihood.
"""
import sys,time,math,json,collections,resource,struct
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from qonly_bank_fit import (docs,acquired,native_library,feature_bank,indices,free_eval,
    TOTAL,FREE,MOD_CAP,logF,sha,descriptor,fwire,module,pack,unpack_module,qcmp,factors,
    source,parse,copy_atoms,Observer,emit)
from qonly_base import Base,STOP,uv
from qonly_sparse_source import IndexedLiteral,CopyTrie
from qonly_log_source import LogObs,logadd,literal_scores,copy_scores,SparseScores,NEG
HERE=Path(__file__).parent
OLD_DONE=712;OLD_BLOCK=484
OLD_CELLS={'native':28270,'copy':416236,'literal':1162138}
OLD_BANK=232.12520163900263;OLD_SUPPORT=28.84460727500118
def save(o):
 (HERE/'qonly_index_fit_result.json').write_text(json.dumps(o,indent=1,default=str))
def nd(B,k,v,y):
 N,T,D=B.root;n=2*D.get(y,0)+1;d=2*N+257
 for m in range(1,k+1):
  r=B.R[m].get(v&B.mask[m])
  if r is not None:
   N,T,D=r;n=D.get(y,0)*d+T*n;d=(N+T)*d
 return n,d
def log_factors(B,q,a):
 k,v=B.context(q+b'\n');L=[];T=[]
 for x in a:
  n,d=nd(B,k,v,x);L.append(math.log(n)-math.log(d));n,d=nd(B,k,v,STOP);T.append(math.log(n)-math.log(d))
  v=((v<<8)|x)&B.mask[B.order];k=min(B.order,k+1)
 n,d=nd(B,k,v,STOP);T.append(math.log(n)-math.log(d));return L,T
class LogFromLogs(LogObs):
 def __init__(self,a,b,t,A):
  self.raw=a;self.A=A;self.occ=A.match(a);self.logt=t;self.prefix=[0.]
  for x in b:self.prefix.append(self.prefix[-1]+x)
  self.M={};self.S={():[(0,0.)]}
class LBank:
 def __init__(self,P):
  self.P=P;self.S=SparseScores(len(P));self.inv=[0]*len(P);self.rows=[];self.proposals=[];self.p=None;self.accept=[];self.ledger=[];self.attempts=collections.Counter()
 def counts(self):return sum(map(len,self.S.ids))
class LocalExact:
 # Actual exact raw base factors only at matching native atom segments.
 def __init__(self,B,q,a):
  self.B=B;self.q=q+b'\n';self.a=a;self.cache={};self.M={};self.S={():[(0,F(1))]}
 def p(self,i,y):
  z=(i,y)
  if z not in self.cache:
   h=(self.q+self.a[:i])[-self.B.order:] if self.B.order else b''
   self.cache[z]=self.B.p(h,y)
  return self.cache[z]
 def matches(self,s):
  if s not in self.M:
   R=[];u=self.a.find(s)
   while u>=0:
    e=u+len(s);w=self.p(u,STOP)
    for i in range(u,e):w/=self.p(i,self.a[i])
    R.append((u,e,w));u=self.a.find(s,u+1)
   self.M[s]=R
  return self.M[s]
 def ratio(self,A):
  z=[(0,F(1))]
  for s in A:
   z=Observer.propagate(z,self.matches(s))
   if not z:return F(0)
  return sum((w for _,w in z),F(0))
def block(D,parsed,B,K,I,C,start,end,deadline):
 st=time.perf_counter();g=0.;n=start;cnt=collections.Counter()
 for i in range(start,end):
  if time.perf_counter()>=deadline:break
  q,a=D[i];L,Q=parsed[i];b,t=log_factors(B,q,a);g-=math.fsum(b)+t[-1];O=LogFromLogs(a,b,t,I.A);memo={}
  N=K['native']
  for j,p in enumerate(N.P):
   s=source(p,L,Q,memo)
   if s is None:N.inv[j]|=1<<i
   else:
    x=O.ratio_log(s)
    if x!=NEG:N.S.add(j,i,x)
  Z,cc=copy_scores(C,Q,O);cnt['copy_edges']+=cc
  for j,x in Z:K['copy'].S.add(j,i,x)
  Z,cc=literal_scores(I,O);cnt['literal_edges']+=cc
  for j,x in Z:K['literal'].S.add(j,i,x)
  n=i+1;cnt['matched_patterns']+=len(O.occ);cnt['native_dag_nodes']+=len(memo)
  if n%484==0:emit('SCORE',done=n,part_wall=time.perf_counter()-st,positive={a:k.counts()for a,k in K.items()})
 return dict(start=start,end=n,wall=time.perf_counter()-st,base_nll=g,stats=dict(cnt),positive={a:k.counts()for a,k in K.items()},payload={a:k.S.payload()for a,k in K.items()})
def prop(K,N,F0,mask,rowF,deadline,store=True):
 st=time.perf_counter();allmask=(1<<N)-1;neg=math.log(255/256);made=0;gates=0;R=[]
 for j,p in enumerate(K.P):
  if time.perf_counter()>=deadline:break
  made+=1;L=K.S.logs[j]
  if not any(x>0 for x in L):continue # proposal heuristic only
  A=allmask&~K.inv[j];cb=len(descriptor(p))+1;corr=collections.defaultdict(float);g=0.
  for i,x in K.S.items(j):
   assert i<N
   z=logadd(0.,x-math.log(255));g+=z
   for f in rowF[i]:corr[f]+=z
  z=g+A.bit_count()*neg-8*(cb+len(fwire(())))*math.log(2);R.append((z,j,None))
  best=None
  for f,x in corr.items():
   v=x+(A&mask[f]).bit_count()*neg-8*(cb+len(fwire(F0[f])))*math.log(2);gates+=1
   if best is None or v>best[0]or v==best[0]and f<best[1]:best=(v,f)
  if best is not None:R.append((best[0],j,best[1]))
 R.sort(key=lambda x:(-x[0],x[1],-1 if x[2]is None else x[2]))
 if store:K.proposals=R;K.p=[F(1)]*N
 return dict(providers_done=made,total=len(K.P),proposals=len(R),gates_scored=gates,wall=time.perf_counter()-st)
def exact_ratio(D,parsed,B,p,i):
 q,a=D[i];L,Q=parsed[i];s=source(p,L,Q,{})
 if s is None:return F(1),True
 return LocalExact(B,q,a).ratio(s),False
def replay_pilot(D,parsed,B,K,N,deadline):
 st=time.perf_counter()
 # Stress representative picked by largest already observed positive cell
 # count, not output correctness or score. No training/model selection.
 j=max(range(len(K.P)),key=lambda j:(len(K.S.ids[j]),-j));P=K.P[j];L=dict(K.S.items(j));mx=0.;n=0
 for i in range(N):
  if time.perf_counter()>=deadline:break
  x,invalid=exact_ratio(D,parsed,B,P,i);assert invalid==bool(K.inv[j]>>i&1)
  if not invalid:
   assert (i in L)==bool(x)
   if x:mx=max(mx,abs(logF(x)-L[i]))
  n+=1
 return dict(provider=j,positive_in_prefix=len(L),done=n,max_display_log_difference=mx,wall=time.perf_counter()-st)
def try_birth(K,item,N,F0,mask,D,parsed,B,deadline):
 st=time.perf_counter();_,j,f=item;K.attempts['proposals']+=1;used=sum(t for p,r,t in K.rows);max_t=255-used
 if max_t<1:return False
 p=K.P[j];g=()if f is None else F0[f];M=(((1<<N)-1)if f is None else mask[f])&~K.inv[j]
 if any(p==a and g==b for a,b,t in K.rows):return False
 old=len(module(K.rows));new=len(module(K.rows+[(p,g,1)]));price=8*(new-old)
 if new>MOD_CAP:return False
 L=dict(K.S.items(j));A=list(indices(M));pos=[];neg=[]
 for i in A:
  x=L.get(i,NEG);p0=logF(K.p[i])+math.log(256)
  if x>0:
   a=math.log(math.expm1(x))if x<math.log(2)else x+math.log1p(-math.exp(-x))
   pos.append(a-p0)
  elif x<0:neg.append(-math.exp(-p0)*(-math.expm1(x)if x!=NEG else 1.))
 if not pos:return False
 P=np.asarray(pos);U=np.asarray(neg)
 def G(t):return float(np.logaddexp(0,math.log(t)+P).sum()+np.log1p(t*U).sum())
 lo=1;hi=max_t
 while lo<hi:
  c=(lo+hi)//2
  if G(c+1)>G(c):lo=c+1
  else:hi=c
 t=lo;gg=G(t)
 if not math.isfinite(gg)or gg<=price*math.log(2):K.attempts['surrogate_not_admitted']+=1;return False
 if time.perf_counter()>=deadline:return False
 # Exact complete actual tied replay on EVERY affected raw row, including
 # unsupported zero rows, with actual Q-only execution and fixed B.
 C=collections.Counter();changes=[];led=[];rawgain=0.
 for i in A:
  r,invalid=exact_ratio(D,parsed,B,p,i);assert not invalid
  d=F(t,256)*(r-1);x=K.p[i]+d;assert x>0
  if d:factors(C,x/K.p[i]);rawgain+=logF(x/K.p[i]);changes.append((i,x))
  led.append((i,r))
 C[2]-=price;z=qcmp(C);K.attempts['exact_candidates']+=1;K.attempts['exact_rows']+=len(A)
 if z<=0:K.attempts['exact_rejected']+=1;return False
 for i,x in changes:K.p[i]=x
 K.rows.append((p,g,t));K.ledger.append(led);K.attempts['accepted']+=1
 K.accept.append(dict(provider=j,gate=f,ticket=t,wire=len(module(K.rows)),gain_nats=rawgain,exact_rows=len(A),seconds=time.perf_counter()-st))
 return True
def finish(K,BW,N):
 wire=module(K.rows);assert unpack_module(wire)==K.rows and len(wire)<=MOD_CAP;R=[F(1)]*N
 assert len(K.rows)==len(K.ledger)
 for (p,g,t),A in zip(K.rows,K.ledger):
  for i,r in A:R[i]+=F(t,256)*(r-1)
 assert R==K.p and all(x>0 for x in R)
 C=collections.Counter()
 for x in R:factors(C,x)
 gain=math.fsum(logF(x)for x in R);extra=len(wire)-len(module([]));C[2]-=8*extra
 sg=qcmp(C);assert sg>0 if K.rows else sg==0
 cp=pack(BW,K.rows);return dict(components=len(K.rows),module_bytes=len(wire),complete_bytes=len(cp),extra_bytes=extra,sha=sha(cp),gross_gain_nats=gain,paid_gain_nats=gain-8*extra*math.log(2),exact_paid_sign=sg,attempts=dict(K.attempts),accept=K.accept),cp
def run():
 st=time.perf_counter();deadline=st+TOTAL;fit_end=deadline-FREE
 D,meta=docs();O,acq=acquired();assert O==(0,1,3,4)
 out=dict(scope='compiler-only actual same FIT preflight; conditional full exact-paid learning only if cost fits',membership=meta,acquired=acq,old_exact_bank_s=OLD_BANK,old_support_s=OLD_SUPPORT,new_cap=TOTAL,free_reserve=FREE,module_cap=MOD_CAP)
 P,G=native_library(D,O,fit_end);out['library']=G;emit('LIBRARY',**G)
 if P is None:out.update(status='library unresolved',wall=time.perf_counter()-st);save(out);return
 assert {k:len(v)for k,v in P.items()}=={'native':885,'copy':9470,'literal':56387}
 ss=time.perf_counter();B=Base.fit(D,5);BW=B.pack();assert sha(BW)=='4b4972bb44978492daa72e93185f123514d69975817749125c51057aea1b5845';out['base']=dict(bytes=len(BW),sha=sha(BW),wall=time.perf_counter()-ss)
 # Persist reusable actual model/source code (not raw corpus) in isolated scratch.
 (HERE/'qonly_index_base.bin').write_bytes(BW)
 for name,v in P.items():
  b=b'QCL1'+uv(len(v))+b''.join(uv(len(descriptor(p)))+descriptor(p)for p in v);(HERE/f'qonly_index_library_{name}.bin').write_bytes(b)
 parsed=[(parse(q),copy_atoms(q))for q,a in D]
 K={k:LBank(v)for k,v in P.items()};I=IndexedLiteral(P['literal']);C=CopyTrie(P['copy']);K['copy'].inv=list(C.invalid_masks([len(x[1])for x in parsed]))
 F0,mask,rowF=feature_bank(D);out['features']=len(F0);out['preflight']=[]
 for lo,hi in ((0,OLD_BLOCK),(OLD_BLOCK,OLD_DONE)):
  z=block(D,parsed,B,K,I,C,lo,hi,fit_end);out['preflight'].append(z);emit('PREFLIGHT',**z)
  if z['end']!=hi:out.update(status='compiler preflight incomplete',wall=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);save(out);return
 assert out['preflight'][-1]['positive']==OLD_CELLS
 r=max(z['wall']/(z['end']-z['start'])for z in out['preflight']);remaining_source=r*(len(D)-OLD_DONE)
 out['forecast']=dict(max_observed_sec_per_row=r,remaining_source_s=remaining_source,source_ratio_speedup_old=200.27948283099977/sum(z['wall']for z in out['preflight']),after_source_remaining=fit_end-time.perf_counter()-remaining_source)
 emit('FORECAST_SOURCE',**out['forecast'])
 if out['forecast']['after_source_remaining']<=0:
  out.update(status='stop: measured source forecast cannot fit full matrix',wall=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);save(out);return
 # Only if source throughput enough, measure proposal and exact candidate
 # replay cost on the same completed prefix. These pilot proposals discarded.
 out['proposal_pilot']={};out['replay_pilot']={}
 for name,k in K.items():
  z=prop(k,OLD_DONE,F0,mask,rowF,fit_end,False);out['proposal_pilot'][name]=z;emit('PROPOSAL_PILOT',arm=name,**z)
  if z['providers_done']!=z['total']:out.update(status='proposal cost pilot incomplete',wall=time.perf_counter()-st);save(out);return
 for name,k in K.items():
  z=replay_pilot(D,parsed,B,k,OLD_DONE,fit_end);out['replay_pilot'][name]=z;emit('REPLAY_PILOT',arm=name,**z)
  if z['done']!=OLD_DONE:out.update(status='exact replay cost pilot incomplete',wall=time.perf_counter()-st);save(out);return
 scale=len(D)/OLD_DONE;prop_full=sum(z['wall']for z in out['proposal_pilot'].values())*scale;replay_one_each=sum(z['wall']for z in out['replay_pilot'].values())*scale
 # Empirical conservative source max block + full observed-cost scaling;
 # this is a forecast, not a proof, and actual deadline remains binding.
 projected=remaining_source+prop_full+replay_one_each
 out['forecast'].update(full_proposal_s=prop_full,one_exact_replay_per_arm_s=replay_one_each,projected_remaining_fit_s=projected,actual_remaining_fit_s=fit_end-time.perf_counter())
 emit('FORECAST_FULL',**out['forecast'])
 if projected>=out['forecast']['actual_remaining_fit_s']:
  out.update(status='stop: measured complete source+proposal+minimum replay forecast does not fit',wall=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);save(out);return
 z=block(D,parsed,B,K,I,C,OLD_DONE,len(D),fit_end);out['remaining_compile']=z;emit('COMPILE',**z)
 if z['end']!=len(D):out.update(status='full approximate proposal matrix unresolved',wall=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);save(out);return
 base_nll=sum(v['base_nll']for v in out['preflight'])+z['base_nll'];out['base_nll']=base_nll
 out['proposal']={}
 for name,k in K.items():
  z=prop(k,len(D),F0,mask,rowF,fit_end);out['proposal'][name]=z;emit('PROPOSAL',arm=name,**z)
  if z['providers_done']!=z['total']:out.update(status='full proposal menu unresolved',wall=time.perf_counter()-st);save(out);return
 I0={k:0 for k in K};spent=collections.Counter()
 while time.perf_counter()<fit_end:
  done=True
  for name,k in K.items():
   if I0[name]>=len(k.proposals)or sum(t for p,f,t in k.rows)>=255:continue
   if time.perf_counter()>=fit_end:break
   done=False;ss=time.perf_counter();ok=try_birth(k,k.proposals[I0[name]],len(D),F0,mask,D,parsed,B,fit_end);I0[name]+=1;spent[name]+=time.perf_counter()-ss
   if ok:emit('ACCEPT',arm=name,**k.accept[-1],wall=time.perf_counter()-st)
  if done:break
 out['train']={}
 for name,k in K.items():
  r,cp=finish(k,BW,len(D));r.update(processed_proposals=I0[name],proposal_count=len(k.proposals),train_wall=spent[name],full_nll=base_nll-r['gross_gain_nats'])
  out['train'][name]=r;(HERE/f'qonly_index_{name}.bin').write_bytes(cp);emit('FROZEN',arm=name,**{j:v for j,v in r.items()if j!='accept'})
 out['before_free_wall']=time.perf_counter()-st;save(out)
 if any(k.rows for k in K.values())and time.perf_counter()<deadline:out['free']=free_eval(D,B,K,deadline)
 else:out['free']=dict(done=0,reason='no paid branch or no time')
 out.update(status='bounded full FIT with exact paid replay and paired free evaluation, no heldout',wall=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);save(out);emit('FINAL',status=out['status'],wall=out['wall'],free=out['free'])
if __name__=='__main__':run()
