"""One authorized complete raw-answer Q-only plan-bank FIT experiment.
Same stopped B, physical budget, source law and exact paid admission for
native expression, raw numeric copy and literal atom-sequence controls.
No old diagnostic, no test; proposal heuristics are NOT global certificates.
"""
import sys,time,math,json,hashlib,collections,resource,itertools,struct
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from qonly_support_fit import membership,acquired,spans,canonical_align,SRC,sha,LEX,OPS,apply,render
from qonly_support import Support,Cap
from qonly_stop_launch import Observer
from qonly_base import Base,STOP
from qonly_bank_deploy import parse,copy_atoms,features,descriptor,fwire,module,pack,unpack_module,source,execute,greedy
from preflight import qcmp
from likelihood_profile import factors
from gsm_question_route import FINAL
HERE=Path(__file__).parent
TOTAL=321.9534518579999 # prior measured QPA fit total
FREE=90.0 # prior bounded full-output decision allowance
MOD_CAP=300554 # previous actual QPA model wire, equal additional cap all arms
def logF(x):return math.log(x.numerator)-math.log(x.denominator)
def save(o):
 (HERE/'qonly_bank_fit_result.json').write_text(json.dumps(o,indent=1,default=str))
def emit(kind,**o):print(json.dumps(dict(kind=kind,**o),default=str),flush=True)
def docs():
 P,meta=membership();D=[]
 with SRC.open('rb')as f:
  for _,p,n in P:
   f.seek(p);r=json.loads(f.read(n));D.append((r['question'].encode(),r['answer'].encode()))
 return D,meta
def occurrences(X):
 return tuple(s for _,s in sorted((a,s)for s,L in X.items()for a,e in L))
def contiguous(T,k):
 for i in range(len(T)):
  for n in range(1,min(k,len(T)-i)+1):yield T[i:i+n]
def native_library(D,ops,deadline):
 st=time.perf_counter();G={};records=[];stats=collections.Counter()
 for q,a in D:
  if time.perf_counter()>=deadline:return None,dict(done=len(records),wall=time.perf_counter()-st)
  L=parse(q);V=tuple(x for x,_ in L);Vset=set(V);X=spans(a);S=Support(a,V,ops,lambda i,x,y:apply(OPS[i],x,y),render,end_alphabet=b'0123456789',canonical=X,deadline=deadline)
  try:
   if not S.run():return None,dict(done=len(records),wall=time.perf_counter()-st)
   R=S.canonical_roots()
  except Cap:return None,dict(done=len(records),wall=time.perf_counter()-st)
  seen=set()
  for v,t in R.items():
   s=render(v)
   if v in Vset or s in q:continue
   z=execute(t,L);assert z is not None and z[0]==v and canonical_align(a,z[1],X)
   if t not in G:G[t]=[0,set(),set()]
   G[t][1].add(v);G[t][2].add(z[1]);seen.add(t)
  for t in seen:G[t][0]+=1
  records.append((occurrences(X),copy_atoms(q)));stats.update(S.stats)
 eligible=[t for t,(n,v,A)in G.items()if n>=2 and len(v)>=2]
 P=[('P',t)for t in sorted(eligible,key=lambda t:descriptor(('P',t)))];assert P
 kmax=max(len(a)for t in eligible for a in G[t][2])
 # All source library generation is raw TRAIN; controls get same emitted
 # sequence lengths up to actual native max, literal executed donor traces.
 LC=collections.Counter();QC=collections.Counter();Lset=set();Qset=set()
 for T,A in records:
  if time.perf_counter()>=deadline:return None,dict(done=len(records),phase='control generation cap',wall=time.perf_counter()-st)
  LC.update(set(contiguous(T,kmax)));Lset.update((s,)for s in T)
  ix={s:i for i,s in enumerate(A)};U=tuple(ix[s]for s in T if s in ix)
  QC.update(set(contiguous(U,kmax)));Qset.update((i,)for i in range(len(A)))
 Lset.update(z for z,n in LC.items()if n>=2)
 for t in eligible:Lset.update(G[t][2])
 Qset.update(z for z,n in QC.items()if n>=2)
 Q=[('Q',x)for x in sorted(Qset,key=lambda x:descriptor(('Q',x)))]
 L=[('L',x)for x in sorted(Lset,key=lambda x:descriptor(('L',x)))]
 return {'native':P,'copy':Q,'literal':L},dict(done=len(records),all_native_witnesses=len(G),recurrent_native=len(P),max_native_atoms=kmax,counts={'native':len(P),'copy':len(Q),'literal':len(L)},wall=time.perf_counter()-st,closure_stats=dict(stats))
class FastObs:
 def __init__(self,a,b,t):
  self.raw=a;self.b=b;self.t=t;self.M={};self.S={():[(0,F(1))]}
 def matches(self,s):
  if s not in self.M:
   R=[];u=self.raw.find(s)
   while u>=0:
    e=u+len(s);w=self.t[u]
    for b in self.b[u:e]:w/=b
    R.append((u,e,w));u=self.raw.find(s,u+1)
   self.M[s]=R
  return self.M[s]
 def state(self,A):
  if A not in self.S:
   z=self.state(A[:-1]);self.S[A]=Observer.propagate(z,self.matches(A[-1]))if z else []
  return self.S[A]
 def ratio(self,A):return sum((w for _,w in self.state(A)),F(0))
class LiteralTrie:
 def __init__(self,P):
  self.T=[{}];self.I=[[]]
  for i,p in enumerate(P):
   j=0
   for s in p[1]:
    if s not in self.T[j]:self.T[j][s]=len(self.T);self.T.append({});self.I.append([])
    j=self.T[j][s]
   self.I[j].append(i)
 def score(self,O):
  stack=[(0,[(0,F(1))])];R=[]
  while stack:
   i,z=stack.pop()
   if self.I[i]:
    x=sum((w for _,w in z),F(0));R.extend((j,x)for j in self.I[i])
   for s,k in self.T[i].items():
    m=O.matches(s)
    if m:
     y=Observer.propagate(z,m)
     if y:stack.append((k,y))
  return R
class Bank:
 def __init__(self,P):
  self.P=P;self.pos=[{}for p in P];self.inv=[0]*len(P);self.proposals=[];self.rows=[];self.p=None;self.gross=0.;self.attempts=collections.Counter();self.accept=[]
 def value(self,j,i):
  return F(1)if self.inv[j]>>i&1 else self.pos[j].get(i,F(0))
 def record(self,j,i,x):
  if x is None:self.inv[j]|=1<<i
  elif x:self.pos[j][i]=x

def compile_scores(D,B,banks,deadline):
 st=time.perf_counter();LT=LiteralTrie(banks['literal'].P);cnt=collections.Counter();base=0.;n=0
 for i,(q,a) in enumerate(D):
  if time.perf_counter()>=deadline:break
  b,t=B.factors(q,a);base-=math.fsum(logF(x)for x in b)-0 # common actual raw target bytes
  base-=logF(t[-1]);O=FastObs(a,b,t);L=parse(q);Q=tuple(dict.fromkeys(s for _,s in L));memo={}
  for name in ('native','copy'):
   K=banks[name]
   for j,p in enumerate(K.P):
    A=source(p,L,Q,memo)
    if A is None:K.record(j,i,None)
    elif not A:K.record(j,i,F(1))
    # Support prune before the exact alignment DP: missing one atom means
    # complete law zero. Future raw generation not constrained by target.
    elif all(s in a for s in A):K.record(j,i,O.ratio(A))
  for j,x in LT.score(O):banks['literal'].record(j,i,x)
  n+=1;cnt['source_semantic_dag_nodes']+=len(memo);cnt['matched_atom_cache']+=len(O.M);cnt['prefix_sequence_cache']+=len(O.S)
  if n%max(1,len(D)//10)==0:emit('SCORE',done=n,wall=time.perf_counter()-st)
 return dict(done=n,wall=time.perf_counter()-st,base_nll=base,stats=dict(cnt),positive_cells={k:sum(map(len,v.pos))for k,v in banks.items()})
def feature_bank(D):
 rows=[features(q)for q,a in D];C=collections.Counter(f for R in rows for f in R);F0=sorted(f for f,n in C.items()if n>=2);ix={f:i for i,f in enumerate(F0)};m=[0]*len(F0);L=[]
 for i,R in enumerate(rows):
  z=tuple(sorted(ix[f]for f in R if f in ix));L.append(z)
  for j in z:m[j]|=1<<i
 return F0,m,L
def proposals(K,N,F0,mask,rowF,deadline):
 st=time.perf_counter();allmask=(1<<N)-1;neg=math.log(255/256);made=0;gates=0
 for j,p in enumerate(K.P):
  if time.perf_counter()>=deadline:break
  V=K.pos[j];made+=1
  if not any(x>1 for x in V.values()):continue # exact no improving row
  A=allmask^K.inv[j];cb=len(descriptor(p))+1;corr=collections.defaultdict(float);g=0.
  for i,x in V.items():
   z=logF(1+x/F(255));g+=z
   for f in rowF[i]:corr[f]+=z
  # One global proposal and one best raw-only gate at minimum ticket.
  # This ranking is heuristic; exact accepted edits use actual full law.
  z=g+A.bit_count()*neg-8*(cb+len(fwire(())))*math.log(2)
  K.proposals.append((z,j,None))
  best=None
  for f,x in corr.items():
   v=x+(A&mask[f]).bit_count()*neg-8*(cb+len(fwire(F0[f])))*math.log(2);gates+=1
   if best is None or v>best[0]or v==best[0]and f<best[1]:best=(v,f)
  if best is not None:K.proposals.append((best[0],j,best[1]))
 K.proposals.sort(key=lambda x:(-x[0],x[1],-1 if x[2]is None else x[2]));K.p=[F(1)]*N
 return dict(providers_done=made,total=len(K.P),proposals=len(K.proposals),gates_scored=gates,wall=time.perf_counter()-st)
def indices(m):
 while m:
  b=m&-m;yield b.bit_length()-1;m-=b
def attempt(K,item,N,F0,mask):
 st=time.perf_counter();_,j,f=item;K.attempts['proposals']+=1;used=sum(t for p,r,t in K.rows);max_t=255-used
 if max_t<1:return False
 p=K.P[j];rf=()if f is None else F0[f];M=(((1<<N)-1)if f is None else mask[f])&~K.inv[j]
 # Repeated identical descriptor/gate not considered twice.
 if any(p==a and rf==b for a,b,t in K.rows):return False
 oldlen=len(module(K.rows));dummy=len(module(K.rows+[(p,rf,1)]));price=8*(dummy-oldlen)
 if dummy>MOD_CAP:return False
 A=[];pos=[];neg=[]
 for i in indices(M):
  d=(K.pos[j].get(i,F(0))-1)/(256*K.p[i])
  if d>0:pos.append(logF(d))
  elif d<0:neg.append(float(d))
  if d:A.append((i,d))
 if not pos:return False
 P=np.asarray(pos);U=np.asarray(neg)
 def G(t):return float(np.logaddexp(0,math.log(t)+P).sum()+np.log1p(t*U).sum())
 # Approximate concave adjacent ranking; exact certification only on
 # chosen actual integer ticket with all true raw factor changes.
 lo=1;hi=max_t
 while lo<hi:
  c=(lo+hi)//2
  if G(c+1)>G(c):lo=c+1
  else:hi=c
 t=lo;g=G(t)
 if not math.isfinite(g)or g<=price*math.log(2):K.attempts['surrogate_not_admitted']+=1;return False
 C=collections.Counter();changes=[]
 for i,d in A:
  ratio=1+t*d;assert ratio>0;factors(C,ratio);changes.append((i,K.p[i]*ratio))
 C[2]-=price;z=qcmp(C);K.attempts['exact_candidates']+=1
 if z<=0:K.attempts['exact_rejected']+=1;return False
 for i,x in changes:K.p[i]=x
 K.rows.append((p,rf,t));K.gross+=math.fsum(logF(1+t*d)for i,d in A);K.attempts['accepted']+=1
 K.accept.append(dict(provider=j,gate=f,ticket=t,wire=len(module(K.rows)),gross_nats=K.gross,seconds=time.perf_counter()-st))
 return True
def finish_bank(K,BW,D,F0,mask):
 N=len(D);assert K.p is not None
 # Exact complete matrix replay of selected physical provider/gate/tickets.
 wire=module(K.rows);assert unpack_module(wire)==K.rows and len(wire)<=MOD_CAP
 by={p:i for i,p in enumerate(K.P)};Fid={f:i for i,f in enumerate(F0)};R=[F(1)]*N
 for p,f,t in K.rows:
  j=by[p];m=((1<<N)-1)if not f else mask[Fid[f]]
  for i in indices(m&~K.inv[j]):R[i]+=F(t,256)*(K.pos[j].get(i,F(0))-1)
 assert R==K.p and all(x>0 for x in R)
 C=collections.Counter()
 for x in R:factors(C,x)
 rawgain=math.fsum(logF(x)for x in R);extra=len(wire)-len(module([]));C[2]-=8*extra
 sign=qcmp(C);assert sign>0 if K.rows else sign==0
 cp=pack(BW,K.rows)
 return dict(components=len(K.rows),module_bytes=len(wire),complete_bytes=len(cp),extra_bytes=extra,sha=sha(cp),gross_gain_nats=rawgain,paid_gain_nats=rawgain-8*extra*math.log(2),exact_paid_sign=sign,attempts=dict(K.attempts),accept=K.accept),cp
def target_number(a):
 m=FINAL.search(a)
 if m:
  try:return F(m.group().strip().replace(b',',b'').decode())
  except ValueError:pass
 return None
def free_eval(D,B,banks,deadline):
 st=time.perf_counter();cap=max(len(a)for q,a in D)+1;R={k:collections.Counter()for k in ['raw',*banks]};peak={k:0 for k in R};done=0;by={'raw':[],**{k:b.rows for k,b in banks.items()}}
 # Every document runs all models atomically with same global length cap.
 for q,a in D:
  if time.perf_counter()>=deadline:break
  y=target_number(a)
  for k,rows in by.items():
   t,ok,why,p=greedy(B,rows,q,cap)
   v=target_number(t)if ok else None;z=R[k];z['complete_stop']+=ok;z['exact_raw']+=ok and t==a;z['numeric_correct']+=ok and y is not None and v==y;z['target_numeric']+=y is not None;z['generated_bytes']+=len(t);z[why]+=1;peak[k]=max(peak[k],p)
  done+=1
  if done%max(1,len(D)//20)==0:emit('FREE',done=done,wall=time.perf_counter()-st)
 return dict(done=done,eligible=len(D),cap=cap,wall=time.perf_counter()-st,counts={k:dict(v)for k,v in R.items()},peak_states=peak)
def run():
 st=time.perf_counter();deadline=st+TOTAL;fit_end=deadline-FREE;D,meta=docs();O,acq=acquired();assert O==(0,1,3,4)
 out=dict(scope='existing nested QPA FIT only, full raw answer stopped likelihood and free output; no diagnostic',membership=meta,acquired=acq,prior_support_s=28.84460727500118,total_cap=TOTAL,free_reserve=FREE,module_cap=MOD_CAP)
 P,G=native_library(D,O,fit_end);out['library']=G;emit('LIBRARY',**G)
 if P is None:
  out.update(status='source proposal preparation unresolved',wall=time.perf_counter()-st);save(out);return
 s=time.perf_counter();B=Base.fit(D,5);BW=B.pack();out['base']=dict(order=5,bytes=len(BW),sha=sha(BW),wall=time.perf_counter()-s,contexts=sum(map(len,B.C)))
 emit('BASE',**out['base'])
 banks={k:Bank(v)for k,v in P.items()}
 C=compile_scores(D,B,banks,fit_end);out['score_compile']=C;emit('SCORE_COMPLETE',**C)
 if C['done']!=len(D):
  out.update(status='common exact source matrix unresolved',wall=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);save(out);return
 F0,mask,rowF=feature_bank(D);out['features']=len(F0);out['proposal']={}
 for k,K in banks.items():
  z=proposals(K,len(D),F0,mask,rowF,fit_end);out['proposal'][k]=z;emit('PROPOSAL',arm=k,**z)
 if any(z['providers_done']!=z['total']for z in out['proposal'].values()):
  out.update(status='common proposal menu unresolved',wall=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);save(out);return
 # Round-robin actual proposal admissions; charge per-arm actual spent CPU.
 I={k:0 for k in banks};spent=collections.Counter();done=False
 while time.perf_counter()<fit_end:
  done=True
  for k,K in banks.items():
   if I[k]>=len(K.proposals)or sum(t for p,f,t in K.rows)>=255:continue
   if time.perf_counter()>=fit_end:break
   done=False;s=time.perf_counter();z=attempt(K,K.proposals[I[k]],len(D),F0,mask);I[k]+=1;spent[k]+=time.perf_counter()-s
   if z:emit('ACCEPT',arm=k,**K.accept[-1],wall=time.perf_counter()-st)
  if done:break
 out['train']={}
 for k,K in banks.items():
  r,cp=finish_bank(K,BW,D,F0,mask);r.update(processed_proposals=I[k],proposal_count=len(K.proposals),train_wall=spent[k],full_nll=C['base_nll']-r['gross_gain_nats'])
  out['train'][k]=r;(HERE/f'qonly_bank_{k}.bin').write_bytes(cp);emit('FROZEN',arm=k,**{a:b for a,b in r.items()if a!='accept'})
 (HERE/'qonly_bank_base.bin').write_bytes(pack(BW,[]))
 out['before_free_wall']=time.perf_counter()-st;save(out)
 if any(K.rows for K in banks.values())and time.perf_counter()<deadline:out['free']=free_eval(D,B,banks,deadline)
 else:out['free']=dict(done=0,reason='no paid native/control or no remaining budget')
 out.update(status='completed bounded FIT bank and paired free evidence, no heldout',wall=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 save(out);emit('FINAL',status=out['status'],wall=out['wall'],free=out['free'],peak_rss_kib=out['peak_rss_kib'])
if __name__=='__main__':run()
