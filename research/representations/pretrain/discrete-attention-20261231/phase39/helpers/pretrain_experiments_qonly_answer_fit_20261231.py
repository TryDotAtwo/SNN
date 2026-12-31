"""One authorized old nested FIT answer-only class task.
Separate declared terminal-number target derived from raw response, Q-only
native root value source. Strong proper paid class histogram baseline.
Exact ordered conditional 8-bit overlay admissions; no raw LM/heldout claim.
"""
import sys,time,math,json,collections,resource,hashlib,struct
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from qonly_bank_fit import docs,feature_bank,indices,MOD_CAP,sha,logF,emit
from qonly_answer_deploy import (ClassBase,Hist,target,universe,parse,unique_values,features,
    descriptor,pread,fwire,rowwire,module,unpack_module,pack,unpack,root_eval,output,uv,Cursor,render)
from preflight import qcmp
from likelihood_profile import factors
HERE=Path(__file__).parent
TOTAL=224.2346923619989;FREE=90.0
def save(o):
 (HERE/'qonly_answer_fit_result.json').write_text(json.dumps(o,indent=1,default=str))
def nll(P):return -math.fsum(logF(x)for x in P)
def compare_ratios(v,price):
 C=collections.Counter()
 for x in v:factors(C,x)
 C[2]-=price
 return qcmp(C)
def native_library():
 p=HERE/'qonly_index_library_native.bin';raw=p.read_bytes();r=Cursor(raw);assert r.take(4)==b'QCL1';P=[]
 for _ in range(r.u()):
  z=Cursor(r.take(r.u()));x=pread(z);assert x[0]=='P'and z.i==len(z.b);P.append(x)
 assert r.i==len(raw)and len(P)==885
 return P,dict(bytes=len(raw),sha=sha(raw))
def basefit(Y,L,F0,M,rowF,deadline):
 st=time.perf_counter();N=len(Y);B=ClassBase(collections.Counter(Y));P=[B.p0(y)for y in Y];rootnll=nll(P);rootwire=len(B.pack())
 out=dict(root_nll=rootnll,root_wire=rootwire,count_accept=0,count_candidates=0,lex_accept=0,lex_candidates=0)
 G=collections.defaultdict(list)
 for i,V in enumerate(L):G[len(V)].append(i)
 for k,I in sorted(G.items()):
  if time.perf_counter()>=deadline:return None,None,out
  R=Hist(collections.Counter(Y[i]for i in I));u=[R.p(Y[i],P[i])for i in I];a=len(B.pack());B.count[k]=R;price=8*(len(B.pack())-a)
  z=compare_ratios([x/P[i]for i,x in zip(I,u)],price);out['count_candidates']+=1
  if z>0 and len(B.pack())<=MOD_CAP:
   for i,x in zip(I,u):P[i]=x
   out['count_accept']+=1
  else:del B.count[k]
 out['count_nll']=nll(P);out['count_wire']=len(B.pack());wirelen=out['count_wire'];Pn=P[:];S=P[:];K=[1]*N;C=[];n0=len(F0)
 # All recurring Q phrase rows as offered, rank by initial paid display.
 for j,f in enumerate(F0):
  if time.perf_counter()>=deadline:return None,None,out
  I=tuple(indices(M[j]));R=Hist(collections.Counter(Y[i]for i in I));cost=len(fwire(f))+len(rowwire(R.D))
  g=math.fsum(logF((Pn[i]+R.p(Y[i],Pn[i]))/(2*Pn[i]))for i in I)-8*cost*math.log(2)
  C.append((g,j,R,I,cost))
 C.sort(key=lambda x:(-x[0],x[1]));out['lex_menu']=len(C);out['lex_prepare_s']=time.perf_counter()-st
 for _,j,R,I,cost in C:
  if time.perf_counter()>=deadline:return None,None,out
  f=F0[j];fee=cost+len(uv(len(B.lex)+1))-len(uv(len(B.lex)));price=8*fee;out['lex_candidates']+=1
  if wirelen+fee>MOD_CAP:continue
  d=[];q=[];positive=False
  for i in I:
   v=R.p(Y[i],Pn[i]);p=(S[i]+v)/(K[i]+1);d.append((i,v,p));q.append(p/P[i]);positive|=p>P[i]
  if not positive:continue
  z=compare_ratios(q,price)
  if z>0:
   B.lex[f]=R;wirelen+=fee
   for i,v,p in d:S[i]+=v;K[i]+=1;P[i]=p
   out['lex_accept']+=1
 A=B.pack();assert len(A)==wirelen and ClassBase.unpack(A).pack()==A
 assert P==[B.prob(len(L[i]),(F0[j]for j in rowF[i]),Y[i])for i in range(N)]
 out.update(lex_nll=nll(P),lex_wire=len(A),base_sha=sha(A),wall=time.perf_counter()-st)
 return B,P,out
class Pool:
 def __init__(self,P,N):
  self.P=P;self.N=N;self.hit=[0]*len(P);self.inv=[0]*len(P);self.groups={}
def compile_pool(Y,L,Q,NP,deadline):
 st=time.perf_counter();N=len(Y);lits=sorted(set(Y));QP=[('Q',(i,))for i in range(max(map(len,Q),default=0))];LP=[('L',(s,))for s in lits]
 P=LP+QP+NP;K=Pool(P,N);K.groups=dict(literal=len(LP),copy=len(QP),native=len(NP));ix={y:i for i,y in enumerate(lits)};n=0;a=len(LP);b=a+len(QP);stats=collections.Counter();cnt=collections.defaultdict(int)
 for i,(y,V,W)in enumerate(zip(Y,L,Q)):
  if time.perf_counter()>=deadline:break
  bit=1<<i;K.hit[ix[y]]|=bit;cnt[len(W)]|=bit
  for j,v in enumerate(W):
   if render(v)==y:K.hit[a+j]|=bit
  memo={};C={}
  for j,p in enumerate(NP,b):
   v=root_eval(p[1],V,memo)
   if v is None:s=None
   else:
    if v not in C:C[v]=render(v)
    s=C[v]
   if s is None:K.inv[j]|=bit
   elif s==y:K.hit[j]|=bit
  stats['semantic_dag_nodes']+=len(memo);stats['rendered_values']+=len(C);n+=1
  if n%max(1,N//10)==0:emit('MATRIX',done=n,wall=time.perf_counter()-st)
 M=0
 for j in range(len(QP)):
  M|=cnt[j];K.inv[a+j]=M
 assert all(not(h&v)for h,v in zip(K.hit,K.inv))
 return K,dict(done=n,groups=K.groups,wall=time.perf_counter()-st,stats=dict(stats),
   hit_cells={name:sum(K.hit[j].bit_count()for j in R)for name,R in (('literal',range(a)),('copy',range(a,b)),('native',range(b,len(P))))},
   providers_with_hit={name:sum(bool(K.hit[j])for j in R)for name,R in (('literal',range(a)),('copy',range(a,b)),('native',range(b,len(P))))})
def proposals(K,Bp,F0,mask,rowF,deadline):
 st=time.perf_counter();N=K.N;allmask=(1<<N)-1;neg=math.log(255/256)
 logB=[-logF(x)for x in Bp];corr=[logF(1+1/(255*x))for x in Bp]
 R=[];made=0;num_gate=0;discard=0
 for j,p in enumerate(K.P):
  if time.perf_counter()>=deadline:break
  made+=1;H=K.hit[j]
  if not H:continue
  A=allmask^K.inv[j];C=collections.defaultdict(float);U=collections.defaultdict(float);z=u=0.
  for i in indices(H):
   z+=corr[i];u+=logB[i]
   for f in rowF[i]:C[f]+=corr[i];U[f]+=logB[i]
  c=len(descriptor(p))+1
  # Candidate ordering/screen at common base only, no future no-go claim.
  fee=8*(c+len(fwire(())))*math.log(2)
  R.append((z+A.bit_count()*neg-fee,u-fee,j,None))
  for f,x in C.items():
   fee=8*(c+len(fwire(F0[f])))*math.log(2);up=U[f]-fee;num_gate+=1
   if up<=0:discard+=1;continue
   g=x+(A&mask[f]).bit_count()*neg-fee;R.append((g,up,j,f))
 R.sort(key=lambda x:(-x[0],-x[1],x[2],-1 if x[3]is None else x[3]))
 return R,dict(providers_done=made,total=len(K.P),proposals=len(R),gates_considered=num_gate,initial_upper_heuristic_screened=discard,wall=time.perf_counter()-st)
class Arm:
 def __init__(self,P):self.p=P[:];self.rows=[];self.accept=[];self.count=collections.Counter();self.ledger=[];self.wire=len(module([]));self.keys=set()
def attempt(A,K,it,F0,mask):
 st=time.perf_counter();_,_,j,f=it;p=K.P[j];rf=()if f is None else F0[f];A.count['proposals']+=1
 if (p,rf)in A.keys:return False
 valid=((1<<K.N)-1)^K.inv[j];M=valid if f is None else valid&mask[f];H=K.hit[j]&M
 if not H:return False
 misses=M.bit_count()-H.bit_count()
 fee=len(descriptor(p))+len(fwire(rf))+1+len(uv(len(A.rows)+1))-len(uv(len(A.rows)));price=8*fee
 if A.wire+fee>MOD_CAP:return False
 C=collections.Counter((1/A.p[i]-1)/256 for i in indices(H))
 C={d:m for d,m in C.items()if d>0}
 if not C:return False
 # Fast approximate actual bound and optimum ranking; exact accepted ticket
 # maximizer over whole grid and exact paid admission below.
 P=np.asarray([logF(d)for d in C]);W=np.asarray(list(C.values()))
 def G(t):return float((np.logaddexp(0,math.log(t)+P)*W).sum()+misses*math.log1p(-t/256))
 if float((np.logaddexp(0,math.log(255)+P)*W).sum())<=price*math.log(2):
  A.count['surrogate_upper_not_admitted']+=1;return False
 lo=1;hi=255
 while lo<hi:
  c=(lo+hi)//2
  if G(c+1)>G(c):lo=c+1
  else:hi=c
 if G(lo)<=price*math.log(2):A.count['surrogate_score_not_admitted']+=1;return False
 # Exact concave adjacent sign chooses smallest maximizing positive ticket.
 def adjacent(t):
  Z=collections.Counter()
  for d,m in C.items():factors(Z,(1+(t+1)*d)/(1+t*d),m)
  if misses:factors(Z,F(255-t,256-t),misses)
  A.count['exact_adjacent']+=1;return qcmp(Z)
 lo=1;hi=255
 while lo<hi:
  c=(lo+hi)//2
  if adjacent(c)>0:lo=c+1
  else:hi=c
 t=lo;Z=collections.Counter()
 for d,m in C.items():factors(Z,1+t*d,m)
 if misses:factors(Z,F(256-t,256),misses)
 Z[2]-=price;sg=qcmp(Z);A.count['exact_candidate']+=1
 if sg<=0:A.count['exact_rejected']+=1;return False
 g=F(t,256);gain=0.
 for i in indices(M):
  v=A.p[i];x=(1-g)*v+(g if H>>i&1 else 0);gain+=logF(x/v);A.p[i]=x
 A.rows.append((p,rf,t));A.ledger.append((M,H,t));A.wire+=fee;A.keys.add((p,rf))
 A.accept.append(dict(provider=j,kind=p[0],feature=f,ticket=t,active=M.bit_count(),hits=H.bit_count(),gain_nats=gain,extra_bytes=fee,wall=time.perf_counter()-st))
 A.count['accepted']+=1;return True
def finish(A,B,Bp,K):
 wire=module(A.rows);assert len(wire)==A.wire and unpack_module(wire)==A.rows;P=Bp[:]
 for M,H,t in A.ledger:
  g=F(t,256)
  for i in indices(M):P[i]=(1-g)*P[i]+(g if H>>i&1 else 0)
 assert P==A.p and all(x>0 for x in P)
 extra=len(wire)-len(module([]));sg=compare_ratios([x/y for x,y in zip(P,Bp)],8*extra);assert sg>0 if A.rows else sg==0
 cp=pack(B,A.rows);B2,R2=unpack(cp);assert B2.pack()==B.pack()and R2==A.rows;C=collections.Counter(p[0]for p,f,t in A.rows)
 return dict(components=len(A.rows),component_kinds=dict(C),module_bytes=len(wire),complete_bytes=len(cp),extra_bytes=extra,sha=sha(cp),nll=nll(P),gross_gain_nats=nll(Bp)-nll(P),paid_gain_nats=nll(Bp)-nll(P)-8*extra*math.log(2),exact_paid_sign=sg,attempts=dict(A.count),accepted=A.accept),cp
def free(D,Y,L,Q,F0,rowF,B,arms,deadline):
 st=time.perf_counter();R={k:collections.Counter()for k in('base',*arms)};pair=collections.Counter();n=0
 for i,(q,a) in enumerate(D):
  if time.perf_counter()>=deadline:break
  Fset={F0[j]for j in rowF[i]};nL=len(L[i]);key=(nL,tuple(sorted(f for f in Fset if f in B.lex)))
  if key not in B.mode_cache:
   a,D0=B.components(nL,Fset)
   B.mode_cache[key]=min(set(D0)|{b'0',b'?'},key=lambda y:(-(D0.get(y,F(0))+a*universe(y)),y))
  def b(y):return B.prob(nL,Fset,y)
  y0=B.mode_cache[key];pred={'base':y0};R['base']['correct']+=y0==Y[i]
  memo={};Qcopy={render(v)for v in Q[i]}
  for name,A in arms.items():
   beta=F(1);boost={};native=set()
   for p,f,t in A.rows:
    s=output(p,L[i],Q[i],memo)if not f or f in Fset else None
    if s is None:continue
    g=F(t,256);beta*=1-g;boost={y:v*(1-g)for y,v in boost.items()};boost[s]=boost.get(s,F(0))+g
    if p[0]=='P':native.add(s)
   assert beta+sum(boost.values(),F(0))==1
   y=min(set(boost)|{y0},key=lambda y:(-(beta*b(y)+boost.get(y,F(0))),y));pred[name]=y
   assert beta*b(Y[i])+boost.get(Y[i],F(0))==A.p[i]
   R[name]['correct']+=y==Y[i];R[name]['native_boost_winner']+=y in native
   R[name]['correct_native_novel']+=y==Y[i] and y in native and y not in Qcopy
   R[name]['pred_invalid']+=y==b'?'
  pair['joint_gain']+=pred['joint']==Y[i]and pred['control']!=Y[i];pair['joint_loss']+=pred['joint']!=Y[i]and pred['control']==Y[i];pair['different']+=pred['joint']!=pred['control'];n+=1
 return dict(done=n,eligible=len(D),counts={k:dict(x)for k,x in R.items()},paired=dict(pair),wall=time.perf_counter()-st)
def run():
 st=time.perf_counter();deadline=st+TOTAL;fit_end=deadline-FREE;D,meta=docs();Y=[target(a)for q,a in D];L=[parse(q)for q,a in D];Q=[unique_values(x)for x in L]
 NP,Nmeta=native_library();F0,M,rowF=feature_bank(D)
 out=dict(scope='separate terminal numeric answer class task; old QPA nested FIT only; not raw generation',membership=meta,targets=dict(classes=len(set(Y)),invalid=Y.count(b'?')),native_library=Nmeta,features=len(F0),total_cap=TOTAL,free_reserve=FREE,module_cap=MOD_CAP,prior_raw_support_s=28.84460727500118,prior_raw_fit_s=232.12520163900263+224.2346923619989)
 B,Bp,Z=basefit(Y,L,F0,M,rowF,fit_end);out['base']=Z;emit('BASE',**Z)
 if B is None:out.update(status='base fit unresolved, no source fit',wall=time.perf_counter()-st);save(out);return
 K,C=compile_pool(Y,L,Q,NP,fit_end);out['matrix']=C;emit('MATRIX_DONE',**C)
 if C['done']!=len(D):out.update(status='source hit matrix unresolved, no source fit',wall=time.perf_counter()-st);save(out);return
 P,R=proposals(K,Bp,F0,M,rowF,fit_end);out['proposal']=R;emit('PROPOSAL',**R)
 if R['providers_done']!=R['total']:out.update(status='proposal menu preparation unresolved, no source fit',wall=time.perf_counter()-st);save(out);return
 control=[x for x in P if K.P[x[2]][0]!='P'];joint=P;PL={'control':control,'joint':joint};A={k:Arm(Bp)for k in PL};I={k:0 for k in PL};spent=collections.Counter()
 # Same actual total module cap and exact acceptance, round robin.
 while time.perf_counter()<fit_end:
  done=True
  for name,a in A.items():
   if I[name]>=len(PL[name]):continue
   if time.perf_counter()>=fit_end:break
   done=False;t0=time.perf_counter();ok=attempt(a,K,PL[name][I[name]],F0,M);I[name]+=1;spent[name]+=time.perf_counter()-t0
   if ok:emit('ACCEPT',arm=name,**a.accept[-1],wall=time.perf_counter()-st)
  if done:break
 out['train']={}
 for name,a in A.items():
  r,cp=finish(a,B,Bp,K);r.update(processed=I[name],proposal_count=len(PL[name]),train_wall=spent[name]);out['train'][name]=r
  (HERE/f'qonly_answer_{name}.bin').write_bytes(cp);emit('FROZEN',arm=name,**{k:v for k,v in r.items()if k!='accepted'})
 (HERE/'qonly_answer_base.bin').write_bytes(pack(B,[]))
 out['before_free_wall']=time.perf_counter()-st;save(out)
 out['free']=free(D,Y,L,Q,F0,rowF,B,A,deadline)
 out.update(status='bounded answer-only FIT and exact class-mode comparison, no heldout',wall=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 save(out);emit('FINAL',status=out['status'],wall=out['wall'],free=out['free'])
if __name__=='__main__':run()
