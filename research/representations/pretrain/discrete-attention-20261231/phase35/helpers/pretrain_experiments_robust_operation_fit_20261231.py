"""Actual FIT-only robust shared whole-value operation learner.
One world compile, exact sparse decision dual and code-budget VM1 pricing,
fixed tickets; exact marginal NLL and all-four complete MAP acceptance.
"""
import sys,time,math,json,hashlib,struct,base64,collections,resource
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from preflight import ROOT,qcmp
from decision import addfactor
from wmp_decision import mode_tie,exponent
from robust_decode import load,pack,pack_replace,replace_output,old_descriptor
from pretrain_architecture_value_map_20261231 import fit_mapping,MapCodec,raw_reward
from operator_master import make_anchor
from decision_bulk import coeff
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
HERE=Path(__file__).parent
CP=HERE/'decision_wmp.bin';SOURCE=ROOT/'critic_squall_bulk_result.json.fit.json'
SHA='352624aee9a499ec6fb6e4811619cbe62b770f7b51308dbaeb2923d385a12e93'
SRC='999cab1e8c710ee1d95d8e8484fef784c248737df29a4fbc4f1d33c68d9c63c1'
LIMIT=8783;D=256
def sha(b):return hashlib.sha256(b).hexdigest()
def dyad(e):return F(1<<e)if e>=0 else F(1,1<<-e)
def log(q):return math.log(q.numerator)-math.log(q.denominator)
def top(B,G,w,t,mode,y,stats,competitor=True):
 keys={mode,y} if competitor else {mode}
 for g in G:keys.update(z for z,p in g.items()if p)
 if len(keys)==1 and competitor:keys.add(b''if y else b'\0')
 keys=sorted(keys);ix={z:i for i,z in enumerate(keys)}
 den=math.lcm(*(x.denominator for x in w));weights=[x.numerator*(den//x.denominator)for x in w]
 Q,S=coeff([t],weights,255);C=Q[0];assert S and len(C)==len(G)+1
 lo=np.zeros(len(keys),np.int64);hi=np.zeros(len(keys),np.int64)
 def add(k,z,p):
  a,b=divmod(p.numerator*S,p.denominator);i=ix[z];lo[i]+=C[k]*a;hi[i]+=C[k]*(a+bool(b))
 for z in keys:add(0,z,B.p(z))
 for j,g in enumerate(G,1):
  if not C[j]:continue
  for z,p in g.items():
   if p:add(j,z,p)
 assert np.all(lo>=0)and np.all(hi>=lo)
 def exact(z):return C[0]*B.p(z)+sum(c*g.get(z,F(0))for c,g in zip(C[1:],G)if c)
 def best(exclude=None):
  idx=[i for i,z in enumerate(keys)if z!=exclude]
  if not idx:return None
  a=max(lo[i]for i in idx);cand=[i for i in idx if hi[i]>=a];stats['top_contenders']+=len(cand)
  return min((keys[i]for i in cand),key=lambda z:(-exact(z),z))
 p=best();z=best(y)if competitor else None;stats['top_output_cells']+=len(keys)
 return p,z
def parts(M,G,y,z):
 B=M.B;by=B.p(y);bz=B.p(z);a=F(M.noise,256);b=1-a
 py=(by,)+tuple(b*by+a*g.get(y,F(0))for g in G);pz=(bz,)+tuple(b*bz+a*g.get(z,F(0))for g in G)
 return py,pz
def prior_target(py,w,t):return sum(a*b*c for a,b,c in zip(py,w,t))/sum(a*b for a,b in zip(w,t))
def actual_compile(M,t,deadline):
 st=time.perf_counter();mode,_=mode_tie(M.B);B=M.B;raw=SOURCE.read_bytes();assert sha(raw)==SRC
 Z=json.loads(raw);Z=Z['groups']if isinstance(Z,dict)else Z
 C={};W=[];group=[];base=collections.Counter();stt=collections.Counter()
 for gi,g in enumerate(Z):
  if time.perf_counter()>=deadline:break
  q=base64.b64decode(g['question']);w=tuple(dyad(k)for k in exponent(M,q));world=[];ok=True
  assert len(g['worlds'])==4
  for j,r in enumerate(g['worlds']):
   T=base64.b64decode(r['table']);y=base64.b64decode(r['answer']);ctx=(q,T)
   if ctx not in C:
    a=time.perf_counter();C[ctx]=M.world(q,T);stt['world_sec']+=time.perf_counter()-a
   G=C[ctx];a=time.perf_counter();p,z=top(B,G,w,t,mode,y,stt);stt['ranking_sec']+=time.perf_counter()-a;assert z is not None and z!=y
   py,pz=parts(M,G,y,z);ref=prior_target(py,w,t)
   r=dict(ctx=ctx,y=y,z=z,w=w,py=py,pz=pz,ref=ref,group=gi,j=j)
   world.append(len(W));W.append(r);ok&=p==y;base['exact']+=p==y
   base['original'if j==0 else'altered']+=p==y
  group.append(world);base['all_group']+=ok
  if(gi+1)%max(1,len(Z)//8)==0:print(json.dumps(dict(kind='COMPILE_PROGRESS',groups=len(group),worlds=len(W),base=dict(base),wall=time.perf_counter()-st,stats=dict(stt))),flush=True)
 return dict(worlds=W,groups=group,contexts=C,base=base,stats=stt,mode=mode,complete=len(group)==len(Z),wall=time.perf_counter()-st)
def donor_info(M,t,D0):
 oldfee=[0]+[len(old_descriptor(p))+2+sum(len(s.encode())+5 for s,k,_ in M.F if k==j)for j,p in enumerate(M.P,1)]
 assert sum(oldfee)==116
 minmap=min(len(MapCodec.pack({b'':b'x'})),len(MapCodec.pack({b'x':b''})))
 Q={}
 for j,p in enumerate(M.P,1):
  cap=oldfee[j]-6
  if cap<minmap:continue
  assert cap==len(old_descriptor(p))+sum(len(s.encode())+5 for s,k,_ in M.F if k==j)-4
  n=0;a=F(M.noise,256);b=1-a
  for G in D0['groups']:
   ok=True
   for i in G:
    q=D0['worlds'][i];w=q['w'];u=q['py'];v=q['pz']
    # Unchanged other components incl new donor raw fallback, max arbitrary
    # new native output mass at target. Positive denominator cancels.
    m=sum(t[k]*w[k]*(u[k]-v[k])for k in range(len(t))if k!=j)+t[j]*b*(u[0]-v[0])
    h=m+t[j]*a;ok&=(h>0 if q['z']<q['y']else h>=0)
   n+=ok
  Q[j]=dict(map_budget=cap,possible_groups=n,old_private_fee=oldfee[j])
 return oldfee,Q
def sparse_master(W,groups,fees,deadline):
 st=time.perf_counter();K=len(fees);N=len(groups);A=[];rhs=[];zc=[];ch=[]
 # Exact one valid competitor cut per world, robust group indicator.
 for q in W:
  w=q['w'];u=max((*w,F(1)));v=min((*w,F(1)));M=D*u
  A.append(tuple(w0*(b-a)for w0,a,b in zip(w,q['py'],q['pz'])));rhs.append(M);zc.append((q['group'],M))
  a=q['py'][0];L=D*v;U=D*u;m=-D*u;M=D*u*(1/a-1);h=lambda x:max(x/L,x/U)
  s=(h(M)-h(m))/(M-m);off=h(m)-s*m;ch.append((s,off))
 zrows=[]
 for i in range(N):zrows.append(len(A));A.append((F(0),)*K);rhs.append(F(1));zc.append((i,F(1)))
 anchor=None;anchorrow=None
 # Exact actual base-only positive violating anchor, no fabricated likelihood cut.
 E=[(q['ctx'],q['y'],q['py'][0],q['ref'],1)for q in W]
 anchor=make_anchor(E,qcmp,deadline)
 if anchor is not None:
  anchorrow=len(A);C=[F(0)]*K;off=F(0)
  for q,(s,r)in zip(W,ch):
   a=q['py'][0];off+=r
   for j in range(K):C[j]-=s*q['w'][j]*(q['py'][j]/a-1)
  A.append(tuple(C));rhs.append(off-anchor.epsilon);zc.append(None)
 coderow=len(A);A.append(tuple(F(f,D)for f in fees));rhs.append(F(116));zc.append(None)
 # Rational row scaling only numerical proposal; exact repaired dual in
 # original units. Sparse z columns, no O(groups*constraints) Fraction table.
 row=[];col=[];val=[];b=[];scale=[]
 for i,(c,r,z)in enumerate(zip(A,rhs,zc)):
  v=max(F(1),abs(r),*(abs(x)for x in c),abs(z[1])if z else F(0));s=1/v;scale.append(s);b.append(float(r*s))
  for j,x in enumerate(c):
   if x:row.append(i);col.append(j);val.append(float(x*s))
  if z:row.append(i);col.append(K+z[0]);val.append(float(z[1]*s))
 X=coo_matrix((val,(row,col)),shape=(len(A),K+N)).tocsr();e=np.array([[1]*K+[0]*N],float)
 lam=[F(0)]*len(A);status='not admitted';objective=None
 if time.perf_counter()<deadline:
  q=linprog([0]*K+[-1]*N,A_ub=X,b_ub=b,A_eq=e,b_eq=[D],bounds=(0,None),method='highs',options={'time_limit':max(0.,deadline-time.perf_counter())})
  status=int(q.status)
  if q.success and all(math.isfinite(float(v))for v in q.ineqlin.marginals):
   lam=[F.from_float(max(0.,-float(v)))*s for v,s in zip(q.ineqlin.marginals,scale)];objective=-float(q.fun)
 z=[F(0)]*N
 for v,x in zip(lam,zc):
  if x:z[x[0]]+=v*x[1]
 for i,x in enumerate(z):
  if x<1:lam[zrows[i]]+=1-x;z[i]=F(1)
 assert all(x>=1 for x in z)
 nu=max(-sum(v*c[j]for v,c in zip(lam,A))for j in range(K));assert all(nu+sum(v*c[j]for v,c in zip(lam,A))>=0 for j in range(K))
 U=sum(v*r for v,r in zip(lam,rhs))+nu*D
 R=collections.defaultdict(lambda:collections.defaultdict(F));anchor_mu=lam[anchorrow]if anchorrow is not None else F(0)
 for i,q in enumerate(W):
  v=lam[i];E=R[q['ctx']]
  if v:E['stop',q['y']]+=v;E['stop',q['z']]-=v
  if anchor_mu:
   s,off=ch[i];E['stop',q['y']]+=anchor_mu*s/q['py'][0];E['prefix',b'']-=anchor_mu*s
 R={x:{k:v for k,v in a.items()if v}for x,a in R.items()if any(a.values())}
 eta=lam[coderow]
 return dict(reward=R,eta=eta,nu=nu,upper=U,float_obj=objective,lp_status=status,anchor=anchor,nonzero_dual=sum(v!=0 for v in lam),wall=time.perf_counter()-st,
   anchor_mu=anchor_mu,rows=len(A),nnz=X.nnz)
def aggregate(M,C,R,source):
 st=time.perf_counter();A=collections.defaultdict(lambda:collections.defaultdict(F));base=F(0);alpha=F(M.noise,256);beta=1-alpha;cells=0
 for ctx,E in R.items():
  G=C[ctx][source]
  # Constant prefix empty event mass1 for both raw and mapped source.
  base+=E.get(('prefix',b''),F(0))
  ev=[(k,v)for k,v in E.items()if k!=('prefix',b'') and v]
  assert all(k[0]=='stop'for k,v in ev)
  for k,c in ev:base+=beta*c*M.B.p(k[1])
  for v,p in G.items():
   if p:
    w=alpha*p;D0=A[v]
    for k,c in ev:D0[k]+=w*c;cells+=1
 A={v:{k:z for k,z in E.items()if z}for v,E in A.items()if any(E.values())}
 return A,base,dict(aggregate_values=len(A),aggregate_cells=cells,wall=time.perf_counter()-st)
def candidate_nll(M,t,D0,donor,source,mapping):
 st=time.perf_counter();W=D0['worlds'];C=D0['contexts'];a=F(M.noise,256);b=1-a;C0=collections.Counter();gain=0.;new=[];oldjoint=F(1);newjoint=F(1);J=collections.Counter();jg=0.
 for q in W:
  py=q['py'];w=q['w'];g=C[q['ctx']][source];p=b*py[0]+a*sum(z for v,z in g.items()if mapping.get(v,v)==q['y'])
  x=list(py);x[donor]=p;y=list(w);y[donor]=F(1);v=prior_target(x,y,t);a0=q['ref'];rat=v/a0
  addfactor(C0,rat.numerator,rat.denominator);gain+=log(rat);new.append((tuple(x),tuple(y)))
 for G in D0['groups']:
  w=W[G[0]]['w'];v=new[G[0]][1];assert all(W[j]['w']==w and new[j][1]==v for j in G)
  p=sum(t[j]*w[j]*math.prod(W[i]['py'][j]for i in G)for j in range(len(t)))/sum(k*x for k,x in zip(t,w))
  q=sum(t[j]*v[j]*math.prod(new[i][0][j]for i in G)for j in range(len(t)))/sum(k*x for k,x in zip(t,v))
  r=q/p;addfactor(J,r.numerator,r.denominator);jg+=log(r)
 return dict(sign=qcmp(C0),gain_nats=gain,joint_sign=qcmp(J),joint_gain_nats=jg,wall=time.perf_counter()-st),new
def candidate_map(M,t,D0,donor,source,mapping,new,deadline):
 st=time.perf_counter();stats=collections.Counter();count=collections.Counter();C=D0['contexts'];W=D0['worlds'];done=0
 for G in D0['groups']:
  if time.perf_counter()>=deadline:break
  ok=True
  for i in G:
   q=W[i];H=list(C[q['ctx']]);H[donor-1]=replace_output(H[source],mapping)
   z,_=top(M.B,H,new[i][1],t,D0['mode'],q['y'],stats,False)
   v=z==q['y'];ok&=v;count['exact']+=v;count['original'if q['j']==0 else'altered']+=v
  count['all_group']+=ok;done+=1
 return dict(complete=done==len(D0['groups']),groups=done,counts=dict(count),stats=dict(stats),wall=time.perf_counter()-st)
def save_json(obj):
 def conv(v):
  if isinstance(v,F):return str(v)
  if isinstance(v,bytes):return v.hex()
  raise TypeError(type(v))
 (HERE/'robust_operation_result.json').write_text(json.dumps(obj,default=conv))
def run(seconds):
 st=time.perf_counter();deadline=st+seconds;raw=CP.read_bytes();assert sha(raw)==SHA and len(raw)==LIMIT
 M=load(raw);assert M.noise==255;t=tuple(M.k);a,b=struct.unpack_from('<II',raw,4);base=raw[12:12+a];assert b==147
 D0=actual_compile(M,t,deadline);result=dict(scope='actual existing FIT only, no reserve',compile={k:v for k,v in D0.items()if k not in('worlds','groups','contexts','mode')},candidates=[],priced=[])
 if not D0['complete']:
  result['status']='source compile cap unresolved';result['wall']=time.perf_counter()-st;save_json(result);print(json.dumps(result,default=str));return
 assert len(D0['worlds'])==3592 and len(D0['groups'])==898 and D0['base']['exact']==892 and D0['base']['all_group']==170
 result['baseline_nll_nats']=-math.fsum(log(q['ref'])for q in D0['worlds']);fees,donors=donor_info(M,t,D0);result['donors']=donors
 viable={j:r for j,r in donors.items()if r['possible_groups']>D0['base']['all_group']}
 print(json.dumps(dict(kind='COMPILED',base=dict(D0['base']),nll=result['baseline_nll_nats'],donors=donors,wall=time.perf_counter()-st,contexts=len(D0['contexts']))),flush=True)
 if not viable or time.perf_counter()>=deadline:
  result['status']='pointwise donor cap negative'if not viable else'cap unresolved';result['wall']=time.perf_counter()-st;save_json(result);return
 master=sparse_master(D0['worlds'],D0['groups'],fees,deadline);result['master']={k:v for k,v in master.items()if k not in('reward','anchor')};result['master']['anchor_epsilon']=master['anchor'].epsilon if master['anchor']else None
 print(json.dumps(dict(kind='MASTER',dual=str(master['upper']),eta=str(master['eta']),nu=str(master['nu']),events=sum(map(len,master['reward'].values())),contexts=len(master['reward']),wall=time.perf_counter()-st)),flush=True)
 R=master['reward'];eta=master['eta'];nu=master['nu'];best=None;completed_sources=0
 if not R:
  result['status']='trivial dual no event reward';result['wall']=time.perf_counter()-st;save_json(result);return
 sources=[i for i,p in enumerate(M.P)if p[0]!='L']
 for source in sources:
  if time.perf_counter()>=deadline:break
  V,const,meta=aggregate(M,D0['contexts'],R,source);cs={}
  for cap in sorted({r['map_budget']for r in viable.values()},reverse=True):
   if time.perf_counter()>=deadline:break
   # If largest-cap optimum also fits smaller cap, exact reuse.
   if cs and next(iter(cs.values()))['wire']<=cap:z=next(iter(cs.values()))
   else:
    a=time.perf_counter();z=fit_mapping(V,cap,eta/D);z['wall']=time.perf_counter()-a
   cs[cap]=z
  if len(cs)!=len({r['map_budget']for r in viable.values()}):break
  completed_sources+=1
  for donor,row in viable.items():
   z=cs[row['map_budget']];m=z['mapping'];price=const+z['objective']-eta*F(6,D)-nu
   P=dict(source=source,recipe=M.P[source],donor=donor,wire=z['wire'],price=price,unrestricted_upper=const+z['unrestricted']-nu,
     stats=z['stats'],aggregate=meta,mapping=[(x.hex(),y.hex())for x,y in m.items()],wall=time.perf_counter()-st)
   result['priced'].append(P);print(json.dumps(dict(kind='PRICE',**P),default=str),flush=True)
   if not m or price<=0:continue
   cp=pack(base,pack_replace(M,donor,M.P[source],m));assert len(cp)<=LIMIT;u=load(cp);assert u.k==M.k and all(j!=donor for _,j,_ in u.F)
   if time.perf_counter()>=deadline:break
   N,new=candidate_nll(M,t,D0,donor,source,m);r=dict(source=source,donor=donor,wire=len(cp),nll=N,price=price,sha=sha(cp))
   if N['sign']>=0 and time.perf_counter()<deadline:
    T=candidate_map(M,t,D0,donor,source,m,new,deadline);r['decision']=T
    if T['complete']and T['counts']['all_group']>D0['base']['all_group']and(best is None or T['counts']['all_group']>best['decision']['counts']['all_group']):
     best=r.copy();(HERE/'robust_operation.bin').write_bytes(cp)
   result['candidates'].append(r);print(json.dumps(dict(kind='CANDIDATE',**r),default=str),flush=True)
 result['sources_completed']=completed_sources;result['source_menu']=len(sources);result['best']=best;result['status']='paid robust FIT improvement'if best else'no paid proposal found';result['complete_source_pricing']=completed_sources==len(sources);result['wall']=time.perf_counter()-st;result['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 save_json(result);print(json.dumps({k:v for k,v in result.items()if k not in('priced','candidates')},default=str),flush=True)
if __name__=='__main__':run(float(sys.argv[1]))

