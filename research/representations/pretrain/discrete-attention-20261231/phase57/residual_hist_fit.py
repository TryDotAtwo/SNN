"""Time-bounded histogram RFA1 learning over a frozen positive exact CTE1 base.
No data fetch. Caller must prereg and authorize actual raw source/split.
Fast finite head proposals, exact paid replay, measured opportunity-cost
scheduler reaching local operation/growth before seed scan consumes budget.
"""
from residual_hist import *
from pathlib import Path
import hashlib,json,resource,sys

class HistLedger(Ledger):
 def __init__(self,native,raw,offset,base,cap,seconds,memory,materialize=False):
  super().__init__(native,raw,offset,base,cap,seconds,memory)
  # Direct stable context lookup avoids speculative materialization. Optional
  # compact index only when caller has measured actual repeated scan benefit.
  self.rows=ContextRows(self,materialize,memory-self.table.array.nbytes)
 def rewards(self,m):return self.rows.reward(m)
 def score(self,m,G=None):
  return self.rows.whole_score(m)if G is None else super().score(m,G)
 def seed(self,seconds,memory):
  t=perf_counter();N=self.N;scale=1<<((LIM//N).bit_length()-1);A=len(np.unique(self.raw))
  cap=4*A+10*A*(A-1)//2
  # Actual logical capacities incl prefix, native row/bit lookup, full offer
  # envelope, occurrence lists and bucket/static scratch.
  need=(N+1)*32*8+self.rows.J*8*8+cap*C.sizeof(Seed)+8*N+2*256*(32*8+8)+256*24+9*32*8+512*(32*8+8+4+4)
  if need>memory:return None,dict(status='memory refusal',required=need,available=memory)
  q=perf_counter();pre=self.rows.moments(scale);mom=perf_counter()-q
  out=(Seed*cap)();stats=SeedStats()
  s=self.native.lib.rfa_seed(ptr(self.raw),ptr(self.off),len(self.off)-1,N,ptr(pre),scale,self.Q,C.byref(out),cap,max(0,seconds-(perf_counter()-t)),C.byref(stats))
  if s not in(0,2):raise RuntimeError(('native seed',s))
  return SeedBank(out,int(stats.records)),dict(status='complete'if s==0 else 'partial/unresolved',**stat(stats),seconds=perf_counter()-t,moment_seconds=mom,logical_bytes=need)

def fast_propose(S,mask):
 # Same one-byte primitive candidate generation as prior direct implementation,
 # now exact weighted sufficient stats; floating derivative still proposal only.
 if not any(True for _ in S.active(mask)):return {NEUT}
 P=grid();a=0;b=len(P);G=S.B
 while a<b:
  j=(a+b)//2;u,v=P[j];z=C.c_double()
  G.L.native.call('rfa_ctx_deriv',ptr(G.rows),ptr(S.H),G.J,mask,u,v,C.byref(z))
  if z.value>0:a=j+1
  else:b=j
 return {NEUT,*P[max(0,a-1):min(len(P),a+1)]}

def fast_options(S,old):
 common=fast_propose(S,255);groups=[]
 for p in range(8):
  menu=fast_propose(S,1<<p)|common|{old[p]}
  groups.append({r:S.gain(1<<p,r)for r in sorted(menu)})
 O={}
 def key(v):return v[0],-v[1]
 def emit(P,l,u):
  c=len(headpack(P));v=(l,u,tuple(P))
  if c not in O or key(v)>key(O[c]) or key(v)==key(O[c]) and headpack(P)<headpack(O[c][2]):O[c]=v
 for r in set.intersection(*(set(g)for g in groups)):
  a,b=zip(*(g[r]for g in groups));emit((r,)*8,sum(a),sum(b))
 for r in sorted(set.union(*(set(g)for g in groups))|{NEUT}):
  D={0:(0,0,())}
  for g in groups:
   T={}
   for c,(l,u,P)in D.items():
    for v,(a,b)in g.items():
     k=c+(0 if v==r else len(oddsbytes(v)));w=(l+a,u+b,P+(v,))
     if k not in T or key(w)>key(T[k])or key(w)==key(T[k])and w[2]<T[k][2]:T[k]=w
   D=T
  for c,(l,u,P)in D.items():emit(P,l,u)
 return O

def fast_head_fit(L,m,cap,deadline):
 t=perf_counter();m=canonical_maps(m);B=L.rows;H,hs=B.hist(m);over=len(prefix(m));D={0:(0,0,())}
 if over>cap:return None,dict(status='prefix cap',seconds=perf_counter()-t,hist=hs)
 def key(v):return v[0],-v[1]
 for s in range(m.K):
  if perf_counter()>=deadline:return None,dict(status='unresolved head',seconds=perf_counter()-t,hist=hs)
  O=fast_options(StateRows(B,H[s]),m.readout[s]);T={}
  for a,(l,u,P)in D.items():
   for b,(x,y,R)in O.items():
    if over+a+b>cap:continue
    k=a+b;v=(l+x,u+y,P+(R,))
    if k not in T or key(v)>key(T[k])or key(v)==key(T[k])and v[2]<T[k][2]:T[k]=v
  D=T
 best=(0,0,b'',make(1))
 for l,u,P in D.values():
  cp=pack(Model(m.K,m.transition,P));fee=8*len(cp)*L.Q
  if len(cp)<=cap and l-fee>best[0]:best=(l-fee,u-fee,cp,unpack(cp))
 if best[2]:
  # Complete portable decoded observed-prefix score via exact counted raw
  # trace; same gain bounds as direct eventwise compiler, independent replay.
  l,u=L.score(best[3])
  if (l,u)!=best[:2]:raise ArithmeticError('complete weighted decoded replay')
 return best,dict(status='complete offered proposal',seconds=perf_counter()-t,hist=hs)

def model_factors(L,x):
 H,_=L.rows.hist(x[3]);C=Counter()
 for s in range(x[3].K):
  q=StateRows(L.rows,H[s])
  for n,e in q.head_factors(x[3].readout[s]):C[n]+=e
 C[2]-=8*len(x[2]);return factors_canonical(C.items())
def strict_choice(L,c,b,deadline,exact=False):
 if c is None:return False,'not_completed'
 if c[0]>b[1]:return True,'strict bound'
 if c[1]<=b[0]:return False,'bound cannot improve'
 if c[2]==b[2]:return False,'identical'
 if not exact:return False,'unresolved overlap'
 if perf_counter()>=deadline:return False,'unresolved deadline'
 s=exact_sign(tuple(model_factors(L,c))+tuple((n,-e)for n,e in model_factors(L,b)),deadline)
 return s==1,'exact sign '+str(s)

def clone_menu(L,inc,cap,deadline,mode):
 # Source-only generic K growth. Same lawful clone projection as audited
 # RFA1; use incumbent exact base row probabilities for FP candidate order.
 m=inc[3];K=m.K;trace0=trace(m,L.raw,L.off);Q=1 if mode else K
 key=np.full(L.N,-1,dtype=np.int64)
 for a,b in zip(L.off,L.off[1:]):
  a=int(a);b=int(b)
  if b>a+1:key[a+1:b]=L.raw[a:b-1].astype(np.int64)*Q+(0 if mode else trace0[a:b-1])
 ix=np.flatnonzero(key>=0);g=key[ix];nc=256*Q
 if not len(ix):return []
 D=np.zeros(nc,dtype=np.float64);O=np.ascontiguousarray(m.readout,dtype=np.float64)
 for p in range(8):
  if perf_counter()>=deadline:return None
  n=L.base.n[8*ix+p].astype(np.float64);d=L.base.d[8*ix+p].astype(np.float64)
  u=O[trace0[ix],p,0];v=O[trace0[ix],p,1];p1=u*n/(u*n+v*(d-n))
  y=(L.raw[ix]>>(7-p))&1
  R=np.bincount(g,weights=y-p1,minlength=nc);V=np.bincount(g,weights=p1*(1-p1),minlength=nc);v=V>0
  D[v]+=R[v]*R[v]/(2*V[v])
 P=[]
 for k in set(map(int,g)):
  a,r=divmod(k,Q);c=canonical_maps(clone_model(m,a,r,mode))
  if c.K>m.K and len(prefix(c))+c.K<=cap:P.append((-float(D[k]),a,r,c))
 return sorted(P,key=lambda x:(x[0],x[1],x[2]))


def op_opportunity(L,inc,cap,deadline,scratch,replay_unit):
 # Prepare once, then give the first surviving candidate a replay opportunity
 # separate from native preparation. Do not accidentally consume the entire
 # local stage in graph/price compilation. Same exact all-use semantics.
 q=perf_counter();lo,hi,wire,m=inc;host=24*L.N*m.K+12*L.N+4*256*m.K+8*256*m.K*m.K
 if host>scratch:return inc,dict(status='declared local edit payload cap',required=host,available=scratch)
 G,E=L.rewards(m);B,st=L.edits(m,G,E,0,scratch-host)
 if B is None:return inc,st
 gain,mid,E=B;Q=L.Q;P=[]
 for a in range(256):
  for s in range(m.K):
   for j in range(m.K):
    if j==m.transition[a][s]:continue
    row=m.transition[a][:s]+(j,)+m.transition[a][s+1:];maps=m.transition[:a]+(row,)+m.transition[a+1:]
    c=Model(m.K,maps,m.readout);cp=pack(c)
    if len(cp)>cap:continue
    fee=8*len(cp)*Q;ub=mid+int(gain[a,s,j])+E-fee
    if ub>lo:P.append((ub,a,s,j,c,cp))
 P.sort(key=lambda x:(-x[0],x[1],x[2],x[3],x[5]));prep=perf_counter()-q
 # Complete one row of actual paid replay if remaining time can plausibly pay,
 # and subsequently the measured price of one competing fast seed head.
 lim=min(deadline,perf_counter()+max(replay_unit,0.0))if replay_unit>0 else deadline
 best=inc;n=0;complete=True;overlap=0
 for ub,a,s,j,c,cp in P:
  if ub<=best[0]:break
  if perf_counter()>=lim:complete=False;break
  z=trace(c,L.raw,L.off);x=G[np.arange(L.N),z];l,u=map(int,x.sum(axis=0,dtype=np.int64));fee=8*len(cp)*Q;n+=1
  if l-fee>best[1]:
   a0,b0=L.score(unpack(cp))
   if (a0,b0)!=(l-fee,u-fee):raise ArithmeticError('local decoded replay')
   best=(a0,b0,cp,unpack(cp))
  elif u-fee>best[0]:overlap+=1
 return best,dict(**st,preparation_seconds=prep,replayed=n,offered=len(P),unresolved_overlap=overlap,scan_complete=complete,seconds=perf_counter()-q)

def arm(L,seeds,initial,cap,deadline,scratch,mode,fast_unit,exact_unit):
 """Equal maximum arm wall. Interleave a local operation/growth opportunity
 immediately after a paid state birth, before any additional seed search.
 Opportunity size derived from last complete measured competing head cost;
 no probability model or arbitrary wall percentage.
 """
 start=perf_counter();best=initial;updates=[];acts=[];seed_checked=seed_offered=0;overlaps=0
 last_fast=max(fast_unit,0.0);last_local=0.0;local_attempted=False;growth_attempted=False
 local_due=False;seed_complete=True;seed_cursor=iter(seeds);seed_exhausted=False
 seed_times=dict(total=0.0,hist_kernel=0.0,state_trace=0.0,complete=0,min=None,max=0.0)
 # Exact final solve cost is empirical from common actual K1 attempt; scale by
 # number of states only as a forecast, not a hard upper. If exact incomplete,
 # reserve observed attempted time. Reserve at least one measured fast opportunity.
 def exact_reserve():return max(last_fast,exact_unit*best[3].K)
 def room(extra=0):return deadline-perf_counter()-extra
 def accept(c,tag,proof):
  nonlocal best
  best=c;updates.append(dict(action=tag,proof=proof,**model_summary(best,L.Q)))
 # Candidate seed upper sorted global; no false exclusion from FP ordering.
 while perf_counter()<deadline:
  if local_due and best[2] and best[3].K>1:
   reserve=exact_reserve()
   # One measured alternative seed-head price is an explicit local opportunity;
   # after a seed pays explore the actual learned operations before more seeds.
   unit=max(last_fast,last_local)
   if room()<=0:break
   limit=min(deadline,max(perf_counter(),deadline-reserve))
   # First paid-state local exploration is a primary goal, not leftovers.
   # Keep final forecast if feasible; if not, at least a real local opportunity.
   if not local_attempted and room(reserve)<unit:limit=deadline
   elif local_attempted and room(reserve)<unit:break
   q=perf_counter()
   c,s=improve_static(L,best,cap,min(limit,perf_counter()+max(unit,0.0))if unit>0 and local_attempted else limit)if mode else op_opportunity(L,best,cap,limit,scratch,max(last_fast,last_local))
   cost=perf_counter()-q;last_local=cost;local_attempted=True;acts.append(dict(action='static whole map'if mode else'operation all-use',seconds=cost,stats=s))
   if c[2]!=best[2]:
    accept(c,'operation','strict exact decoded bound');local_due=False
    # Head refit at one measured complete head price if still feasible.
    if room(exact_reserve())>=last_fast:
     c,f=fast_head_fit(L,best[3],cap,min(deadline-exact_reserve(),deadline));acts.append(dict(action='head refit',**f))
     if f['status']=='complete offered proposal':last_fast=f['seconds']
     ok,why=strict_choice(L,c,best,deadline)
     if ok:accept(c,'head',why)
    # If seeds exhausted, continue local cycles only after actual strict gain.
    local_due=seed_exhausted
    continue
   # Local map did not admit gain; one explicit clone opportunity before returning
   # to seed search. FP clone ordering only; untested candidates unresolved.
   if room(exact_reserve())>=last_fast:
    q=perf_counter();hard=min(deadline-exact_reserve(),deadline)
    # Compile causal clone groups once, then measured fast-head opportunity.
    P=clone_menu(L,best,cap,hard,mode);growth_attempted=True
    limit=min(hard,perf_counter()+max(last_fast,last_local))
    n=0;won=False;offered=0 if P is None else len(P)
    if P:
     for h,a,r,m in P:
      if perf_counter()>=limit:break
      c,f=fast_head_fit(L,m,cap,limit);n+=1
      if f['status']=='complete offered proposal':last_fast=f['seconds']
      ok,why=strict_choice(L,c,best,deadline)
      if ok:accept(c,'clone',why);won=True;break
    acts.append(dict(action='clone opportunity',seconds=perf_counter()-q,offered=offered,checked=n,accepted=won,complete=P is not None and n==offered))
    local_due=won and seed_exhausted
    if won:continue
   local_due=False
   if seed_exhausted:break
  if seed_exhausted:break
  # Do not consume the last empirical refinement/operation opportunity in
  # unbounded seed scan after a paid nontrivial state already exists.
  if best[3].K>1 and room(exact_reserve())<last_fast:
   seed_complete=False;break
  try:
   s=next(seed_cursor)
  except StopIteration:
   seed_exhausted=True;local_due=best[3].K>1 and not local_attempted
   if local_due:continue
   break
  if (int(s.upper_bits)-96)*L.Q<=best[0]:
   seed_exhausted=True;local_due=best[3].K>1 and not local_attempted
   if local_due:continue
   break
  if s.mode!=mode:continue
  minb=10+2*int(s.nops);ub=(int(s.upper_bits)-8*minb)*L.Q;seed_offered+=1
  if ub<=best[0] or minb>cap:continue
  if perf_counter()>=deadline:seed_complete=False;break
  m=seedmodel(s)
  if m.K<2:continue
  if len(prefix(m))+m.K!=minb:raise ArithmeticError('seed wire')
  c,f=fast_head_fit(L,m,cap,deadline);seed_checked+=1
  dt=f['seconds'];seed_times['total']+=dt;seed_times['min']=dt if seed_times['min'] is None else min(seed_times['min'],dt);seed_times['max']=max(seed_times['max'],dt)
  seed_times['hist_kernel']+=f.get('hist',{}).get('hist_kernel_seconds',0.0);seed_times['state_trace']+=f.get('hist',{}).get('state_trace_seconds',0.0)
  if f['status']=='complete offered proposal':last_fast=f['seconds'];seed_times['complete']+=1
  ok,why=strict_choice(L,c,best,deadline)
  overlaps+=int(why.startswith('unresolved'))
  if ok:
   accept(c,'seed',why);local_due=best[3].K>1
  if f['status']!='complete offered proposal'and perf_counter()>=deadline:seed_complete=False;break
 # Strongest accepted incumbent exact finite head refinement, not on every map.
 exact_status='not attempted';q=perf_counter()
 if q<deadline:
  c,s=exact_head_fit(L,L.rows,best[3],cap,deadline,inc_lower=best[0])
  exact_status=s['status'];acts.append(dict(action='final exact head',seconds=perf_counter()-q,stats=s))
  ok,why=strict_choice(L,c,best,deadline,exact=True)
  if ok:accept(c,'exact head',why)
 return best,dict(seconds=perf_counter()-start,seed_checked=seed_checked,seed_offered=seed_offered,seed_scan_complete=seed_complete and seed_exhausted,
  unresolved_seed_overlap=overlaps,seed_head_times=seed_times,local_attempted=local_attempted,growth_attempted=growth_attempted,final_exact_status=exact_status,actions=acts,updates=updates)

def run(raw_path,meta_path,lib,out_prefix,seconds,memory,cap):
 start=perf_counter();deadline=start+seconds
 meta=json.loads(Path(meta_path).read_text());N=int(meta['fit_bytes']);B=Path(meta['checkpoint']).read_bytes();sha=lambda x:hashlib.sha256(x).hexdigest()
 if B[:4]not in(b'CTP1',b'CTQ1')or sha(B)!=meta['checkpoint_sha256']or len(B)!=meta['checkpoint_bytes']or not meta['exact_replay_factor_bag']:raise ValueError('exact frozen base')
 limit=min(1200.,float(meta['times']['total'])+float(meta['times'].get('old_sunk',0.)))
 if not 0<seconds<=limit or cap<1:raise ValueError('preregistered time/code')
 raw=Path(raw_path).read_bytes()
 if len(raw)!=N or sha(raw)!=meta['fit_sha256']or meta['raw_bits']!=8*N:raise ValueError('same authorized FIT')
 base=BaseLedger.cte1(meta['events'],B,N,meta['fit_sha256'])
 if base.context_cap!=meta['contexts']:raise ValueError('ledger contexts')
 mem0=memory-base.bytes-N
 if mem0<=0:raise RuntimeError('memory')
 L=HistLedger(HistNative(lib),raw,(0,N),base,cap,max(0,deadline-perf_counter()),mem0)
 prep=perf_counter()-start;mem0-=L.table.array.nbytes+L.rows.stats['logical_bytes']
 R=dict(scope='authorized prospective-source FIT only, exact frozen CTE1 primary, no heldout or re-fit prior panel',raw_bytes=N,fit_sha256=meta['fit_sha256'],base_sha256=sha(B),base_bytes=len(B),extension_cap_bytes=cap,whole_cap_bytes=len(B)+cap,
  total_seconds_cap=seconds,baseline_time_bound=limit,logical_memory_cap=memory,base_ledger_bytes=base.bytes,context_rows=L.rows.stats,preparation_seconds=prep,
  table=dict(h=L.table.T.h,r=L.table.T.r,u=L.table.T.u,table_bytes=int(L.table.array.nbytes),gain_width_upper_bits=16*N*L.table.width/L.Q))
 def finish(status):
  R.update(status=status,total_seconds=perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  with open(out_prefix+'.json','x')as f:json.dump(R,f,sort_keys=True)
  return R
 t=perf_counter();initial,hs=fast_head_fit(L,make(1),cap,deadline);T1=perf_counter()-t;R['common_fast']=hs
 if initial is None:return finish('unresolved common head')
 # One actual measured fast opportunity tests exact common head refinement,
 # strengthens shared static control and calibrates exact work; no every-map
 # exact sweep. Unresolved exact retains fast incumbent.
 t=perf_counter();common_exact_cap=min(deadline,t+T1*255/9) # 255 shared masks vs nine offered fast groups, empirical work forecast
 c,s=exact_head_fit(L,L.rows,initial[3],cap,common_exact_cap,inc_lower=initial[0]);Tex=perf_counter()-t
 ok,why=strict_choice(L,c,initial,common_exact_cap,exact=True)
 if ok:initial=c
 R['common_exact']=dict(seconds=Tex,status=s,admitted=ok,proof=why);R['common_head']=model_summary(initial,L.Q)
 # Explicit empirical allowance for one 2-state head, local operation/growth
 # opportunity and strongest exact head per arm; no formal runtime prediction.
 reserve=2*(2*T1+T1+max(T1,2*Tex));remaining=deadline-perf_counter()-reserve
 if remaining<=0:return finish('unresolved seed admission, not fit')
 seeds,S=L.seed(remaining,mem0);R['seed']=S
 if seeds is None or S['status']!='complete':return finish('unresolved partial seed; no fit')
 sig={0:[0,0],1:[0,0]}
 for s in seeds:
  sig[s.mode][0]+=1
  if (int(s.upper_bits)-8*(10+2*int(s.nops)))*L.Q>initial[0]:sig[s.mode][1]+=1
 R['seed_offer_counts']=sig
 if not sig[0][1]:return finish('certified initial recurrent seed-family exclusion')
 fitmem=mem0-int(S['required_records'])*C.sizeof(Seed)
 armwall=max(0,(deadline-perf_counter())/2);R['equal_marginal_arm_seconds_cap']=armwall
 if fitmem<84*N or armwall<T1:return finish('unresolved full arm resource admission')
 t=perf_counter();X,a=arm(L,seeds,initial,cap,t+armwall,fitmem,1,T1,Tex);R['static']=dict(summary=model_summary(X,L.Q),fit=a)
 t=perf_counter();Y,b=arm(L,seeds,initial,cap,min(deadline,t+armwall),fitmem,0,T1,Tex);R['recurrent']=dict(summary=model_summary(Y,L.Q),fit=b)
 R['paired_paid_gain_over_static_bits_interval']=[(Y[0]-X[1])/L.Q,(Y[1]-X[0])/L.Q]
 qualified=Y[0]>0 and Y[0]>X[1] and Y[3].K>1;R['qualifies_for_separate_frozen_panel']=qualified
 for name,m in [('static',X),('recurrent',Y)]:
  x=B+m[2];p=out_prefix+'.'+name+'.bin'
  with open(p,'xb')as f:f.write(x)
  R[name].update(full_checkpoint=p,full_bytes=len(x),sha256=sha(x),module_bytes=len(m[2]))
 return finish('FIT paid recurrent qualified'if qualified else 'FIT negative or unresolved; no reserve')
if __name__=='__main__':
 R=run(*sys.argv[1:5],float(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7]));print(json.dumps(R,sort_keys=True))

