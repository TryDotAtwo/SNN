"""Direct RAW causal learned one-bit operation bank. Sparse physical
maps I(default), NOT, CONST0, CONST1 on actually observed raw symbols
including STOP; exact shared recurrent state before each raw field.
Witness proposals from actual prior-history contrasts, no grammar,
semantic labels or fixed handpicked raw tokens. Full proper field head
and physical code/state vs strongest raw whole-field direct baseline.
"""
from pathlib import Path
from phase402_raw_observer_panel import fields,blob
from phase412_raw_field_direct import frontrow
from recovered_source_base import u
from directed_source_score import ticks
from collections import defaultdict,Counter
from functools import lru_cache
from fractions import Fraction as F
import json,pickle,time,sys,resource

I0,N1,C0,C1=0,1,2,3

def run(sec):
 t=time.monotonic();I=fields();K=max(map(len,I));Y=tuple(w for f in I for w in f);B=pickle.loads(Path('phase412_raw_field_tape.private.bin').read_bytes());assert len(Y)==len(B);meta=json.loads(Path('phase412_raw_field_direct.json').read_text());active=tuple(meta['selected_active']);M=len(Y);A=tuple(sorted({y for w in Y for y in w}|{256}));ids={x:j for j,x in enumerate(A)};D=len(A);positions=[[]for _ in range(K)];H=[]
 # Complete universal actual raw-history signatures; reset on actual
 # frame boundary only. Byte/STOP operation bank shared ALL fields.
 for f in I:
  parity=0;last=[-1]*D;tail=[0]*D;step=0
  for j,w in enumerate(f):
   positions[j].append(len(H));H.append((parity,tuple(last),tuple(tail)))
   for y in (*w,256):
    a=ids[y];parity^=1<<a;last[a]=step;tail[a]=parity;step+=1
 P=[0]*D;E=[0]*D;post=[[0]*D for _ in A];later=[[0]*D for _ in A];allmask=(1<<M)-1
 # Actual bitset operation algebra from same causal histories.
 for i,(par,last,tail)in enumerate(H):
  bit=1<<i
  for a,c in enumerate(last):
   if par>>a&1:P[a]|=bit
   if c<0:continue
   E[a]|=bit;x=par^tail[a]
   for b in range(D):
    if x>>b&1:post[a][b]|=bit
    if c>last[b]:later[a][b]|=bit
 @lru_cache(maxsize=None)
 def states(op):
  V=dict(op);neg=[a for a,v in V.items()if v==N1];const=[a for a,v in V.items()if v in(C0,C1)];p=0
  for a in neg:p^=P[a]
  miss=allmask
  for a in const:miss&=~E[a]
  z=p&miss
  for a in const:
   q=E[a]
   for b in const:
    if b!=a:q&=later[a][b]
   r=allmask if V[a]==C1 else 0
   for b in neg:r^=post[a][b]
   z|=r&q
  return z
 def opwire(op):return b'BRT1'+bytes((0,))+u(len(op))+b''.join(u(A[a])+bytes((v,))for a,v in op)
 # Whole-field direct tape supplies ACTUAL strong old law intervals.
 # The fixed chosen state codec stores a shared raw-field dictionary
 # if direct phase is inactive. Exact minimum fee excludes phases with
 # unavoidable state greater than even perfect old likelihood gain.
 admitted=[];lower=[];phase_mask=[];O=[Counter()for _ in range(K)]
 for j,pos in enumerate(positions):
  for i in pos:O[j][Y[i]]+=1
  phase_mask.append(sum(1<<i for i in pos));p=0
  for i in pos:p-=ticks(B[i][3],24)[0]
  oldupper=p/(1<<24);fee=0 if active[j]else 8*len(frontrow(O[j]));lower.append(dict(phase=j,min_state_fee_bits=fee,old_NLL_upper=oldupper,admitted=fee<oldupper and j!=0));
  if fee<oldupper and j!=0:admitted.append(j)
 # Candidate birth only if actual state vector splits a repeated-raw
 # response class in actual admitted source phase. COMPLETE minimal
 # one/two physical map nonneutral witnesses for actual history space;
 # source labels as opaque raw continuation identities only.
 offers=set();masks={};compares=0;reason=None
 for j in admitted:
  pos=positions[j];V=defaultdict(int)
  for i in pos:V[Y[i]]|=1<<i
  pm=phase_mask[j];vs=tuple(V.values())
  def offer(op):
   nonlocal compares
   op=tuple(sorted(op));z=states(op)&pm;compares+=1
   if not z or z==pm:return
   # A nontrivial observed state can distinguish some differing
   # raw continuations iff differing outputs appear across split.
   if not any(a!=b and z&x and (pm^z)&y for a,x in enumerate(vs)for b,y in enumerate(vs)):return
   offers.add(op)
  for a in range(D):
   for v in (N1,C0,C1):offer(((a,v),))
  for a in range(D):
   for b in range(a+1,D):
    for x in (N1,C0,C1):
     for y in (N1,C0,C1):offer(((a,x),(b,y)))
 # Evaluation source temporal prior rows, exact directed ratio, complete
 # matched direct and static/reset control. No fixed operator selected.
 SCALE=1<<24
 @lru_cache(maxsize=None)
 def delta(i,n,c):
  if not n:return 0,0
  lo,hi=B[i][3:5];a,b=ticks((1+F(c)/hi)/(n+1),24);l,h=ticks((1+F(c)/lo)/(n+1),24);return a,h
 @lru_cache(maxsize=None)
 def score(j,z):
  C=[Counter(),Counter()];N=[0,0];l=h=0;pos=positions[j];Yid={x:i for i,x in enumerate(sorted(O[j]))}
  for i in pos:
   s=int(bool(z>>i&1));a,b=delta(i,N[s],C[s][Y[i]]);l+=a;h+=b;N[s]+=1;C[s][Y[i]]+=1
  # Exact row state: active prior direct dictionary already owned;
  # otherwise own actual full front-coded raw dictionary once.
  state=b'BRS1'+bytes((j,))+(b''if active[j]else frontrow(O[j]))
  for c in C:state+=u(len(c))+b''.join(u(Yid[y])+u(n)for y,n in sorted(c.items(),key=lambda x:Yid[x[0]]))
  return l,h,len(state),state,tuple(N)
 def evalop(op):
  z=states(op);lo=hi=0;state=[];act=[];r=[]
  for j in admitted:
   a,b,fee,st,N=score(j,z&phase_mask[j]);gain=F(a,SCALE)-8*(fee+len(u(fee)));use=gain>0
   if use:lo+=a-8*(fee+len(u(fee)))*SCALE;hi+=b-8*(fee+len(u(fee)))*SCALE;state.append(st);act.append(j)
   r.append(dict(phase=j,raw=[a/SCALE,b/SCALE],state_bytes=fee,paid=[a/SCALE-8*(fee+len(u(fee))),b/SCALE-8*(fee+len(u(fee)))],uses=list(N),active=use))
  cp=opwire(op)+u(len(act))+b''.join(u(j)for j in act);fee=8*len(cp);return (lo/SCALE-fee,hi/SCALE-fee,cp,b''.join(blob(x)for x in state),r,z)
 baseline=evalop(());best=None;rawbest=None;seen=0;positive=0;seenmaps=set()
 for op in sorted(offers,key=lambda op:(len(op),op)):
  if time.monotonic()-t>sec:reason='declared source wall offer';break
  x=evalop(op);seen+=1;positive+=x[0]>max(0,baseline[1]);seenmaps.add(x[5]);r=max((v['raw'][0]for v in x[4]),default=0)
  if rawbest is None or r>rawbest[0]:rawbest=(r,op,x)
  if best is None or (x[0],-len(x[2]),x[2])>(best[0][0],-len(best[0][2]),best[0][2]):best=(x,op)
  if seen%1000==0:print('actual operator births',seen,'of',len(offers),'best',None if best is None else best[0][0],'seconds',round(time.monotonic()-t,2),flush=True)
 # If a paid point exists, true general coordinate edit loop: all four
 # maps for every actual symbol, no hardcoded selected raw positions.
 # Continue only actual full paid ascent, stop at exact coordinate local
 # no certified improving neighbor or resource cap. No coordinate/global optimum claimed if intervals overlap.
 rounds=0;coordinate_evals=0;cur=best
 if cur is not None and cur[0][0]>max(0,baseline[1])and not reason:
  while time.monotonic()-t<sec:
   x,op=cur;N=dict(op);candidate=cur
   for a in range(D):
    for v in (I0,N1,C0,C1):
     if N.get(a,I0)==v:continue
     C=dict(N)
     if v:C[a]=v
     else:C.pop(a,None)
     q=tuple(sorted(C.items()));s=evalop(q);coordinate_evals+=1
     if s[0]>candidate[0][0]:candidate=(s,q)
   if candidate[0][0]<=cur[0][1]:break
   cur=candidate;rounds+=1
  best=cur
 def report(x,op):return dict(paid=[x[0],x[1]],cp_bytes=len(x[2]),state_bytes=len(x[3]),physical_nonidentity_cells=len(op),phases=x[4])
 R=dict(scope='actual raw-field causal one-bit learned shared operation bank over bytes+STOP, complete observed one/two-nonidentity separator birth menu, physical state/CP tariff, optional exact all-symbol coordinate ascent if positive; not all finite-state learner',frames=len(I),fields=M,observed_symbols=D,admitted_phases=admitted,phase_fee_geometry=lower,operation_births=len(offers),offered_tests=compares,evaluated=seen,complete=seen==len(offers)and not reason,reason=reason,distinct_state_vectors=len(seenmaps),positive_paid_births=positive,matched_constant_direct=report(baseline,()),best=report(*best)if best else None,raw_best=report(rawbest[2],rawbest[1])if rawbest else None,coordinate_rounds=rounds,coordinate_evals=coordinate_evals,score_cache=score.cache_info()._asdict(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 if best and best[0][0]>max(0,baseline[1]):Path('phase413_binary_recurrent.cp.private.bin').write_bytes(best[0][2]);Path('phase413_binary_recurrent.state.private.bin').write_bytes(best[0][3])
 Path('phase413_binary_recurrent_source.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':run(float(sys.argv[1]))
