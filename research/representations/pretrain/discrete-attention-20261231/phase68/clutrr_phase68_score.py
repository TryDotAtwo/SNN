"""Source-only full raw PPM/COPY renewal scoring, exact model bytes.
Literal factorization ranks gate proposals; shared exact native score
and arbitrary-gate upper are authoritative. No test or side data."""
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
from math import prod,log2
import subprocess,json,hashlib
from clutrr_phase68_heads import Head
from semantic_shared_renewal_io import Prepared,Unresolved
from raw_semantic_gate_select_world import logR,logS
from raw_semantic_gate_hint_world14 import terms
from raw_lexical_odds import put
rawp='clutrr_phase68_fit.raw';raw=Path(rawp).read_bytes();P0=json.load(open('clutrr_phase68_raw_ppm_result.json'));base=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();d=P0['base'];k=P0['best'];R=json.load(open('clutrr_phase68_heads_result.json'));A=[];need=set()
for mode,v in R.items():
 for r in v['stages']:
  p=f"clutrr_phase68_{mode}_{r['stage']}";w=Path(p+'.head').read_bytes();ns=Path(p+'.nsl').read_bytes();T=terms(p+'.nsl');M=Head.read(w);mx=max(map(len,M.A));assert all(i+mx<=j for (i,a),(j,b)in zip(T,T[1:]));assert all(len(t)==1 and not t[0][1]for i,t in T)
  for i,t in T:need.update(range(i,i+t[0][0]))
  A.append(dict(mode=mode,stage=r['stage'],model=M,ns=ns,terms=T,conditional_gain=v['stages'][0]['conditional_nll']-r['conditional_nll']-8*(len(w)-v['stages'][0]['bytes'])))
proc=subprocess.Popen(['./ppm_target_rational',rawp,str(d['depth']),str(d['capacity'])],stdout=subprocess.PIPE,text=True);Q={}
for i,line in enumerate(proc.stdout):
 if i in need:a,b=map(int,line.split());Q[i]=a/b
assert proc.wait()==0 and len(Q)==len(need)
def gates(T):
 r=[sum(q/prod(Q[j]for j in range(i,i+l))for l,c,q in t)for i,t in T]
 def der(g):return sum((x-1)/(1+g*(x-1))for x in r)
 l=0.;u=1.
 if der(0)<=0:u=0.
 elif min(r)>0 and der(1)>=0:l=1.
 else:
  while l<u:
   g=(l+u)/2
   if g==l or g==u:break
   if der(g)>0:l=g
   else:u=g
 g=(l+u)/2;S={(1,1)}
 for z in range(1,10):
  cap=(1<<(7*z))-1
  for q in (F(g).limit_denominator(cap),F(1,cap+1),F(cap,cap+1)):
   if 0<q<1:S.add((q.denominator-q.numerator,q.numerator))
 def gain(a,b):return sum(log2((a+b*x)/(a+b))for x in r)
 D={}
 for a,b in S:
  fee=len(put(a))+len(put(b));z=gain(a,b)
  if fee not in D or z>D[fee][0]:D[fee]=(z,a,b)
 # Most useful literal-paid proposals first (one per physical fee class).
 return sorted([(v-8*fee,a,b)for fee,(v,a,b)in D.items()],reverse=True)
t=perf_counter();deadline=t+83.846;prep=Prepared('./libsemantic_shared_renewal_io.so',raw,d['depth'],d['capacity'],k['K'],k['a'],k['b'],4175235072,83.846);rows=[];bounds=[];cache={};best={};allplanned=0
for a in A:a['menu']=gates(a['terms']);allplanned+=len(a['menu'])
# Highest conditional-code proposal first, but interleave controls.
G={m:sorted([a for a in A if a['mode']==m],key=lambda a:-a['conditional_gain'])for m in R}
status='complete considered gate menus';ops=0
while any(G.values())and perf_counter()<deadline:
 for mode in G:
  if not G[mode]or perf_counter()>=deadline:continue
  a=G[mode].pop(0);M=a['model'];N=a['ns'];sha=hashlib.sha256(N).hexdigest();fee=len(M.wire())-len(base);b0=prep.oracle(N,fee,max(.001,deadline-perf_counter()));upper=logS(b0['relative_paid_upper'],True);bounds.append(dict(mode=mode,stage=a['stage'],upper=float(upper),excluded=b0['excluded']))
  if upper<=max(F(0),F(best[mode]['paid_exact'][0])if mode in best else F(0)):continue
  for approx,u,v in a['menu']:
   if perf_counter()>=deadline:status='unresolved resource limit';break
   M.gate=(u,v);cp=M.wire();fee=len(cp)-len(base);key=(sha,u,v,fee)
   try:
    if key in cache:iv,sec=cache[key];reused=True
    else:z=prep.score(N,u,v,fee,max(.001,deadline-perf_counter()));iv=logR(z['relative_paid']);sec=z['seconds'];cache[key]=(iv,sec);reused=False;ops+=1
   except Unresolved:status='unresolved native resource';break
   q=dict(mode=mode,stage=a['stage'],gate=[u,v],bytes=len(cp),paid_exact=list(map(str,iv)),paid_gain=list(map(float,iv)),seconds=sec,reused=reused,sha=hashlib.sha256(cp).hexdigest());rows.append(q);print(q,flush=True)
   if mode not in best or iv[0]>F(best[mode]['paid_exact'][1]):best[mode]=q;Path(f'clutrr_phase68_{mode}_selected.bin').write_bytes(cp)
 if status!='complete considered gate menus':break
if any(G.values()):status='unresolved resource limit'
prep.close();J=dict(scope='whole exact raw PPM+COPY source likelihood and actual checkpoint fee, only completed proposals, upper cert stage exclusion',status=status,prepared=prep.plan,planned_gates=allplanned,completed_native=ops,rows=rows,oracle=bounds,best=best,seconds=perf_counter()-t);Path('clutrr_phase68_score_result.json').write_text(json.dumps(J,indent=2));print({k:v['paid_gain']for k,v in best.items()},status)
