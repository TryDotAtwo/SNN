"""Fit-only exact shared raw score. Disjoint literal-only factorization
proposes gates; native outward arithmetic ranks actual CP including gate.
No global optimum or test claim."""
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
from math import prod,log2
import subprocess,json,hashlib
from nested_semantic_heads import Model
from semantic_shared_renewal_io import Prepared,Unresolved
from raw_semantic_gate_select_world import logR
from raw_semantic_gate_hint_world14 import terms
from raw_lexical_odds import put
prefix='nested_phase65';rawp='nested_raw_fit.raw';raw=Path(rawp).read_bytes();base=Path('nested_raw_ppm_base.bin').read_bytes();m=json.load(open('nested_raw_ppm_result.json'))['base']
K=('prior','nested','flat','fold');A={k:terms(prefix+'_'+k+'.nsl')for k in K};M={k:Model.read(Path(prefix+'_'+k+'.head').read_bytes())for k in K}
need=set();wmax=max(map(len,M['nested'].words()));R=A['nested'];assert all(i+wmax<=j for (i,t),(j,u)in zip(R,R[1:]))
for k,V in A.items():
 assert [i for i,t in V]==[i for i,t in R]
 for i,t in V:
  for l,c,q in t:
   assert not c and l<=wmax;need.update(range(i,i+l))
pr=subprocess.Popen(['./ppm_target_rational',rawp,str(m['depth']),str(m['capacity'])],stdout=subprocess.PIPE,text=True);Q={}
for i,v in enumerate(pr.stdout):
 if i in need:a,b=map(int,v.split());Q[i]=a/b
assert pr.wait()==0 and len(Q)==len(need)
def gate_offer(r):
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
 # Legal uint64 gate ticket range; actual code length, no hand-tuned
 # threshold. FP offer only; include exact endpoints per fee class.
 for z in range(1,10):
  cap=(1<<(7*z))-1
  for q in (F(g).limit_denominator(cap),F(1,cap+1),F(cap,cap+1)):
   if 0<q<1:S.add((q.denominator-q.numerator,q.numerator))
 def gain(a,b):
  return sum(log2((a+b*x)/(a+b))for x in r)
 best={}
 for a,b in S:
  fee=len(put(a))+len(put(b));v=gain(a,b)
  if fee not in best or v>best[fee][0]:best[fee]=(v,a,b)
 return g,[(a,b,v)for v,a,b in sorted(best.values(),key=lambda x:len(put(x[1]))+len(put(x[2])))]
r={k:[sum(q/prod(Q[j]for j in range(i,i+l))for l,c,q in t)for i,t in A[k]]for k in K}
P=Prepared('./libsemantic_shared_renewal_io.so',raw,m['depth'],m['capacity'],1,1,0,4175235072,83.846)
O=dict(scope='exact shared PPM-only raw renewal, physical 9B PPM CP comparator, all NLM1 framing paid; COPY OFF',base=P.plan,arms={},rows=[])
for k in K:
 g,menu=gate_offer(r[k]);O['arms'][k]=dict(gate_fp=g,menu=menu);ns=Path(prefix+'_'+k+'.nsl').read_bytes()
 for a,b,approx in menu:
  M[k].gate=(a,b);cp=M[k].wire();fee=len(cp)-len(base)
  z=P.score(ns,a,b,fee,83.846);iv=logR(z['relative_paid']);rv=logR(z['raw']);row=dict(kind=k,gate=[a,b],bytes=len(cp),paid_gain=list(map(float,iv)),paid_exact=list(map(str,iv)),raw_score=list(map(float,rv)),fp_gain=approx,seconds=z['seconds'],sha=hashlib.sha256(cp).hexdigest());O['rows'].append(row);print(row,flush=True)
 best=max((x for x in O['rows']if x['kind']==k),key=lambda x:x['paid_gain'][0]);M[k].gate=tuple(best['gate']);Path(prefix+'_'+k+'.bin').write_bytes(M[k].wire());O['arms'][k]['best']=best
P.close();Path(prefix+'_score.json').write_text(json.dumps(O,indent=2));print('BEST',{k:(v['best']['bytes'],v['best']['paid_gain']) for k,v in O['arms'].items()},flush=True)
