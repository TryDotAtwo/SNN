"""Joint fitting of shared physically priced direct causal query recipes.
All finite subsets; continuous concavity upper; exact rational discrete
candidate and independent replay. Source only, same JDL1 answer law.
"""
import sys,time,json,math,base64,hashlib,resource,itertools
from pathlib import Path
from fractions import Fraction as F
from functools import reduce
from math import gcd
import numpy as np
from raw_lexical_odds import put
from phase165_joint_raw_grammar import blob
from causal_native_package import Reader,finish
from phase194_joint_local import read_local,read_jml
from learned_span_operations import SpanBank
from causal_join_emitter import View,Recipe
from jml_field_mass import field_masses
from joint_latent_parse import Limits
from predictive_state_operations import ticks
from phase233_causal_query_fit import ratio

def wire(old,bank,G,recs,w):
 w=tuple(w);assert len(w)==len(recs)+1 and min(w)>0 and reduce(gcd,w)==1
 return b'JQG2'+blob(old)+blob(bank.wire())+put(len(recs))+b''.join(blob(x.wire(G))for x in recs)+b''.join(put(a)for a in w)
def decode(z):
 R=Reader(z);assert R.raw(4)==b'JQG2';old=R.blob();jml,_=read_local(old);_,_,M=read_jml(jml);G=M.G;bank=SpanBank.read(R.blob(),G);D=[]
 for _ in range(R.uint()):
  w=R.blob();r=Reader(w);x=Recipe.read(r,G);finish(r,x.wire(G));x.validate(G,bank,1);D.append(x)
 w=tuple(R.uint()for _ in range(len(D)+1));finish(R,wire(old,bank,G,D,w));return old,bank,G,tuple(D),w

def evaluate(A,w,bits):
 S=1<<bits;z=sum(w);lo=hi=0;grad=[0]*len(w)
 for row in A:
  l=F(sum(a*x[0]for a,x in zip(w,row)),z);h=F(sum(a*x[1]for a,x in zip(w,row)),z);lo+=ticks(l,bits)[0];hi+=ticks(h,bits)[1]
  for j,x in enumerate(row):
   p=x[1]/h*S;grad[j]+= -((-p.numerator)//p.denominator)
 return lo,hi,hi+2*max(0,max(grad)-len(A)*S)

def offers(A,N,end):
 # Numerical optimization only proposes discrete primitive weight vectors;
 # exact upper and verification do not depend on its success.
 H=np.array([[float(x[1])for x in row]for row in A]);k=H.shape[1];p=np.full(k,1/k);seen=set();out={};unit=tuple([1]*k);out[sum(len(put(v))for v in unit)]=(float(np.log2(H@p).sum()),unit)
 def record(p):
  for den in (N,127,127*128+127):
   w=tuple(max(1,int(round(z*den)))for z in p);g=reduce(gcd,w);w=tuple(a//g for a in w);cost=sum(len(put(v))for v in w);value=float(np.log2(H@(np.array(w,dtype=float)/sum(w))).sum());old=out.get(cost)
   if old is None or value>old[0]:out[cost]=(value,w)
 while time.perf_counter()<end:
  d=H@p;v=(H/d[:,None]).sum(0);j=int(np.argmax(v));record(p);key=tuple(max(1,int(round(z*N)))for z in p)
  # Two physically justified stopping routes: tangent gap <8 bits (one
  # encoded byte), or same discrete proposal despite further numeric work.
  if 2*(float(v[j])-N)<8 or key in seen:break
  seen.add(key);D=H[:,j]-d;a=0.;b=1.
  while (b-a)*N>1:
   c=(a+b)/2;r=float((D/(d+c*D)).sum())
   if r>0:a=c
   else:b=c
  x=(a+b)/2;p*=1-x;p[j]+=x
 return {w for _,w in out.values()}

def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,inp.open()));old=Path('phase194_local_joint_direct.private.bin').read_bytes();jml,_=read_local(old);pp,g,M=read_jml(jml);G=M.G;report=json.loads(Path('phase232_causal_query_acquire.json').read_text());assert report['complete'];R=Reader(Path('phase232_causal_query_recipes.private.bin').read_bytes());assert R.raw(4)==b'CQB1';bank=SpanBank.read(R.blob(),G);assert R.blob()==hashlib.sha256(inp.read_bytes()).digest();D=[]
 for _ in range(R.uint()):
  b=R.blob();r=Reader(b);x=Recipe.read(r,G);finish(r,x.wire(G));R.uint();D.append(x)
 assert R.i==len(R.z) and len(D)==report['distinct_recipes'] and all(x in set(x.independent())for x in D)
 B=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));A=[];L=Limits(sys.maxsize,records,sec)
 for (s,q),(_,j,(lo,hi))in zip(X,B):
  row=[(F(1),F(1))]
  with View(G,bank,((0,s),),1,L,cache_cells=records)as V:
   for x in D:n,h,z=x.counts(V,q);row.append(ratio(n,h,lo,hi))
  A.append(tuple(row))
 print("exact source rows",len(A),flush=True)
 best=None;results=[];bits=24;S=1<<bits;incumbent=json.loads(Path('phase233_causal_query_fit.json').read_text())['global_all_rate_paid_upper_bits']
 for k in range(1,len(D)+1):
  for I in itertools.combinations(range(len(D)),k):
   Z=tuple(D[i]for i in I);Q=tuple((r[0],)+tuple(r[i+1]for i in I)for r in A);T=offers(Q,len(X),t+sec);fee0=8*(len(wire(old,bank,G,Z,(1,)*(k+1)))-len(old))*S;bu=None;bb=None
   for w in sorted(T):
    lo,hi,u=evaluate(Q,w,bits);cp=wire(old,bank,G,Z,w);fee=8*(len(cp)-len(old))*S;assert fee>=fee0
    bu=u-fee0 if bu is None else min(bu,u-fee0)
    if bb is None or lo-fee>bb[0]:bb=(lo-fee,hi-fee,w,cp)
   print("subset",k,len(T),bb[0]/S,bu/S,flush=True)
   results.append(dict(recipes=k,offers=len(T),best_bytes=len(bb[3]),best_paid=[bb[0]/S,bb[1]/S],continuous_paid_upper=bu/S))
   if best is None or bb[0]>best[0]:best=bb
 out=dict(scope='actual TRAIN direct causal query-library fixed mixture + same JDL1 conditional answer, complete finite subsets, no TEST',subset_results=results,query_recipe_count=len(D),incumbent_single_paid_upper=incumbent,winner=best[0]/S>incumbent,best_paid=[best[0]/S,best[1]/S],best_bytes=len(best[3]),verified=False)
 if out['winner']:
  b,K,G,Z,w=decode(best[3]);assert b==old;Q=[];L=Limits(sys.maxsize,records,sec)
  for (s,q),(_,j,(lo,hi))in zip(X,B):
   row=[(F(1),F(1))]
   with View(G,K,((0,s),),1,L,cache_cells=records)as V:
    for x in Z:n,h,z=x.counts(V,q);row.append(ratio(n,h,lo,hi))
   Q.append(tuple(row))
  a,c,_=evaluate(Q,w,bits);fee=8*(len(best[3])-len(old))*S;assert (a-fee,c-fee)==best[:2];Path('phase234_causal_query_library.private.bin').write_bytes(best[3]);out['verified']=True
 out.update(seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return out
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase234_query_library.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
