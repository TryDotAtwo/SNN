"""Full source-only paid JQG1 query-law control. Same JDL1 answer
law, actual full recipe+SpanBank+rate physical code, proper old reserve.
No answer file or TEST; all source-only finite recipes are fitted.
"""
import sys,time,json,math,base64,hashlib,resource
from pathlib import Path
from fractions import Fraction as F
from raw_lexical_odds import put
from phase165_joint_raw_grammar import blob,readblob
from causal_native_package import Reader,finish
from phase194_joint_local import read_local,read_jml
from learned_span_operations import SpanBank
from causal_join_emitter import View,Recipe
from jml_field_mass import field_masses
from joint_latent_parse import Limits,Refused
from predictive_state_operations import ticks,Refused as WorkRefused

def encode(old,bank,recipe,G,rate):
 if not 0<rate<1:raise ValueError('strict positive old reserve')
 return b'JQG1'+blob(old)+blob(bank.wire())+blob(recipe.wire(G))+put(rate.numerator)+put(rate.denominator)
def decode(z):
 R=Reader(z);assert R.raw(4)==b'JQG1';old=R.blob();jml,_=read_local(old);_,_,M=read_jml(jml);G=M.G;bank=SpanBank.read(R.blob(),G);w=R.blob();r=Reader(w);x=Recipe.read(r,G);finish(r,x.wire(G));rate=F(R.uint(),R.uint());finish(R,encode(old,bank,x,G,rate));x.validate(G,bank,1);return old,bank,x,G,rate

def ratio(n,h,lo,hi):return (F(1),F(1))if not n else (F(h,n)/hi,F(h,n)/lo)
def score(R,rate,bits):
 a=b=0
 for lo,hi in R:
  a+=ticks(1-rate+rate*lo,bits)[0];b+=ticks(1-rate+rate*hi,bits)[1]
 return a,b

def fit_rate(R,bits):
 # Approximate rate only generates encodable offers. Certified upper
 # by tangent of the exact upper-endpoint concave log objective.
 N=len(R);r=tuple(float(hi)for lo,hi in R)
 def derivative(a):return sum((z-1)/(1-a+a*z)for z in r)
 a=0.;b=1.
 while (b-a)*N>1:
  c=(a+b)/2
  if derivative(c)>0:a=c
  else:b=c
 c=(a+b)/2;rates={F(1,N),F(N-1,N),F(c).limit_denominator(N),F(max(1,min(N-1,round(c*N))),N)};rates={v for v in rates if 0<v<1}
 result=[];S=1<<bits
 for v in sorted(rates):
  lo,hi=score(R,v,bits);dl=dh=0
  for l,h in R:
   d=(h-1)/(1-v+v*h)*S;dl+=d.numerator//d.denominator;dh+=-((-d.numerator)//d.denominator)
  t=2*max(F(0),dh*(1-v),-dl*v);upper=hi+(t.numerator+t.denominator-1)//t.denominator;result.append((v,lo,hi,upper))
 return result

def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,inp.open()));old=Path('phase194_local_joint_direct.private.bin').read_bytes();jml,_=read_local(old);pp,g,M=read_jml(jml);G=M.G
 report=json.loads(Path('phase232_causal_query_acquire.json').read_text());assert report['complete'] and report['source_frames']==len(X);R=Reader(Path('phase232_causal_query_recipes.private.bin').read_bytes());assert R.raw(4)==b'CQB1';bank=SpanBank.read(R.blob(),G);assert R.blob()==hashlib.sha256(inp.read_bytes()).digest();O=[]
 for _ in range(R.uint()):
  w=R.blob();r=Reader(w);x=Recipe.read(r,G);finish(r,x.wire(G));x.validate(G,bank,1);O.append((x,R.uint()))
 assert R.i==len(R.z) and len(O)==report['distinct_recipes'];Y=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));bits=24;scale=1<<bits;L=Limits(sys.maxsize,records,sec);A=[[]for _ in O];cnt=[[0,0,0]for _ in O];done=0;reason=None
 try:
  for i,((s,q),(_,j,(lo,hi)))in enumerate(zip(X,Y)):
   with View(G,bank,((0,s),),1,L,cache_cells=records)as V:
    for k,(x,w)in enumerate(O):
     n,h,z=x.counts(V,q);A[k].append(ratio(n,h,lo,hi));cnt[k][0]+=bool(n);cnt[k][1]+=bool(h);cnt[k][2]+=n
   done+=1
 except (Refused,WorkRefused,MemoryError,RecursionError) as e:reason=str(e)
 out=dict(scope='same TRAIN raw query mixture, strongest JDL1 conditional answer unchanged; all finite direct source-only recipes; no TEST',response_frames=done,expected_frames=len(X),complete=done==len(X) and reason is None,reason=reason,source_recipes=len(O),source_NLL_bits=report['directed_query_NLL_bits'])
 if out['complete']:
  best=(0,None);rows=[];global_upper=None
  for i,((x,w),r)in enumerate(zip(O,A)):
   trials=fit_rate(r,bits);u=min(z[3]for z in trials);alpha=F(1,2);minfee=8*(len(encode(old,bank,x,G,alpha))-len(old))*scale;assert all(8*(len(encode(old,bank,x,G,z[0]))-len(old))*scale>=minfee for z in trials);u-=minfee;global_upper=u if global_upper is None else max(global_upper,u)
   b=None
   for rate,lo,hi,upper in trials:
    cp=encode(old,bank,x,G,rate);fee=8*(len(cp)-len(old))*scale;v=(lo-fee,hi-fee,rate,cp)
    if b is None or v[0]>b[0]:b=v
   rows.append(dict(support_offer=w,frames_provider_nonempty=cnt[i][0],frames_exact_query_hit=cnt[i][1],all_bindings=cnt[i][2],direct=x in set(x.independent()),candidate_bytes=len(b[3]),best_rate=[b[2].numerator,b[2].denominator],paid_interval_bits=[b[0]/scale,b[1]/scale],certified_all_rate_paid_upper_bits=u/scale))
   if b[0]>best[0]:best=(b[0],(i,b))
  out.update(candidates=rows,global_all_rate_paid_upper_bits=global_upper/scale,winner=best[1] is not None)
  if best[1] is not None:
   i,b=best[1];base,K,x,G,rate=decode(b[3]);assert base==old;Z=[];L=Limits(sys.maxsize,records,sec)
   for (s,q),(_,j,(lo,hi))in zip(X,Y):
    with View(G,K,((0,s),),1,L,cache_cells=records)as V:n,h,z=x.counts(V,q);Z.append(ratio(n,h,lo,hi))
   assert tuple(Z)==tuple(A[i]);a,c=score(Z,rate,bits);fee=8*(len(b[3])-len(old))*scale;assert (a-fee,c-fee)==b[:2];Path('phase233_causal_query.private.bin').write_bytes(b[3]);out.update(best_bytes=len(b[3]),best_paid_bits=[(a-fee)/scale,(c-fee)/scale],verified=True)
 out.update(seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return out
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase233_causal_query_fit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
