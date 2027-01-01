"""Directed concavity certificate for the two survivor rate intervals
where the original tangent at coarse source-derived rate was loose.
Only actual unresolved models; no new proposals or TEST.
"""
import sys,time,json,base64,hashlib
from pathlib import Path
from fractions import Fraction as F
from causal_native_package import Reader,finish
from phase194_joint_local import read_jml
from phase234_query_library import decode as decode_base
from learned_span_operations import SpanBank
from causal_join_emitter import Recipe
from phase242_source_segment_fit import ratios,wire
from predictive_state_operations import ticks

def bound(R,bits,fee):
 S=1<<bits;lo=F(0);hi=F(1);best=None;calls=0
 def gradient(v):
  a=b=0
  for l,h in R:
   d=(h-1)/(1-v+v*h)*S;a+=d.numerator//d.denominator;b+=-((-d.numerator)//d.denominator)
  return a,b
 a,b=gradient(lo);calls+=1
 if b<=0:return -fee,calls,'neutral derivative'
 while True:
  # Rational interior dyadic, positive even with zero dynamic support.
  v=(lo+hi)/2;a,b=gradient(v);calls+=1;z=sum(ticks(1-v+v*h,bits)[1]for l,h in R);d=2*max(F(0),b*(hi-v),-a*(v-lo));U=z+(d.numerator+d.denominator-1)//d.denominator-fee;best=U if best is None else min(best,U)
  if best<=0:return best,calls,'strict paid exclusion'
  if a>0:lo=v
  elif b<0:hi=v
  else:return best,calls,'derivative interval includes optimum'
  if (hi-lo)*S<=1:return best,calls,'directed score grid resolution'

def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,inp.open()));base=Path('phase234_causal_query_library.private.bin').read_bytes();old,bank,G,_,_=decode_base(base);pp,g,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());path=Path('phase239_source_segment_recipes.private.bin');R=Reader(path.read_bytes());assert R.raw(4)==b'CSQ1'and SpanBank.read(R.blob(),G).wire()==bank.wire()and R.blob()==hashlib.sha256(inp.read_bytes()).digest();T=[]
 for _ in range(R.uint()):
  b=R.blob();r=Reader(b);x=Recipe.read(r,G);finish(r,x.wire(G));R.uint();T.append(x)
 R=Reader(Path('phase241_source_support_survivors.private.bin').read_bytes());assert R.raw(4)==b'SUB2'and R.blob()==hashlib.sha256(path.read_bytes()).digest();I=[]
 for _ in range(R.uint()):I.append(R.uint());R.uint();R.uint()
 q=json.loads(Path('phase242_source_segment_fit.json').read_text());J=tuple(j for j,z in enumerate(q['results'])if z['all_rate_paid_upper']>0);T=tuple(T[I[j]]for j in J);A,C=ratios(X,pp,g,Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),G,bank,T,sec,records);bits=24;S=1<<bits;U=[]
 for j,x,R in zip(J,T,A):
  fee=8*(len(wire(base,G,x,F(1,2)))-len(base))*S;u,n,reason=bound(R,bits,fee);U.append(dict(candidate=j,paid_upper_bits=u/S,iterations=n,reason=reason))
 result=dict(scope='actual unresolved JSG1 single source-segment recipes; directed continuous rate bracket, all old/same data; no TEST',refined=U,all_original_offers_excluded=all(z['paid_upper_bits']<=0 for z in U),seconds=time.perf_counter()-t);return result
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase243_source_rate_certificate.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
