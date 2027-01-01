"""Actual proper first-delimiter segment law: fixed old reserve,
source-born finite Recipe, each invalid/non-first-delimiter renderer
falls back unchanged old event. Each field terminates a.s. by strict
old immediate STOP reserve. All eight physical-support survivors.
"""
import sys,time,json,hashlib,resource,base64
from pathlib import Path
from fractions import Fraction as F
from causal_native_package import Reader,finish
from phase194_joint_local import read_jml
from phase234_query_library import decode as decode_base
from phase233_causal_query_fit import fit_rate,score
from learned_span_operations import SpanBank
from causal_join_emitter import Recipe
from jml_symbol_mass import symbol_masses,first_delimiter_segments
from joint_latent_parse import Limits
from phase239_source_segment_acquire import Prior
from phase165_joint_raw_grammar import blob
from raw_lexical_odds import put

def wire(base,G,x,rate):
 assert 0<rate<1
 return b'JSG1'+blob(base)+blob(x.wire(G))+put(rate.numerator)+put(rate.denominator)
def decode(z):
 R=Reader(z);assert R.raw(4)==b'JSG1';base=R.blob();old,K,G,D,w=decode_base(base);s=R.blob();Q=Reader(s);x=Recipe.read(Q,G);finish(Q,x.wire(G));r=F(R.uint(),R.uint());finish(R,wire(base,G,x,r));x.validate(G,K,1);return base,K,G,x,r

def count(V,R,w,st,D):
 n=h=u=0
 for x in R.assignments(V):
  z=R.render.apply(x,V.bank,V.L);n+=1;a,b,stop=next(first_delimiter_segments(z,D));valid=not stop and b==len(z)
  if not valid:u+=1
  elif not st and z==w:h+=1
 assert h+u<=n
 return n,h,u

def ratios(X,pp,g,pbi,rli,G,bank,T,sec,records):
 L=Limits(sys.maxsize,records,sec);D=tuple(G.tok.words[i]for i in G.source_delims);src=tuple(sorted({r.argument for x in T for a in x.atoms for r,v in a.columns}));A=[[]for x in T];C=[[0,0,0,0]for x in T];frames=0
 for i,j,P in symbol_masses(X,pp,F(*g),pbi,rli,trusted=True,select=(0,)):
  s=X[i][0];V=Prior(G,bank,src,L)
  for a,b,st in first_delimiter_segments(s,D):
   w=s[a:b];lo=hi=F(1)
   for x,y in P[a:b+int(st)]:lo*=x;hi*=y
   for k,x in enumerate(T):
    n,h,u=count(V,x,w,st,D);R=(F(1),F(1))if not n else(F(u,n)+F(h,n)/hi,F(u,n)+F(h,n)/lo);A[k].append(R);C[k][0]+=bool(n);C[k][1]+=bool(h);C[k][2]+=n;C[k][3]+=u
   if not st:V.append(w)
  frames+=1
  if frames%100==0:print('source fit ledger',frames,flush=True)
 assert frames==len(X);return A,C

def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,inp.open()));base=Path('phase234_causal_query_library.private.bin').read_bytes();old,bank,G,_,_=decode_base(base);pp,g,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());assert G.wire()==M.G.wire();path=Path('phase239_source_segment_recipes.private.bin');R=Reader(path.read_bytes());assert R.raw(4)==b'CSQ1' and SpanBank.read(R.blob(),G).wire()==bank.wire() and R.blob()==hashlib.sha256(inp.read_bytes()).digest();T=[]
 for _ in range(R.uint()):
  b=R.blob();q=Reader(b);x=Recipe.read(q,G);finish(q,x.wire(G));R.uint();T.append(x)
 assert R.i==len(R.z);R=Reader(Path('phase241_source_support_survivors.private.bin').read_bytes());assert R.raw(4)==b'SUB2'and R.blob()==hashlib.sha256(path.read_bytes()).digest();J=[]
 for _ in range(R.uint()):J.append(R.uint());R.uint();R.uint()
 assert R.i==len(R.z);T=tuple(T[i]for i in J);pbi=Path('phase170_ppm_byte.private.bin').read_bytes();rli=Path('phase192_structured_local_ratio.private.bin').read_bytes();A,C=ratios(X,pp,g,pbi,rli,G,bank,T,sec,records);S=1<<24;out=[];best=None
 for j,(x,R)in enumerate(zip(T,A)):
  D=fit_rate(R,24);fee0=8*(len(wire(base,G,x,F(1,2)))-len(base))*S;U=min(d[3]for d in D)-fee0;win=None
  for rate,lo,hi,upper in D:
   cp=wire(base,G,x,rate);f=8*(len(cp)-len(base))*S;assert f>=fee0;z=(lo-f,hi-f,cp,rate)
   if win is None or z[0]>win[0]:win=z
  out.append(dict(provider_events=C[j][0],hit_events=C[j][1],bindings=C[j][2],invalid_fallback_bindings=C[j][3],bytes=len(win[2]),paid_bits=[win[0]/S,win[1]/S],all_rate_paid_upper=U/S));print('source rate',j,out[-1]['paid_bits'],out[-1]['all_rate_paid_upper'],flush=True)
  if best is None or win[0]>best[0]:best=win+(j,)
 res=dict(scope='actual TRAIN proper source first-delimiter single recipe+fixed old reserve; same JQG2 query/answer control, invalid branch old; no TEST',frames=len(X),recipes=len(T),results=out,global_paid_upper_bits=max(a['all_rate_paid_upper']for a in out),winner=best[0]>0,verified=False)
 if best[0]>0:
  b,K,G,x,r=decode(best[2]);assert b==base;Z,C2=ratios(X,pp,g,pbi,rli,G,K,(x,),sec,records);assert tuple(Z[0])==tuple(A[best[-1]]);lo,hi=score(Z[0],r,24);fee=8*(len(best[2])-len(base))*S;assert (lo-fee,hi-fee)==best[:2];Path('phase242_source_segment.private.bin').write_bytes(best[2]);res.update(best_paid_bits=[best[0]/S,best[1]/S],best_bytes=len(best[2]),verified=True)
 res.update(seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return res
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase242_source_segment_fit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
