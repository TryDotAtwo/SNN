"""One prospective official PCFG productivity paired-string assay.
Only generic whitespace tokenization; no known operator/parse labels.
"""
from pathlib import Path
from collections import Counter
from nominal_grammar import fit,wire,read,NominalGrammar
from nominal_slice import Orbit,mobile_candidates
from synchronous_macro import tok
from scan_protocol import Nearest
import argparse,time,json,resource,hashlib,subprocess

def pairs(src,tgt):
 x=Path(src).read_text().splitlines();y=Path(tgt).read_text().splitlines()
 assert len(x)==len(y) and len(x)>0
 return [(tuple(a.split()),tuple(b.split())) for a,b in zip(x,y)]
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fit_main(src,tgt,out,seconds):
 t=time.perf_counter();data=pairs(src,tgt);v,T,I=tok(data);P=list(T.items())
 O=Orbit(len(v),mobile_candidates(P));D=O.dictionary(P)
 out=Path(out);out.mkdir(exist_ok=True)
 R=dict(rows=len(data),unique_inputs=len(T),vocab=len(v),mobile=len(O.mobile),orbit_unique=None if D is None else len(D),train_src_sha256=digest(src),train_tgt_sha256=digest(tgt),max_input_len=max(map(len,T)),max_output_len=max(map(len,T.values())))
 if D is None:
  R['status']='conflicting_nominal_orbit';print(json.dumps(R));(out/'fit.json').write_text(json.dumps(R,indent=2));return
 L={x:y for x,y in D.items()if not(x and all(z>=O.base for z in x)and x==y)}
 # Complete raw/orbit dictionaries and explicit copy-only candidate.
 CP={'raw':wire(v,Orbit(len(v),()),T,[],False),'orbit':wire(v,O,D,[],False),'orbit_copy':wire(v,O,L,[],True),'copy_only':wire(v,O,{},[],True)}
 for n,w in CP.items():(out/(n+'.ngp')).write_bytes(w)
 for n in ('raw','orbit','orbit_copy'):
  vv,G=read(CP[n]);assert vv==v and all(G.decode(x)==y for x,y in P)
 prep=time.perf_counter()-t
 print(json.dumps(dict(**R,baseline_wires={n:len(w)for n,w in CP.items()},prep_s=prep)),flush=True)
 G,z=fit(v,P,max(0,seconds-prep),'gamma',True)
 if G is None:R.update(z)
 else:
  w=wire(v,G.O,G.L,G.R,G.copy);(out/'nominal.ngp').write_bytes(w)
  vv,H=read(w);assert vv==v and all(H.decode(x)==y for x,y in P)
  R.update(z);R['baseline_wires']={n:len(w)for n,w in CP.items()};R['complete_fit_seconds']=time.perf_counter()-t;R['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  R['frozen_files']={p.name:digest(p)for p in out.glob('*.ngp')}
 (out/'fit.json').write_text(json.dumps(R,indent=2));print(json.dumps(R),flush=True)

def eval_main(src,tgt,out):
 out=Path(out);subprocess.run(['sha256sum','-c',str(out/'FROZEN.sha256')],check=True)
 data=pairs(src,tgt);models={}
 for n in ('raw','orbit','orbit_copy','copy_only','nominal'):
  v,G=read((out/(n+'.ngp')).read_bytes());models[n]=G
 I={t:i for i,t in enumerate(v)};cases=[];oov_x=oov_y=0
 for x,y in data:
  ox=any(t not in I for t in x);oy=any(t not in I for t in y)
  oov_x+=ox;oov_y+=oy;cases.append((None if ox else tuple(I[t]for t in x),y))
 N=Nearest(models['orbit'].L);O=models['orbit'].O
 def nn(x):
  a,n,_=O.input(x);z=N.decode(a)
  if z is None or any(t>=O.base+len(n)for t in z):return None
  return O.expand(z,n)
 def raw_mobile_copy(x):return tuple(t for t in x if t in O.mobile)
 R={}
 for n,fn in [(n,G.decode)for n,G in models.items()]+[('orbit_nearest',nn),('raw_mobile_copy',raw_mobile_copy)]:
  t=time.perf_counter();c=Counter()
  for x,y in cases:
   z=None if x is None else fn(x)
   if z is None:c['none']+=1
   elif tuple(v[j]for j in z)==y:c['exact']+=1
   else:c['wrong']+=1
  assert sum(c.values())==len(data);R[n]=dict(c,seconds=time.perf_counter()-t)
  print(n,R[n],flush=True)
 raw_train=models['raw'].L;known_test=[x for x,y in cases if x is not None]
 R.update(rows=len(data),unique_raw_input=len({x for x,y in data}),train_overlap=len(set(known_test)&set(raw_train)),oov_input_rows=oov_x,oov_output_rows=oov_y,test_src_sha256=digest(src),test_tgt_sha256=digest(tgt),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 (out/'eval.json').write_text(json.dumps(R,indent=2));print(json.dumps(R),flush=True)
 subprocess.run(['sha256sum','-c',str(out/'FROZEN.sha256')],check=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('fit','eval'));p.add_argument('src');p.add_argument('tgt');p.add_argument('out');p.add_argument('--seconds',type=float);a=p.parse_args()
 if a.mode=='fit':assert a.seconds is not None;fit_main(a.src,a.tgt,a.out,a.seconds)
 else:eval_main(a.src,a.tgt,a.out)
