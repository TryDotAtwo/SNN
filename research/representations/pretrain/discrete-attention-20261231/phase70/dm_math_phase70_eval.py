"""One-shot evaluation only after frozen source manifest. Independent
opaque numeral generator panels and dynamic true raw cylinders."""
from pathlib import Path
from fractions import Fraction as F
from tempfile import TemporaryDirectory
from time import perf_counter
import json,hashlib,os,subprocess,sys
from dm_math_phase70_model import contexts
from dm_math_phase70_model import Composition,anum
from semantic_shared_renewal_io import Prepared
from raw_semantic_gate_select_world import logR
from raw_semantic_prompt_affine_assay import exact_native,logb,qround,Q
from raw_record_schema import field
from raw_lexical_odds import put

def sha(z):return hashlib.sha256(z).hexdigest()
def main(manifest,out):
 t=perf_counter();C=json.load(open(manifest));assert C['test_not_generated']
 for p,h in C['source_sha'].items():assert sha(Path(p).read_bytes())==h,(p,h)
 M={k:Composition.read(Path(v['path']).read_bytes())for k,v in C['models'].items()}
 for k,v in C['models'].items():assert sha(M[k].wire())==v['sha']
 B=Path(C['baseline']['path']).read_bytes();assert sha(B)==C['baseline']['sha'];assert all(x.base==B for x in M.values());m=M['selected'];env=dict(os.environ,PYTHONPATH=C['generator_env']);results={}
 # Both independent panels generated only now. Extra excludes exact
 # prompt IDs from FIT and first panel, never fed back to learner.
 H=['dm_math_phase69_combined_prompt_hashes.json','dm_math_phase69_extra_prompt_hashes.json','dm_math_phase70_fit_prompt_hashes.json']
 for mode in ('test','extra'):
  pref='dm_math_phase70_'+mode;assert not Path(pref+'.raw').exists();subprocess.run([sys.executable,'dm_math_phase70_generate.py',mode,pref,'1000',*H],env=env,check=True);meta=json.load(open(pref+'_meta.json'));raw=Path(pref+'.raw').read_bytes();Z=list(contexts(raw));G=[]
  for r in raw.split(b'\n\n'):
   if not r:continue
   q,a=r.split(b'\n');G.append((q,a+b'\n\n'))
  assert len(G)==len(Z)==1000;assert all(q==r for (i,q),(r,a)in zip(Z,G));Y={k:[z.predict(q)for q,a in G]for k,z in M.items()};J=dict(scope='independent source-frozen opaque raw arithmetic, dynamic answer, no official score',meta=meta,raw={},predictions={},prompt={})
  for k,z in M.items():
   V=Y[k];numeric=0;matches=0;known=0
   for v,(q,a)in zip(V,G):
    if v is None:continue
    known+=1;matches+=v+b'\n\n'==a;n=anum(z.numeric,v,z.sep);p=anum(z.numeric,a[:-2],z.sep);numeric+=n is not None and p is not None and n==p
   J['predictions'][k]=dict(known=known,raw_matches=matches,numeric_matches=numeric,requested=len(G))
  d=C['baseline'];u=perf_counter();P=Prepared('./libsemantic_shared_renewal_io.so',raw,d['depth'],d['capacity'],d['K'],d['a'],d['b'],C['native_memory'],C['native_seconds']);cache={}
  for k,z in M.items():
   ns,s=z.table(raw);fee=len(z.wire())-len(B);g=F(z.gate[1],sum(z.gate));key=(ns,g)
   if key in cache:iv,f0,sec=cache[key];iv=[v+8*(f0-fee)for v in iv];reused=True
   else:
    q=P.score(ns,*z.gate,fee,C['native_seconds']);iv=logR(q['relative_paid']);sec=q['seconds'];cache[key]=(iv,fee,sec);reused=False
   J['raw'][k]=dict(s,bytes=len(z.wire()),paid_gain=list(map(float,iv)),paid_exact=list(map(str,iv)),native_seconds=sec,same_law_reuse=reused)
  P.close();J['raw_seconds']=perf_counter()-u;print(mode,J['predictions'],J['raw'],flush=True)
  # Exact dynamic true/predicted word, both complete answer cylinders
  # first-hit double-LF; no earlier semantic activation in fresh prompt.
  J['prompt']={};pcache={}
  for name,m in M.items():
   pkey=(tuple(Y[name]),m.gate)
   if pkey in pcache:
    J['prompt'][name]=dict(pcache[pkey],same_law_reuse=True);continue
   packet=bytearray(b'DMP1'+field(B)+put(m.gate[0])+put(m.gate[1])+put(len(G)));active=[]
   for (q,a),v in zip(G,Y[name]):
    p=q+b'\n';A=list(contexts(p));assert len(A)==1 and A[0][0]==len(p);w=v+b'\n\n'if v is not None else b'';assert b'\n'not in a[:-2]and(not w or b'\n'not in w[:-2]);packet+=field(p)+field(a)+field(w);active.append((w==a,bool(w)))
   stats=dict(requested=len(G),evaluated=0,refused=0,active=0,deterministic_matches=0,certified_correct=0,certified_wrong=0,certified=0);sums={k:[0,0]for k in ('base_correct','semantic_correct','launch_boundary','semantic_predicted')};cnt={k:0 for k in sums};loss={k:[F(0),F(0)]for k in ('base_correct','semantic_correct')};retries={k:[F(0),F(0),0]for k in loss};native=None
   u=perf_counter()
   with TemporaryDirectory()as tmp:
    p=Path(tmp)/'p.dmp';p.write_bytes(packet);proc=subprocess.Popen(['./semantic_prompt_dynamic',str(p),str(C['native_memory']),str(C['prompt_seconds'])],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    for line in proc.stdout:
     q=json.loads(line)
     if 'case'not in q:native=q;continue
     if q.get('refused'):stats['refused']+=1;continue
     j=q['case'];ok,act=active[j];assert q['active']==act and q['prediction_matches']==ok;stats['evaluated']+=1;stats['active']+=act;stats['deterministic_matches']+=ok
     for k in sums:
      if k not in q:continue
      a,b=exact_native(q[k]);a=max(F(0),min(F(1),a));b=max(F(0),min(F(1),b));sums[k][0]+=qround(a);sums[k][1]+=qround(b,True);cnt[k]+=1
      if k=='semantic_predicted'and a>F(1,2):stats['certified']+=1;stats['certified_correct']+=ok;stats['certified_wrong']+=not ok
      if k in loss and a>0:
       l,h=logb(a);v,w=logb(b);loss[k][0]-=w;loss[k][1]-=l;retries[k][0]+=1/b;retries[k][1]+=1/a;retries[k][2]+=1
    err=proc.stderr.read();rc=proc.wait()
   P0=dict(stats,uncompleted=len(G)-stats['evaluated'],native=native,exit_code=rc,seconds=perf_counter()-u,mean_intervals={k:[float(F(v[0],Q*max(1,cnt[k]))),float(F(v[1],Q*max(1,cnt[k])))]for k,v in sums.items()},known_counts=cnt,nll={k:list(map(float,v))for k,v in loss.items()},mean_iid_oracle_attempts={k:[float(v[0]/max(v[2],1)),float(v[1]/max(v[2],1))]for k,v in retries.items()});J['prompt'][name]=P0;pcache[pkey]=P0;print(mode,name,'prompt',P0,flush=True)
  results[mode]=J
  if mode=='test':H.append(pref+'_prompt_hashes.json')
 # Evaluator-only opaque glyph verification after freeze, no learner use.
 sys.path[:0]=['dm_math_source','dm_math_deps'];from dm_math_phase70_generate import encoder
 E=encoder();digit_equal=all(m.numeric.digits.get(E(i)[0])==i for i in range(m.numeric.radix));O=dict(scope='prospective independent compositional expression + longer extrapolation, no closed bank, no test refit',evaluator_digit_map_agrees=digit_equal,panels=results,seconds=perf_counter()-t);Path(out).write_text(json.dumps(O,indent=2));print('complete',digit_equal,O['seconds'],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
