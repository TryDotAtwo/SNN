"""Actual closed TRAIN input parity, portable checkpoint continuation. No test/answer extraction."""
import json,base64,sys,time,resource,random,hashlib
from pathlib import Path
from fractions import Fraction as F
from causal_query_library_online import QueryLibraryReader,reframe,restore,STOP
from jmr_online import Limits,categorical
from phase234_query_library import decode
from phase194_joint_local import read_jml,read_local
from jml_field_mass import field_masses
from causal_join_emitter import View
from joint_latent_parse import Limits as PL
def budget():return Limits(512*1024**2,2**22,sys.maxsize,float(sys.argv[1]))
t=time.perf_counter();cp=Path('phase234_causal_query_library.private.bin').read_bytes();saved=Path('phase201_structured_trained_joint.private.bin').read_bytes()
X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open('prontoqa_train_inputs.jsonl')))
s,q=X[0];L=budget();R=QueryLibraryReader(cp,L);old,bank,G,D,w=decode(cp);jml,_=read_local(old);pp,g,M=read_jml(jml)
lo,hi=next(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)))[2]
c=w[0];d=F(0)
with View(G,bank,((0,s),),1,PL(sys.maxsize,4000000,float(sys.argv[1])),cache_cells=4000000)as V:
 for r,v in zip(D,w[1:]):
  n,h,_=r.counts(V,q)
  if n:d+=v*F(h,n)
  else:c+=v
for y in (*s,STOP):R.observe(y)
assert sum(R.law())==1
p=F(1)
for y in (*q,STOP):
 a=R.probability(y);b=R.observe(y);assert a==b;p=L.mul(p,b)
assert R.phase==0 and (c*lo+d)/sum(w)<=p<=(c*hi+d)/sum(w)
print('initial actual TRAIN query parity',flush=True)
new=reframe(cp,saved);L2=budget();A,S,_,orig=restore(new,L2);assert orig==saved and S.frames==1000
Path('phase261_query_trained.private.bin').write_bytes(new)
# Fixed seed derived from actual frozen initial CP, no retry or seed selection.
rng=random.Random(int.from_bytes(hashlib.sha256(cp).digest(),"little"));start=time.perf_counter();generated=0;generation_stop=False;generation_refusal=None
try:
 for y in (*s,STOP):A.observe(y)
 while A.phase==1:
  Q=A.law();y=categorical(enumerate(Q),L2,rng.getrandbits);assert A.observe(y)==Q[y]
  if y==STOP:generation_stop=True;break
  generated+=1
except Exception as ex:generation_refusal=type(ex).__name__+": "+str(ex)
out=dict(scope='actual initial TRAIN input parity against independently computed field interval; actual portable trained SOURCE/QUERY boundary; no independent answer or throughput claim',initial_cp_bytes=len(cp),old_initial_cp_bytes=len(old),old_checkpoint_bytes=len(saved),checkpoint_bytes=len(new),prior_frames=S.frames,generated_query_bytes=generated,generation_stop=generation_stop,generation_refusal=generation_refusal,generation_seconds=time.perf_counter()-start,continuation_limits=L2.receipt(),initial_first_query_parity=True,restored_exact_old_snapshot=True,trie_routes=R.trie_routes,direct_routes=R.direct_routes,initial_limits=L.receipt(),seconds=time.perf_counter()-t)
Path('phase261_query_online_checkpoint.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
