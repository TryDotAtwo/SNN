"""Fresh TRAIN-only arbitrary ordered raw fields. Upstream public generator
question/query/answer strings are copied as opaque ordered UTF-8 fields;
no derivation, proof, semantic label, ontology metadata or task-specific
features are exposed to learner. No independent evaluation generated.
"""
from pathlib import Path
import subprocess,sys,json,base64,hashlib

def main(spec,out):
 p=json.loads(Path(spec).read_text());root=Path('prontoqa_src');A=[];meta={};seen=set();dups=0;raw=0;n=0;B=[]
 for h in p['hop_cli']:
  seed=p['seeds'][str(h)];f=root/f'{h}hop_random_seed{seed}.json';assert not f.exists();cmd=[sys.executable,'run_experiment.py',*p['argv'],'--min-hops',str(h),'--max-hops',str(h),'--seed',str(seed)];
  with open('/tmp/phase401_generator_'+str(h)+'.log','wb')as log:subprocess.run(cmd,cwd=root,stdout=log,stderr=log,check=True)
  z=f.read_bytes();meta[h]=hashlib.sha256(z).hexdigest();D=json.loads(z);Q=[]
  for k,v in sorted(D.items(),key=lambda a:int(a[0].removeprefix('example'))):
   r=v['test_example'];a=tuple(r[f].encode()for f in ('question','query','answer'));Q.append((h,int(k.removeprefix('example')),a))
  assert len(Q)==500;A.append(Q);del D,z;f.unlink()
 for row in zip(*A,strict=True):
  for h,i,a in row:
   n+=1
   # No target-dependent selection: duplicates based entirely on
   # causal prefix fields. Do not choose one based on response.
   if a[:-1] in seen:dups+=1;continue
   seen.add(a[:-1]);raw+=sum(map(len,a));B.append(dict(id=f'h{h}:{i}',fields=[base64.b64encode(w).decode()for w in a]))
 z=''.join(json.dumps(q)+'\n'for q in B).encode();Path(out).write_bytes(z);R=dict(scope='fresh TRAIN only arbitrary ordered raw strings, later response ordinary observed bytes; no proofs, no eval',frames=len(B),candidate_frames=n,prefix_duplicates_removed=dups,raw_bytes=raw,arity_histogram={str(len(B[0]['fields'])):len(B)}if B else{},input_sha256=hashlib.sha256(z).hexdigest(),generator_output_sha256=meta);Path(out+'.meta.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(*sys.argv[1:])
