"""Acquire only independently generated raw input pairs under the frozen
pre-registered protocol. Official generator outputs are filtered to
question/query, then transient generator JSON removed. Never use answer
or proof fields. Training overlap and duplicate rule fixed prospectively.
"""
from pathlib import Path
from recovered_source_base import fields
from hashlib import sha256
import subprocess,sys,json,base64

def main(prereg,out):
 P=json.loads(Path(prereg).read_text());assert not P['test_generator_started'];root=Path('prontoqa_src');ar=P['argv'];A=[];H={};raw=0;n=0;seen=set(fields());prior=set(seen);dup=0;overlap=0;V=[]
 for hop in P['hop_cli']:
  seed=P['seeds'][str(hop)];f=root/f'{hop}hop_random_seed{seed}.json';assert not f.exists();cmd=[sys.executable,'run_experiment.py',*ar,'--min-hops',str(hop),'--max-hops',str(hop),'--seed',str(seed)];
  with open('/tmp/phase397_generator_'+str(hop)+'.log','wb')as log:subprocess.run(cmd,cwd=root,stdout=log,stderr=log,check=True)
  z=f.read_bytes();H[hop]=sha256(z).hexdigest();J=json.loads(z);Q=[]
  for k,v in sorted(J.items(),key=lambda a:int(a[0].removeprefix('example'))):
   r=v['test_example'];Q.append((hop,int(k.removeprefix('example')),r['question'].encode(),r['query'].encode()))
  assert len(Q)==500;A.append(Q);del J,z;f.unlink()
 for row in zip(*A,strict=True):
  for h,k,a,b in row:
   q=(a,b);n+=1
   if q in prior:overlap+=1;continue
   if q in seen:dup+=1;continue
   seen.add(q);raw+=len(a)+len(b);V.append(dict(id=f'h{h}:{k}',source=base64.b64encode(a).decode(),query=base64.b64encode(b).decode()))
 # No extra candidates when exclusions shrink size. Exact selected IDs
 # determined only by predeclared duplicate check, not outcome.
 z=''.join(json.dumps(r)+'\n'for r in V).encode();Path(out).write_bytes(z);R=dict(scope='new input-only independent source pairs, no answer/proof access or prior heldout',generator_commit=P['generator_commit'],seed_tag=P['seed_tag'],candidate_pairs=n,retained_pairs=len(V),exact_train_overlap=overlap,within_new_duplicates=dup,raw_bytes=raw,input_sha256=sha256(z).hexdigest(),generator_output_sha256=H);Path(out+'.meta.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(*sys.argv[1:])
