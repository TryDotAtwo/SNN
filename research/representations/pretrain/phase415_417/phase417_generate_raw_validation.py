"""New frozen raw-field evaluation source acquisition; same actual public
generator distribution, response strings ordinary observed evaluation
bytes only. Exact causal-prefix dedup against fresh TRAIN and within new
set. No prior frozen set accessed, no replacement or target screening.
"""
from pathlib import Path
from phase402_raw_observer_panel import fields
import json,base64,hashlib,subprocess,sys

def main(spec,out):
 p=json.loads(Path(spec).read_text());root=Path('prontoqa_src');A=[];H={};prior={f[:-1]for f in fields()};seen=set(prior);R=[];raw=dup=overlap=n=0
 for h in p['hop_cli']:
  seed=p['seeds'][str(h)];f=root/f'{h}hop_random_seed{seed}.json';assert not f.exists();cmd=[sys.executable,'run_experiment.py',*p['argv'],'--min-hops',str(h),'--max-hops',str(h),'--seed',str(seed)];
  with open('/tmp/phase417_generator_'+str(h)+'.log','wb')as log:subprocess.run(cmd,cwd=root,stdout=log,stderr=log,check=True)
  z=f.read_bytes();H[h]=hashlib.sha256(z).hexdigest();D=json.loads(z);Q=[]
  for k,v in sorted(D.items(),key=lambda a:int(a[0].removeprefix('example'))):
   a=tuple(v['test_example'][k].encode()for k in ('question','query','answer'));Q.append((h,a))
  assert len(Q)==500;A.append(Q);del D,z;f.unlink()
 for row in zip(*A,strict=True):
  for h,a in row:
   n+=1;k=a[:-1]
   if k in prior:overlap+=1;continue
   if k in seen:dup+=1;continue
   seen.add(k);raw+=sum(map(len,a));R.append(dict(fields=[base64.b64encode(w).decode()for w in a]))
 z=''.join(json.dumps(q)+'\n'for q in R).encode();Path(out).write_bytes(z);D=dict(scope='new frozen validation raw fields only, no target-based selection, no prior frozen suite access',candidate_frames=n,retained=len(R),exact_train_prefix_overlap=overlap,within_new_prefix_duplicates=dup,raw_bytes=raw,input_sha256=hashlib.sha256(z).hexdigest(),generator_output_sha256=H);Path(out+'.meta.json').write_text(json.dumps(D,indent=2));print(json.dumps(D))
if __name__=='__main__':main(*sys.argv[1:])
