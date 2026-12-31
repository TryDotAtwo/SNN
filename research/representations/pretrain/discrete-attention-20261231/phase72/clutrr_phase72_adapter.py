"""Evaluator-only prompt-group split from pinned documented CLUTRR TRAIN.
Do not import into learner. Prior TEST story/query hashed solely exclusion;
its target/graph columns are never read by this adapter.
"""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import csv,json,sys
DOMAIN=b'astra-natural-edge-scale-prospective-20261231-v1/'
TRAIN='clutrr_train_only.csv';OLD='clutrr_phase68_test_only.csv';FIT='clutrr_phase68_fit.raw';HOLD='clutrr_phase72_holdout_ids.json'
def h(x):return sha256(x).hexdigest()
def pid(a,b):return h(len(a).to_bytes(8,'little')+a+b)
def rawid(a,b,c):return a+b'\n'+b+b'\n'+c+b'\n\n'
def old_ids():
 with open(OLD,newline='',encoding='utf-8-sig')as f:return {pid(x['story'].encode(),x['query'].encode())for x in csv.DictReader(f)}
def fit_ids():
 U=set()
 for z in Path(FIT).read_bytes().split(b'\n\n'):
  if z:a,b,c=z.split(b'\n');U.add(pid(a,b))
 return U
def groups():
 G=defaultdict(list);seen=set();invalid=du=0
 with open(TRAIN,newline='',encoding='utf-8-sig')as f:
  for x in csv.DictReader(f):
   a,b,c=(x[k].encode()for k in ('story','query','target_text'))
   if not all((a,b,c))or any(b'\n'in z for z in (a,b,c)):invalid+=1;continue
   r=rawid(a,b,c);z=h(r)
   if z in seen:du+=1;continue
   seen.add(z);G[pid(a,b)].append(r)
 return G,invalid,du

def fit():
 assert not Path(HOLD).exists();G,inv,du=groups();old=old_ids();prior=fit_ids();pool=sorted(set(G)-old-prior,key=lambda x:h(DOMAIN+bytes.fromhex(x)));assert len(pool)>=1000;hold=set(pool[:1000]);Z=sorted(hold);Path(HOLD).write_text(json.dumps(Z));U=bytearray();N=0;train_groups=0
 # deterministic original source group insertion order; no label ranking.
 for k,V in G.items():
  if k in hold or k in old:continue
  train_groups+=1
  for r in V:U+=r;N+=1
 Path('clutrr_phase72_fit.raw').write_bytes(U);J=dict(scope='evaluator-only predetermined unused TRAIN prompt-group holdout; old TEST prompt hashes exclusion only, no labels exposed',source_csv_sha=h(Path(TRAIN).read_bytes()),records=N,raw_bytes=len(U),raw_sha=h(U),train_prompt_groups=train_groups,eligible_unused_prompt_groups=len(pool),reserved_prompt_groups=len(hold),prior_fit_prompt_groups=len(prior),prior_fit_prompt_groups_excluded_old_test=len(prior&old),overlap_old_test_groups=len(set(G)&old),invalid_framing=inv,duplicate_raw_records=du,holdout_ID_sha=h(Path(HOLD).read_bytes()),test_not_materialized=True,source='documented official CLUTRR gen_train23_test2to10/train.csv')
 Path('clutrr_phase72_fit_meta.json').write_text(json.dumps(J,indent=2));print(J)
def holdout(manifest):
 assert not Path('clutrr_phase72_holdout.raw').exists();M=json.load(open(manifest));assert M['test_not_generated'] and M['holdout_ID_sha']==h(Path(HOLD).read_bytes()) and M['source_csv_sha']==h(Path(TRAIN).read_bytes()) and M['fit_raw_sha']==h(Path('clutrr_phase72_fit.raw').read_bytes());
 for p,s in M['source_sha'].items():assert h(Path(p).read_bytes())==s
 G,_,_=groups();H=set(json.load(open(HOLD)));U=bytearray();N=0
 for k,V in G.items():
  if k not in H:continue
  for r in V:U+=r;N+=1
 Path('clutrr_phase72_holdout.raw').write_bytes(U);J=dict(scope='new unused official TRAIN holdout; not official TEST; same fixed prompt groups',prompt_groups=len(H),records=N,raw_sha=h(U),raw_bytes=len(U));Path('clutrr_phase72_holdout_meta.json').write_text(json.dumps(J,indent=2));print(J)
if __name__=='__main__':
 if sys.argv[1]=='fit':fit()
 else:assert sys.argv[1]=='holdout';holdout(sys.argv[2])
