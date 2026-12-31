"""Evaluator-only fresh official CLUTRR generator adapter. Built-in
synthetic templates (official AMT placeholder URL returned 404); no prior
corpus or model input, no hidden graph fields returned. Separate source
compatibility seed control is excluded from future prospective test.
"""
from pathlib import Path
from hashlib import sha256
import json,random,sys,os
import numpy as np
import yaml
# Compatibility of pinned simple YAML stores under current PyYAML.
_orig_load=yaml.load
yaml.load=lambda stream,Loader=None:_orig_load(stream,Loader or yaml.SafeLoader)
from clutrr.args import get_args
from clutrr.store.store import Store
from clutrr.generator import generate_rows
DOMAIN=b'astra-phase73-clutrr-fresh-official-default-v1/'
def seed(domain):
 s=int.from_bytes(sha256(DOMAIN+domain.encode()).digest(),'big');random.seed(s);np.random.seed(s%2**32)
def make(domain,k,n):
 seed(domain);dummy=Path('clutrr_phase73_unused_templates.json').resolve();dummy.write_text('{}');a=get_args('--train_tasks 1.2 --test_tasks 1.2');a.num_rows=n;a.relation_length=k;a.data_type='train';a.noise_support=a.noise_irrelevant=a.noise_disconnected=a.noise_attributes=False;a.memory=0;a.template_split=False;a.template_file=str(dummy)[:-5];a.use_mturk_template=False;a.combination_length=1;a.equal=False;a.holdout=False;a.unique_test_pattern=False;C,R,_,_,_=generate_rows(a,Store(a),'task_1.'+str(k),split=.8,prev_patterns={});out=[]
 for row in R:
  r=dict(zip(C,row));w=str(r['story']).encode();q=str(r['query']).encode();y=str(r['target']).encode();
  if not all((w,q,y))or any(b'\n'in x for x in (w,q,y)):continue
  out.append((w,q,y))
 return out
if __name__=='__main__':
 assert sys.argv[1]=='source_control';R=make('source-compatibility-only',2,1);assert R;H=[sha256(len(w).to_bytes(8,'little')+w+q).hexdigest()for w,q,y in R];J=dict(scope='source generator compatibility only, no model scoring; exclude IDs from future test',records=len(R),prompt_ids=H,official_commit='d045fae289d3746503677ceed7631c999202501e',template_policy='official built-in synthetic; AMT URL404');Path('clutrr_phase73_generator_control.json').write_text(json.dumps(J,indent=2));print('generator source control',len(R),flush=True)
