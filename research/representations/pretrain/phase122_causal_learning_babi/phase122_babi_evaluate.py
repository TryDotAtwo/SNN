"""Exact answer evaluation after model and predictions frozen; no model imports."""
from pathlib import Path
import json,hashlib,argparse
from collections import Counter,defaultdict
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ambiguity_audit(G):
 # Evaluator only, after model and prediction freeze: never exposes rows.
 model=json.load(open('phase122_babi_model_freeze.json'));H=model['horizon'];meta=json.load(open('phase122_babi_train_meta.json'));raw=Path('phase122_babi_train.raw').read_bytes()
 assert sha('phase122_babi_train.raw')==model['source_sha']==meta['sha']
 source=defaultdict(Counter)
 for lo,hi in zip(meta['offsets'],meta['offsets'][1:]):
  facts=[]
  for line in raw[lo:hi][:-1].split(b'\n'):
   if b'\t' in line:
    q,a=line.split(b'\t',1);source[b''.join(facts)+q+b'\t'][a+b'\n']+=1
   else:facts.append(line+b'\n')
 assert sum(sum(C.values())for C in source.values())==model['source_questions']
 target=defaultdict(list)
 for r in map(json.loads,Path('phase122_babi_test_prompts.jsonl').read_text().splitlines()):
  g=G[r['id']];target[bytes.fromhex(r['prompt_hex'])].append((g['task'],bytes.fromhex(g['answer_hex'])))
 assert sum(map(len,target.values()))==len(G)
 duplicate_groups=0;duplicate_rows=0;ambiguous_groups=0;ambiguous_rows=0;within=0;cross=0;ceiling=0;horizon_ceiling=0;horizon_exceeded=0;overlap_rows=0;overlap_same_label=0;overlap_conflicting_source=0
 for p,A in target.items():
  C=Counter(a for _,a in A);T=defaultdict(set)
  for t,a in A:T[t].add(a)
  if len(A)>1:duplicate_groups+=1;duplicate_rows+=len(A)
  if len(C)>1:
   ambiguous_groups+=1;ambiguous_rows+=len(A);within+=any(len(x)>1 for x in T.values())
   cross+=any(any(a!=b for a in T[t] for b in T[u])for t in T for u in T if t<u)
  ceiling+=max(C.values());horizon_ceiling+=max((n for a,n in C.items()if len(a)<=H),default=0)
  horizon_exceeded+=sum(n for a,n in C.items()if len(a)>H)
  if p in source:
   overlap_rows+=len(A);overlap_same_label+=sum(n for a,n in C.items()if a in source[p]);overlap_conflicting_source+=sum(n for a,n in C.items()if any(b!=a for b in source[p]))
 return {'scope':'exact fresh facts-only prompt bytes; deterministic single-output ceiling, not sequential; all official rows retained; no raw or labels emitted','unique_source_prompts':len(source),'unique_test_prompts':len(target),'test_duplicate_groups':duplicate_groups,'test_rows_in_duplicate_groups':duplicate_rows,'test_duplicate_excess_rows':len(G)-len(target),'test_conflicting_groups':ambiguous_groups,'test_rows_in_conflicting_groups':ambiguous_rows,'within_task_conflicting_groups':within,'cross_task_conflicting_groups':cross,'fresh_deterministic_correct_ceiling':ceiling,'fresh_deterministic_horizon_correct_ceiling':horizon_ceiling,'gold_beyond_horizon':horizon_exceeded,'test_source_overlap_rows':overlap_rows,'test_source_exact_prompt_and_label_rows':overlap_same_label,'test_source_conflicting_label_rows':overlap_conflicting_source}
def main():
 p=argparse.ArgumentParser();p.add_argument('--freeze',required=True);p.add_argument('--out',required=True);a=p.parse_args();f=json.load(open(a.freeze))
 for q,h in f['files'].items():assert sha(q)==h,q
 G={x['id']:x for x in map(json.loads,Path(f['gold']).read_text().splitlines())};assert len(G)==20000
 results={}
 for name,p in f['predictions'].items():
  P={}
  for row in map(json.loads,Path(p).read_text().splitlines()):
   i=row['id'];assert i in G and i not in P;P[i]=row
  C={k:{'correct':0,'total':0,'refused_or_missing':0,'generated_bytes':0,'statuses':{}}for k in range(1,21)}
  for i,g in G.items():
   v=C[g['task']];v['total']+=1;r=P.get(i)
   status='missing' if r is None else r.get('status','ok');v['statuses'][status]=v['statuses'].get(status,0)+1
   b=bytes.fromhex(r.get('answer_hex',''))if r is not None else b'';v['generated_bytes']+=len(b)
   if status not in ('ok','complete'):v['refused_or_missing']+=1;continue
   v['correct']+=b.hex()==g['answer_hex']
  assert all(v['total']==1000 for v in C.values());correct=sum(v['correct']for v in C.values())
  results[name]={'correct':correct,'total':len(G),'exact_accuracy':correct/len(G),'mean_task_error':1-correct/len(G),'failed_tasks_error_gt_5pct':sum(v['correct']<950 for v in C.values()),'refused_or_missing':sum(v['refused_or_missing']for v in C.values()),'tasks':C}
 out={'scope':'all20 exact raw answer+LF, no target length, per-task denominators, missing/refused wrong; mode declared by prediction arm; not matched published runtime','prediction_freeze_sha':sha(a.freeze),'results':results,'evaluator_only_prompt_ambiguity':ambiguity_audit(G)}
 Path(a.out).write_text(json.dumps(out,indent=2));print({k:{x:v[x]for x in ['correct','total','exact_accuracy','failed_tasks_error_gt_5pct','refused_or_missing']}for k,v in results.items()})
if __name__=='__main__':main()
