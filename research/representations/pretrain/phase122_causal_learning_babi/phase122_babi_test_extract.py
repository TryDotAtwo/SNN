"""Evaluator-only test extraction AFTER source model freeze.
Models receive prompt/story skeleton only, never answer or task label.
"""
from pathlib import Path
import hashlib,json,re,tarfile,time
from babi_raw_source import stories,interleave
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 t=time.monotonic();f=json.load(open('phase122_babi_model_freeze.json'))
 for p,h in f['files'].items():assert sha(p)==h,p
 archive=f['archive'];assert sha(archive)==f['archive_sha']
 T=tarfile.open(archive,'r:gz');members={}
 for m in T.getmembers():
  z=re.search(r'(?:^|/)en/qa(\d+)_([^/]+)_test\.txt$',m.name)
  if m.isfile()and z:k=int(z[1]);assert k not in members;members[k]=m
 assert set(members)==set(range(1,21))
 streams={k:stories(T.extractfile(m).read().splitlines(),k)for k,m in members.items()};prompts=[];gold=[];seq=[];i=0;per={k:0 for k in members}
 for j,S in enumerate(interleave(streams)):
  turns=[];q=0
  for turn in S.turns:
   if turn.answer is None:turns.append({'raw_hex':turn.raw.hex()});continue
   F=S.frames[q];q+=1;assert F.answer==turn.answer and F.prompt.endswith(turn.raw)
   prompts.append({'id':i,'prompt_hex':F.prompt.hex()});gold.append({'id':i,'task':S.task,'answer_hex':F.answer.hex()});turns.append({'raw_hex':turn.raw.hex(),'query_id':i});per[S.task]+=1;i+=1
  assert q==len(S.frames);seq.append({'story_id':j,'turns':turns})
 assert all(n==1000 for n in per.values()),per
 for name,data in [('prompts',prompts),('sequential',seq),('gold_evaluator_only',gold)]:
  p=Path('phase122_babi_test_'+name+'.jsonl');assert not p.exists();p.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n'for x in data))
 # Deterministic concatenated prompt bytes equivalent to the JSONL input,
 # for byte-native predictors. No answer data in this representation.
 raw=bytearray();off=[0]
 for q in prompts:raw.extend(bytes.fromhex(q['prompt_hex']));off.append(len(raw))
 pp=Path('phase122_babi_test_prompts.raw');pp.write_bytes(raw)
 mm={'scope':'prompt-only equivalent representation, opaque sequential query IDs','offsets':off,'bytes':len(raw),'docs':len(prompts),'sha':sha(pp)}
 Path('phase122_babi_test_prompts_meta.json').write_text(json.dumps(mm,separators=(',',':')))
 out={'scope':'heldout extracted after source model freeze; prompt-only and sequential skeleton have no task labels/answers, gold separately evaluator only','model_freeze_sha':sha('phase122_babi_model_freeze.json'),'questions':len(prompts),'stories':len(seq),'per_task_questions':per,'files':{name:sha('phase122_babi_test_'+name+'.jsonl')for name in ('prompts','sequential','gold_evaluator_only')},'native_files':{str(pp):sha(pp),'phase122_babi_test_prompts_meta.json':sha('phase122_babi_test_prompts_meta.json')},'seconds':time.monotonic()-t}
 Path('phase122_babi_test_meta.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='per_task_questions'})
if __name__=='__main__':main()
