"""Source model freeze; no test archives opened here."""
from pathlib import Path
import json,hashlib,time,argparse,ast
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',action='append',required=True,help='name,cp,report,predictor');p.add_argument('--receipt',action='append',default=[],help='source-only source receipt for non-admitted duplicate/resource arm');a=p.parse_args()
 m=json.load(open('phase122_babi_train_meta.json'));assert sha('phase122_babi_train.raw')==m['sha']
 archive='phase122_babi_archive_evaluator_only.tar.gz';assert sha(archive)==m['archive_sha']
 assert not list(Path('.').glob('phase122_babi_test_*.jsonl')) and not list(Path('.').glob('phase122_babi_test_*.raw')) and not list(Path('.').glob('phase122_babi_test_*meta.json'))
 paths=['phase122_babi_protocol.md','phase122_babi_train_meta.json','phase122_babi_acquire.py','babi_raw_source.py','phase122_babi_train_frozen.py','phase122_babi_calibrate.py','phase122_babi_training_result.json','phase122_babi_calibration_result.json','phase122_babi_base_receipt.json','phase122_babi_base_ledger.py','phase122_babi_base_ledger_summary.json','phase122_babi_freeze.py','phase122_babi_test_extract.py','phase122_babi_prediction_freeze.py','phase122_babi_evaluate.py','phase122_babi_run_frozen.py']
 paths.extend(a.receipt)
 arms={};seen_cp=set()
 for v in a.arm:
  k,cp,r,pred=v.split(',',3);assert k not in arms
  R=json.load(open(r));h=sha(cp);n=Path(cp).stat().st_size
  # Source report CP hash and actual size must bind actual final arm.
  assert R.get('cp_sha',R.get('base_sha',R.get('sha')))==h,(k,'CP report binding')
  assert h not in seen_cp,(k,'duplicate byte-identical CP; preserve source receipt without redundant evaluation');seen_cp.add(h)
  z=R.get('cp_bytes',R.get('base_bytes',R.get('physical_code_bytes')));assert z==n,(k,'CP size')
  Q=R.get('source',{});assert R.get('source_sha',Q.get('sha',Q.get('source_sha')))==m['sha'],(k,'actual source binding')
  arms[k]={'cp':cp,'bytes':n,'sha':h,'report':r,'predictor':pred};paths.extend((cp,r,pred))
  assert k in ('fng','kwr','kcp','arq','mnq','kel','krl'),k
  if k=='kel':paths.extend(('keyed_observed_acquire.py','keyed_observed_chart.py','keyed_observed_effect.py'))
  if k=='krl':paths.extend(('relational_raw_cli.py','relational_raw_program.py','relational_memory_algebra.py'))
 # Include actual runtime local source closure and explicitly relevant fit sources.
 for q in ['causal_keyed_writer.py','causal_keyed_writer_v2.py','causal_composed_reader.py','babi_analog_retrieval.py','babi_analog_retrieval_initial.py','babi_memn2n.py','phase122_babi_fng_predict.py','phase122_babi_keyed_predict.py','frozen_context_native.py','libfrozen_context_native.so']:
  if Path(q).exists():paths.append(q)
 done=set();queue=[q for q in paths if q.endswith('.py')]
 while queue:
  q=queue.pop()
  if q in done:continue
  done.add(q)
  for node in ast.walk(ast.parse(Path(q).read_text())):
   mods=([x.name for x in node.names]if isinstance(node,ast.Import)else [node.module]if isinstance(node,ast.ImportFrom)and node.module else [])
   for mod in mods:
    loc=mod.split('.')[0]+'.py'
    if Path(loc).is_file()and loc not in done:queue.append(loc);paths.append(loc)
 runs={}
 for k,v in arms.items():
  for mode in ('fresh','free_sequential'):
   q='phase122_babi_test_'+('prompts' if mode=='fresh' else 'sequential')+'.jsonl'
   name=k+'_'+mode;dest='phase122_babi_pred_'+name+'.jsonl'
   cmd=['python',v['predictor']]+(['predict'] if k in ('arq','mnq') else [])
   cmd+=['--cp',v['cp'],'--prompts',q,'--out',dest,'--mode',mode,'--horizon',str(m['source_answer_horizon']),'--seconds','1200']
   if k in ('kwr','kcp','kel','krl'):cmd+=['--kind',k]
   if k=='mnq':cmd+=['--threads','2']
   runs[name]={'arm':k,'mode':mode,'input':q,'out':dest,'cmd':cmd,'seconds':1200,'threads':2 if k=='mnq' else 1,'as_bytes':4175609856}
 out={'runs':runs,'scope':'all source-only models and exact prompt evaluation frozen before test member bodies opened','source_sha':m['sha'],'source_bytes':m['bytes'],'source_docs':m['docs'],'source_questions':m['source_questions'],'archive':archive,'archive_sha':m['archive_sha'],'horizon':m['source_answer_horizon'],'modes':['fresh','free_sequential'],'models':arms,'files':{q:sha(q)for q in paths},'frozen_unix':time.time()}
 dest=Path('phase122_babi_model_freeze.json');assert not dest.exists();dest.write_text(json.dumps(out,indent=2));print({'freeze_sha':sha(dest),'arms':{k:v['bytes']for k,v in arms.items()},'horizon':out['horizon']})
if __name__=='__main__':main()
