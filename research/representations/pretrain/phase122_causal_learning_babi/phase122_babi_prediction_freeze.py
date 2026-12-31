"""Freeze all actual predictions before evaluator gold labels are decoded."""
from pathlib import Path
import json,hashlib,time,argparse
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--pred',action='append',required=True);a=p.parse_args();model='phase122_babi_model_freeze.json';m=json.load(open(model));t=json.load(open('phase122_babi_test_meta.json'));assert t['model_freeze_sha']==sha(model)
 for q,h in m['files'].items():assert sha(q)==h,q
 files={**m['files'],model:sha(model),'phase122_babi_test_meta.json':sha('phase122_babi_test_meta.json')}
 for k,h in t['files'].items():
  q='phase122_babi_test_'+k+'.jsonl';assert sha(q)==h;files[q]=h
 for q,h in t.get('native_files',{}).items():assert sha(q)==h;files[q]=h
 predictions={}
 for v in a.pred:
  k,q=v.split('=',1);assert k not in predictions and k in m['runs'];run=m['runs'][k];assert q==run['out']
  receipt=q+'.run.json';r=json.load(open(receipt));arm=m['models'][run['arm']]
  assert r['model_freeze_sha']==sha(model) and r['cp_sha']==arm['sha'] and r['input_sha']==sha(run['input']) and r['prediction_sha']==sha(q)
  assert r['run']==run
  predictions[k]=q;files[q]=sha(q);files[receipt]=sha(receipt)
 # Every frozen arm's primary prediction is required (explicit missing/refusal rows permitted).
 assert set(predictions)==set(m['runs'])
 out={'scope':'actual all frozen primary and supplied genuine sequential predictions; evaluator gold decoded only subsequently','model_freeze_sha':sha(model),'gold':'phase122_babi_test_gold_evaluator_only.jsonl','predictions':predictions,'files':files,'frozen_unix':time.time()}
 d=Path('phase122_babi_prediction_freeze.json');assert not d.exists();d.write_text(json.dumps(out,indent=2));print('prediction freeze',sha(d))
if __name__=='__main__':main()
