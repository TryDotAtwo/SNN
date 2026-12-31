"""Second freeze: model freeze verified, predict from heldout names only,
then freeze actual predictions before any gold form evaluation."""
from pathlib import Path
import argparse,json,hashlib,time
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--model-freeze',required=True);p.add_argument('--pred',action='append',required=True);p.add_argument('--out',default='phase121_morph_prediction_freeze.json');a=p.parse_args()
 m=json.load(open(a.model_freeze))
 for q,h in m['files'].items():assert sha(q)==h,q
 assert sha(m['heldout_lemmas'])==m['heldout_lemmas_sha'] and sha(m['vocab'])==m['vocab_sha']
 predictions={}
 for v in a.pred:
  k,q=v.split('=',1);assert k in m['models'] and k not in predictions;predictions[k]=q
 assert set(predictions)==set(m['models'])
 # Gold hash already fixed prospectively by evaluator extraction; only hash
 # verified here, no forms decoded by predictor.
 assert sha(m['gold'])==m['gold_sha']
 files={**m['files'],m['heldout_lemmas']:m['heldout_lemmas_sha'],m['vocab']:m['vocab_sha'],m['gold']:m['gold_sha'],**{q:sha(q)for q in predictions.values()}}
 out={'scope':'predictions frozen before gold-form evaluation','model_freeze':a.model_freeze,'model_freeze_sha':sha(a.model_freeze),'heldout_lemmas':m['heldout_lemmas'],'gold':m['gold'],'vocab':m['vocab'],'predictions':predictions,'files':files,'frozen_unix':time.time()}
 d=Path(a.out);assert not d.exists();d.write_text(json.dumps(out,indent=2));print('prediction freeze',sha(d))
if __name__=='__main__':main()
