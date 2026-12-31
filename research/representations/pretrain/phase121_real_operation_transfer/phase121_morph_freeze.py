"""Freeze source CPs and evaluator before heldout lemma access."""
from pathlib import Path
import argparse,json,hashlib,time,ast
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',action='append',required=True,help='name,cp,source-report,predictor');p.add_argument('--out',default='phase121_morph_model_freeze.json');a=p.parse_args()
 m=json.load(open('phase121_morph_full_meta.json'));old=json.load(open('phase121_morph_meta.json'))
 assert m['source_lemma_sha']==old['train_lemma_sha'] and m['heldout_lemma_sha']==old['heldout_lemma_sha'] and m['gold_sha']==old['gold_sha']
 assert sha('phase121_morph_full_tokens.txt')==m['token_sha'] and sha('phase121_morph_full_vocab.tsv')==m['vocab_sha'] and sha('phase121_morph_train_lemmas.txt')==m['source_lemma_sha']
 arms={}
 paths=['phase121_morph_protocol.md','phase121_morph_meta.json','phase121_morph_full_meta.json','phase121_morph_acquire.py','phase121_morph_expand.py','phase121_morph_evaluate.py','phase121_morph_freeze.py','phase121_morph_predict_freeze.py','morphology_raw_prequential.py','lemma_capture_candidates.py','capture_rewrite.py','reward_transducer_search.py','edit_tree_candidates.py']
 for arm in a.arm:
  k,cp,r,pred=arm.split(',',3);assert k not in arms and Path(cp).exists()and Path(r).exists()
  report=json.load(open(r));assert report['source_sha']==m['token_sha'] and report['lemma_sha']==m['source_lemma_sha'],k
  assert report['cp_bytes']==Path(cp).stat().st_size and report['cp_sha']==sha(cp),k
  arms[k]={'cp':cp,'bytes':Path(cp).stat().st_size,'sha':sha(cp),'source_report':r,'predictor':pred};paths.extend((cp,r,pred))
 # Source training and prediction implementation closure supplied by caller;
 # optional join/conventional sources added only if they exist and used.
 for q in ('lemma_middle_join.py','morphology_raw_prequential_join.py','morphology_threshold_baseline.py','anchored_lexical_operations.py','anchored_lexical_fresh.py','anchor_prior_preflight.py','phase121_anchor_preflight.json'):
  if Path(q).exists():paths.append(q)
 # Conservative recursive local static AST import closure; no imports or data read.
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
 out={'scope':'source-only model freeze, heldout lemma names/form labels not used in candidate acquisition; source partial statuses explicit','source_meta':'phase121_morph_full_meta.json','source_tokens_sha':m['token_sha'],'source_lemmas_sha':m['source_lemma_sha'],'heldout_lemmas':'phase121_morph_heldout_lemmas.txt','heldout_lemmas_sha':m['heldout_lemma_sha'],'gold':'phase121_morph_gold_evaluator_only.tsv','gold_sha':m['gold_sha'],'vocab':'phase121_morph_full_vocab.tsv','vocab_sha':m['vocab_sha'],'models':arms,'files':{q:sha(q)for q in paths},'frozen_unix':time.time()}
 dest=Path(a.out);assert not dest.exists();dest.write_text(json.dumps(out,indent=2));print({'freeze_sha':sha(dest),'arms':{k:v['bytes']for k,v in arms.items()}})
if __name__=='__main__':main()
