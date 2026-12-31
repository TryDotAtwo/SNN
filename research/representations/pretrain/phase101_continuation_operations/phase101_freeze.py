"""Freeze prospective complete-story second validation comparison, before network access."""
from pathlib import Path
import json,hashlib,sys,time
from phase96_tinystories_fetch import REV
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(ncl1,ncl2):
 prior=json.load(open('phase96_tinystories_valid_meta.json'))
 source=json.load(open('phase96_tinystories_train_meta.json'))
 models={
  'FNG2':{'path':'phase96_smoothed_selected.bin','selection':'frozen before first official validation, source count/code calibration only'},
  'NCL1':{'path':ncl1,'selection':'source-only exact paid gain vs FNG2 whole code fee, bank from source FNG contexts'},
  'NCL2':{'path':ncl2,'selection':'source-only exact paid gain vs FNG2 whole code fee, direct effective boost independent shadow duration'},
  'MKN1':{'path':'phase99_mkn_true_selected.bin','selection':'genuine selected-context continuation-count MKN, earlier complete source stories and frozen tail raw loss, actual full refit <=FNG cap'},
  'WB1':{'path':'phase99_mkn_selected.bin','selection':'strongest source-tail candidate across dual/compact/raw and MKN/ABS/WB actual cap, all-raw WB selected'},
  'Transformer1':{'path':'phase96_transformer_selected.bin','selection':'one complete source pass actual fp16 checkpoint frozen before earlier official validation'},
  'Transformer2':{'path':'phase99_transformer_2pass.bin','selection':'second complete source pass actual fp16 checkpoint, no official validation tuning'}
 }
 for x in models.values():x.update(bytes=Path(x['path']).stat().st_size,sha=sha(x['path']))
 paths=[x['path'] for x in models.values()]+['phase101_tinystories_next_fetch.py','phase101_validate_models.py','phase101_freeze.py','phase96_tiny_transformer.py','phase96_tinystories_fetch.py','phase100_neutral_lift.py','phase100_neutral_lift_native.cpp','libneutral_lift_native.so','frozen_context_native.py','frozen_context_native.cpp','libfrozen_context_native.so','mkn_native.cpp','mkn_native.py','libmkn_native.so']
 obj={'scope':'Prospective disjoint official validation. No validation result informs any frozen model. Entire existing prior retrieved prefix skipped, start after first delimiter wholly at/after skipped offset, complete new bodies only, original bytes, reset history. Identical new raw bytes and source set, actual physical code and training cost not strictly equal. Report all models, no claim global architecture optimum or 70B scale. Dataset corpus/model checkpoints not published; code and aggregates only.','revision':REV,'skip_retrieved_prefix_bytes':prior['retrieved_prefix_bytes'],'limit':248996,'source_sha':source['sha'],'source_bytes':source['bytes'],'models':models,'files':{p:sha(p)for p in paths},'frozen_unix':time.time()}
 p=Path('phase101_validation_freeze.json');assert not p.exists() and not Path('phase101_tinystories_valid.raw').exists();p.write_text(json.dumps(obj,indent=2));print('freeze',sha(p),obj['skip_retrieved_prefix_bytes'],{k:v['bytes']for k,v in models.items()})
if __name__=='__main__':run(*sys.argv[1:])
