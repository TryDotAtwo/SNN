"""Freeze third disjoint panel, including causal dynamic provider and joint static/effect-free program."""
from pathlib import Path
import hashlib,json,time,sys
from phase96_tinystories_fetch import REV
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(dpr,dpc):
 prior=json.load(open('phase101_tinystories_valid_meta.json'));source=json.load(open('phase96_tinystories_train_meta.json'))
 models={
  'FNG2':{'path':'phase96_smoothed_selected.bin','selection':'original source frozen context law'},
  'NCL2':{'path':'phase100_effective_em_offer.bin','selection':'source-only actual paid Q refinement; excluded from earlier phase101 freeze'},
  'DPR1':{'path':dpr,'selection':'source-only actual paid causal prior-observed provider and true posterior Q'},
  'DPC1':{'path':dpc,'selection':'source-only proper joint static Q and dynamic provider all-source actual paid score'},
  'MKN1':{'path':'phase99_mkn_true_selected.bin','selection':'same previously frozen genuine selected-cont MKN'},
  'WB1':{'path':'phase99_mkn_selected.bin','selection':'same previously frozen strongest actual WB under code cap'},
  'Transformer2':{'path':'phase99_transformer_2pass.bin','selection':'same actual two-pass source fp16 model'}
 }
 for r in models.values():r.update(bytes=Path(r['path']).stat().st_size,sha=sha(r['path']))
 paths=[r['path']for r in models.values()]+['phase104_freeze.py','phase104_tinystories_next_fetch.py','phase104_validate_models.py','phase96_tinystories_fetch.py','phase96_tiny_transformer.py','phase100_neutral_lift.py','phase100_neutral_lift_native.cpp','libneutral_lift_native.so','phase102_causal_provider.py','phase102_causal_provider.cpp','libdynamic_provider.so','phase103_joint_provider.py','phase103_joint_provider.cpp','libjoint_provider.so','mkn_native.py','libmkn_native.so','frozen_context_native.py','libfrozen_context_native.so']
 obj={'scope':'Third prospective complete-story official validation after all earlier retrieved prefix bytes, all frozen actual source-selected model arms. No previous validation labels for selection/refit. Raw loss and actual whole checkpoint fee separate; no 70B or reasoning claim; same source and near code but not exact compute matching. No raw/CP redistribution.','revision':REV,'skip_retrieved_prefix_bytes':prior['retrieved_prefix_bytes'],'limit':248996,'source_sha':source['sha'],'source_bytes':source['bytes'],'models':models,'files':{p:sha(p)for p in paths},'frozen_unix':time.time()}
 p=Path('phase104_validation_freeze.json');assert not p.exists()and not Path('phase104_tinystories_valid.raw').exists();p.write_text(json.dumps(obj,indent=2));print('freeze',sha(p),obj['skip_retrieved_prefix_bytes'],{k:r['bytes']for k,r in models.items()})
if __name__=='__main__':run(*sys.argv[1:])
