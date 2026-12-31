from pathlib import Path
import hashlib,json,time
from phase96_tinystories_fetch import REV
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
 prior=json.load(open('phase108_tinystories_valid_meta.json'));source=json.load(open('phase96_tinystories_train_meta.json'));base=json.load(open('phase104_validation_freeze.json'))['models']
 models={k:base[k].copy()for k in ('FNG2','NCL2','DPR1','DPC1','MKN1','WB1','Transformer2')}
 models['DGR1']={'path':'phase109_root_direct_candidate.bin','selection':'source-only exact grouped dyadic-probability Jensen Q lower, primitive λ2/105, actual FIT full paid gain; no prior validation tuning'}
 for r in models.values():r.update(bytes=Path(r['path']).stat().st_size,sha=sha(r['path']))
 paths=[r['path']for r in models.values()]+['phase110_freeze.py','phase110_tinystories_next_fetch.py','phase110_validate_models.py','phase96_tinystories_fetch.py','phase96_tiny_transformer.py','phase100_neutral_lift.py','libneutral_lift_native.so','phase102_causal_provider.py','libdynamic_provider.so','phase103_joint_provider.py','libjoint_provider.so','phase109_direct_provider.cpp','phase109_direct_provider.py','libdirect_provider.so','mkn_native.py','libmkn_native.so','frozen_context_native.py','libfrozen_context_native.so']
 obj={'scope':'Fifth prospective independent complete-story official validation beyond entire previous retrieved prefix; direct+relative learned proper gate same causal program, source-only finite code proposal; all models frozen before retrieval; no 70B/semantic claim; bare code+data separate; no raw or CP publication','revision':REV,'skip_retrieved_prefix_bytes':prior['retrieved_prefix_bytes'],'limit':248996,'source_sha':source['sha'],'source_bytes':source['bytes'],'models':models,'files':{p:sha(p)for p in paths},'frozen_unix':time.time()}
 p=Path('phase110_validation_freeze.json');assert not p.exists()and not Path('phase110_tinystories_valid.raw').exists();p.write_text(json.dumps(obj,indent=2));print('freeze',sha(p),obj['skip_retrieved_prefix_bytes'],{k:r['bytes']for k,r in models.items()})
if __name__=='__main__':run()
