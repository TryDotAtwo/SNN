from pathlib import Path
import hashlib,json,time
from phase96_tinystories_fetch import REV
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
 prior=json.load(open('phase104_tinystories_valid_meta.json'));source=json.load(open('phase96_tinystories_train_meta.json'));base=json.load(open('phase104_validation_freeze.json'))['models']
 models={k:base[k].copy()for k in ('FNG2','NCL2','DPR1','DPC1','MKN1','WB1','Transformer2')}
 models['KMR1']={'path':'phase106_root_keyed_reader.bin','selection':'actual FIT-only latent typed slot read, emitted projection, one exact finite paid source candidate'}
 models['PMR1']={'path':'phase107_root_public_reader.bin','selection':'matched deterministic public history store, same key, reader ratio and code size, actual FIT score; not globally optimized control'}
 for r in models.values():r.update(bytes=Path(r['path']).stat().st_size,sha=sha(r['path']))
 paths=[r['path']for r in models.values()]+['phase108_freeze.py','phase108_tinystories_next_fetch.py','phase108_validate_models.py','phase96_tinystories_fetch.py','phase96_tiny_transformer.py','phase100_neutral_lift.py','libneutral_lift_native.so','phase102_causal_provider.py','libdynamic_provider.so','phase103_joint_provider.py','libjoint_provider.so','phase105_slot_memory.cpp','phase106_keyed_score.cpp','phase106_keyed_score.py','libkeyed_score.so','phase107_public_store.cpp','phase107_public_store.py','libpublic_store.so','mkn_native.py','libmkn_native.so','frozen_context_native.py','libfrozen_context_native.so']
 obj={'scope':'Fourth prospective complete-story official validation beyond all previously retrieved prefix bytes; frozen actual source-selected latent memory and matched public control; no previous validation labels for calibration; raw loss and physical code paid separately, no reasoning/70B claim; no CP/raw publication','revision':REV,'skip_retrieved_prefix_bytes':prior['retrieved_prefix_bytes'],'limit':248996,'source_sha':source['sha'],'source_bytes':source['bytes'],'models':models,'files':{p:sha(p)for p in paths},'frozen_unix':time.time()}
 p=Path('phase108_validation_freeze.json');assert not p.exists()and not Path('phase108_tinystories_valid.raw').exists();p.write_text(json.dumps(obj,indent=2));print('freeze',sha(p),obj['skip_retrieved_prefix_bytes'],{k:r['bytes']for k,r in models.items()})
if __name__=='__main__':run()
