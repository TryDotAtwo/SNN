"""One-use independent evaluation ONLY for already frozen answer model.
Never fit or choose future parameters with this evaluation source.
"""
import hashlib,json
from pathlib import Path
V='066f73fc70bfaa92ed2476fd3c41b4951ad6e63a'
files=('phase234_causal_query_library.private.bin','phase194_local_joint_direct.private.bin','phase194_local_joint_baseline.private.bin','phase190_structural_direct.py','raw_typed_answer.py','prontoqa_v1_source/run_experiment.py')
D={f:dict(sha256=hashlib.sha256(Path(f).read_bytes()).hexdigest(),bytes=Path(f).stat().st_size)for f in files};seeds={h:int.from_bytes(hashlib.sha256(f'{V}:JQG2_FROZEN_ANSWER_EVALUATION_ONLY:{D[files[0]]["sha256"]}:hop:{h}'.encode()).digest()[:4],'big')for h in (1,2)}
old={int(p.stem.rsplit('seed',1)[1])for p in Path('prontoqa_v1_source').glob('*hop_random_seed*.json')};assert not old.intersection(seeds.values()) and len(set(seeds.values()))==2
p=Path('phase270_answer_transfer_freeze.json');assert not p.exists()
p.write_text(json.dumps(dict(scope='one-use independent conditional answer evaluation only, frozen JDL1 in JQG2, compare frozen prior-only answer in JXL3, no model fit or further parameter selection',generator_commit=V,models=D,seeds=seeds,trials_per_hop=500,argv=['--model-name','json','--model-size','unused','--ordering','random','--num-trials','500','--few-shot-examples','0','--ontology','fictional'],admission='exact source/query pairs deduplicated against all earlier input-only and TRAIN/validation records, no label selection',metrics='exact stopped answer NLL, all-string MAP accuracy, matched old no-feature prior, physical incremental answer code fee; never use evaluation inputs/answers for training or selection'),indent=2));print(dict(frozen=True,seeds=seeds))
