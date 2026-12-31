"""Freeze actual raw-acquired model, grammar control and runtime before oracle."""
from pathlib import Path
import json,hashlib,time
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def go():
 pre=json.load(open('phase115_control_prereg.json'));s=json.load(open('phase115_control_learned.json'));p=s['selected']['candidate'];assert sha(p)==s['selected']['cp_sha']
 compiler='phase115_public_compiler.bin';q=json.load(open('phase115_public_compiler_result.json'));assert sha(compiler)==q['cp_sha']
 parser='phase115_parser_tmg.bin';assert sha(parser)==json.load(open('phase115_parser_tmg_result.json'))['cp_sha']
 files=[p,compiler,parser,'phase115_control_prereg.json','phase115_strict_rule.json','phase115_control_evaluate.py','phase115_control_train_meta.json','phase115_control_eval_inputs_meta.json','phase109_root_direct_candidate.bin','phase96_smoothed_selected.bin','tmg_online.cpp','tmg_online.py','libtmg_online.so','dgr_online.py','ncl_online_replay.py','phase112_multitransducer.py','libmultitransducer.so','phase109_direct_provider.py','libdirect_provider.so','frozen_context_native.py','libfrozen_context_native.so']
 f={'scope':'Actual raw learner and separately raw grammar control physically frozen before evaluator oracle opens; same source no oracle, fixed common free-byte horizon. Parser-derived TMG identical CP if verified. No natural/70B claim.','learner_path':p,'learner_sha':sha(p),'compiler_sha':sha(compiler),'parser_tmg_sha':sha(parser),'parser_tmg_identical':sha(p)==sha(parser),'source_sha':pre['source']['sha'],'eval_input_sha':pre['eval']['sha'],'oracle_sha_predeclared':pre['oracle_sha'],'files':{x:sha(x)for x in files},'frozen_unix':time.time()}
 o=Path('phase115_control_model_freeze.json');assert not o.exists();o.write_text(json.dumps(f,indent=2));print('model freeze',sha(o),f['parser_tmg_identical'])
if __name__=='__main__':go()
