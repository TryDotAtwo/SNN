"""Freeze every arm and evaluator before fresh official validation retrieval."""
from pathlib import Path
import argparse,hashlib,json,time
from phase96_tinystories_fetch import REV
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--new-fng',required=True);p.add_argument('--new-dgr',required=True);p.add_argument('--new-mkn',required=True);p.add_argument('--new-wb',required=True)
 p.add_argument('--extras',nargs='*',default=[],help='name,kind,path source-only additional models');a=p.parse_args()
 arms={
 'old_FNG2':('FNG2','phase96_smoothed_selected.bin'),'old_DGR1':('DGR1','phase109_root_direct_candidate.bin'),'old_TRG1':('TRG1','phase111_root_transducer_candidate.bin'),
 'old_MKN':('MKN','phase99_mkn_true_selected.bin'),'old_WB':('MKN','phase99_mkn_selected.bin'),
 'old_Transformer1':('Transformer','phase96_transformer_selected.bin'),'old_Transformer2':('Transformer','phase99_transformer_2pass.bin'),
 'new_FNG2':('FNG2',a.new_fng),'new_DGR1':('DGR1',a.new_dgr),'new_MKN':('MKN',a.new_mkn),'new_WB':('MKN',a.new_wb),'new_Transformer1':('Transformer','phase117_neural_scale.bin')}
 for s in a.extras:
  name,kind,path=s.split(',',2);assert name not in arms;arms[name]=(kind,path)
 models={name:{'kind':kind,'path':path,'bytes':Path(path).stat().st_size,'sha':sha(path)} for name,(kind,path) in arms.items()}
 previous=json.load(open('phase110_tinystories_valid_meta.json'));source='phase117_tinystories_train.raw';meta='phase117_tinystories_train_meta.json';s=json.load(open(meta));assert s['sha']==sha(source)
 old=json.load(open('phase96_transformer_train_result.json'))
 # Resource ceiling from the completed prior source fit+calibration, not a claim of matched wall time.
 budget=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds']
 paths=[r['path'] for r in models.values()]+[meta,'phase117_freeze_scale.py','phase117_tinystories_next_fetch.py','phase117_validate_scale.py','phase96_tinystories_fetch.py','phase96_tiny_transformer.py','phase109_direct_provider.py','phase102_causal_provider.py','phase111_transducer.py','mkn_native.py','frozen_context_native.py','libfrozen_context_native.so','libdirect_provider.so','libtransducer.so','libmkn_native.so','phase79_pg244_ppm_result.json','phase110_tinystories_valid_meta.json','phase79_context_fit.py','phase89_smoothing.py','semantic_shared_renewal_io.py','raw_lexical_odds.py','phase117_fixed.json','phase117_dgr.json','phase117_neural_scale.json','phase117_neural_scale.py','fixed_dictionary_scaling.py','training_dgr_refit_runner.py','grouped_direct_refit.py','phase96_tinystories_train_meta.json','phase96_transformer_train_result.json','phase99_transformer_continue_result.json']
 out={'scope':'nested-source factor controlled fixed comparator topology/source-derived code; score actual CP including all fields; retain exact source-document and within-panel duplicate exclusion; no test tuning',
 'revision':REV,'skip_retrieved_prefix_bytes':previous['retrieved_prefix_bytes'],'limit':previous['limit'],
 'source_raw':source,'source_meta':meta,'source_sha':s['sha'],'source_bytes':s['bytes'],'score_seconds':budget,'neural_threads':old['threads'],'neural_batch':old['batch_history'][0]['batch'],'models':models,'files':{p:sha(p) for p in paths},'frozen_unix':time.time()}
 path=Path('phase117_validation_freeze.json');assert not path.exists() and not Path('phase117_tinystories_valid.raw').exists()
 path.write_text(json.dumps(out,indent=2));print('freeze',sha(path),out['skip_retrieved_prefix_bytes'],{k:v['bytes'] for k,v in models.items()})
if __name__=='__main__':main()
