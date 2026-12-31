from pathlib import Path
import json,hashlib
from fractions import Fraction as F
from nested_semantic_heads import Model
from nested_expr_parser import Parser
from semantic_prompt_packet import Trie
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
j=json.load(open('nested_phase65_score.json'));q=j['arms']['nested']['best'];assert F(q['paid_exact'][0])>max([F(0)]+[F(z['paid_exact'][1])for z in j['rows']if z['kind']!='nested']);assert all(F(q['paid_exact'][0])>=F(z['paid_exact'][1])or z['sha']==q['sha']for z in j['rows']if z['kind']=='nested');prefix='nested_phase65';keys=('nested','prior','flat','fold');models={k:dict(path=prefix+'_'+k+'.bin',sha=sha(prefix+'_'+k+'.bin'))for k in keys};m=Model.read(Path(models['nested']['path']).read_bytes());P=Parser.read(m.parser);assert Trie(m.words()).prefix_free;marks=(P.grammar.opener,P.grammar.closer,P.suffix);assert all(len(x)==1 for x in marks)and all(x not in w for x in marks for w in m.words())
B='nested_raw_ppm_base.bin';d=json.load(open('nested_raw_ppm_result.json'))['base'];paths=['nested_phase65_grammar.py','nested_phase65_fit.py','nested_phase65_score.py','nested_phase65_eval.py','nested_phase65_freeze.py','nested_expr_parser.py','nested_semantic_heads.py','nested_reduction_program.py','nested_fold_control.py','nested_listops_generate.py','nested_raw_fit_expression_hashes.json','nested_raw_fit_meta.json','nested_phase65_result.json','nested_phase65_score.json','nested_phase65_parser.json','prereg_nested_raw_listops.md','semantic_shared_renewal_io.py','raw_semantic_gate_select_world.py','raw_semantic_gate_hint_world14.py','raw_semantic_prompt_affine_assay.py','semantic_prompt_affine.py','semantic_prompt_packet.py','raw_record_schema.py','raw_lexical_odds.py','raw_semantic_launch_world.py','causal_schema_rpr.py','binary_composition_learning.py','big_factor_log_intervals.py','libsemantic_shared_renewal_io.so','semantic_prompt_affine']
# Previous measured source/prospective stage time, scale only by declared
# independent record count / FIT count, no test outcomes or observed labels.
cap=83.846*1000/373
J=dict(scope='untouched independent primary after freeze; FIT qualification exact; no TEST refit',test_not_generated=True,models=models,baseline=dict(path=B,sha=sha(B),depth=d['depth'],capacity=d['capacity']),source_sha={p:sha(p)for p in paths},native_seconds=cap,prompt_seconds=cap,native_memory=4175235072,fit_selected=q,fit_exact_qualified=True,provenance='same previously measured resource allowance scaled by fixed record count; memory previously measured named budget',candidate_prefix_free=True,zero_additional_activation_guard=True)
Path(prefix+'_frozen.json').write_text(json.dumps(J,indent=2));print('freeze',sha(prefix+'_frozen.json'),q['paid_gain'],len(m.wire()),cap,flush=True)
