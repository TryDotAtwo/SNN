from pathlib import Path
from fractions import Fraction as F
import json,hashlib,importlib
from semantic_prompt_packet import Trie
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not Path('clutrr_phase68_test_only.csv').exists(),'TEST already fetched, no new freeze'
P=json.load(open('clutrr_phase68_provenance.json'));assert P['test_not_fetched'];B='clutrr_phase68_raw_ppm_copy.bin';J=json.load(open('clutrr_phase68_raw_ppm_result.json'));d=J['base'];k=J['best'];S=json.load(open('clutrr_phase68_refine_result.json'))['best'];L=json.load(open('clutrr_phase68_cls1_compact_score.json'))['best'];models={};source={}
for a,p in [('global','clutrr_phase68_global_compact_selected.bin'),('bag','clutrr_phase68_bag_refined.bin'),('path','clutrr_phase68_path_refined.bin')]:
 q=S[a];assert F(q['paid_exact'][0])>0 and sha(p)==q['sha'];models[a]=dict(path=p,sha=sha(p),module='clutrr_phase68_compact',**{'class':'Compact'});source[a]=q
p='clutrr_phase68_latent_compact_selected.bin';assert F(L['paid_exact'][0])>0 and sha(p)==L['sha'];models['latent']=dict(path=p,sha=sha(p),module='clutrr_lexical_compact',**{'class':'CompactLatent'});source['latent']=L
paths=['prereg_clutrr_raw_phase68.md','prereg_clutrr_phase68_test.md','clutrr_phase68_provenance.json','clutrr_dataset_loader.py','clutrr_train_only.csv','clutrr_phase68_fit.raw','clutrr_phase68_fit_meta.json','clutrr_phase68_adapter.py','clutrr_phase68_schema.py','clutrr_phase68_schema.bin','clutrr_phase68_schema_result.json','clutrr_phase68_heads.py','clutrr_phase68_heads_result.json','clutrr_phase68_compact.py','clutrr_phase68_compact_result.json','clutrr_phase68_compact_score.json','clutrr_phase68_score.py','clutrr_phase68_score_result.json','clutrr_phase68_refine.py','clutrr_phase68_refine_result.json','raw_semantic_ppm_baseline.py','clutrr_phase68_raw_ppm_result.json','clutrr_phase68_raw_ppm_base_selection.json','clutrr_lexical.py','clutrr_phase68_cls1_result.json','clutrr_phase68_cls1_score_manifest.json','clutrr_phase68_cls1_score_result.json','clutrr_lexical_compact.py','clutrr_phase68_cls1_compact_score.json','clutrr_phase68_newheads_score.py','clutrr_phase68_eval.py','clutrr_phase68_freeze.py','semantic_shared_renewal_io.py','raw_semantic_gate_select_world.py','raw_semantic_prompt_affine_assay.py','semantic_prompt_affine.py','semantic_prompt_packet.py','raw_record_schema.py','raw_lexical_odds.py','raw_semantic_launch_world.py','binary_composition_learning.py','big_factor_log_intervals.py','libsemantic_shared_renewal_io.so','semantic_prompt_affine']
a='clutrr_phase68_additive_score_result.json';assert Path(a).exists(),'additive source score not resolved';R=json.load(open(a));paths.append(a);paths.append('clutrr_phase68_additive_score_manifest.json');paths.append('clutrr_phase68_additive.py');paths.append('clutrr_phase68_additive_result.json');q=R.get('best',{}).get('additive');source['additive']=q
if q is not None and F(q['paid_exact'][0])>0:
 p='clutrr_phase68_additive_newselected.bin';assert sha(p)==q['sha'];models['additive']=dict(path=p,sha=sha(p),module=q['module'],**{'class':q['class_name']})
X=[]
for m in models.values():
 T=getattr(importlib.import_module(m['module']),m['class']);z=Path(m['path']).read_bytes();o=T.read(z);assert o.wire()==z and o.base==Path(B).read_bytes();X.append(o)
A=tuple(X[0].A);assert Trie(A).prefix_free;assert all(tuple(x.A)==A for x in X)and all(a.endswith(b'\n\n')and b'\n'not in a[:-2]for a in A)
# First arm strongest observed exact FIT paid. No TEST performance used.
models=dict(sorted(models.items(),key=lambda x:-F(source[x[0]]['paid_exact'][0])))
cap=83.846*1146/2570*10/3
M=dict(scope='prospective documented mirror TEST custom raw adapter; all source-qualified distinct arms, no retuning',test_not_fetched=True,test_url=P['test_url'],test_git_blob=P['test_git_blob'],train_git_blob=P['train_git_blob'],train_csv_sha=sha('clutrr_train_only.csv'),models=models,source_selected=source,baseline=dict(path=B,sha=sha(B),depth=d['depth'],capacity=d['capacity'],K=k['K'],a=k['a'],b=k['b']),source_sha={p:sha(p)for p in paths},native_seconds=cap,prompt_seconds=cap,native_memory=4175235072,candidate_prefix_free=True,zero_additional_activation_guard=True,resource_scope='prior measured83.846s scaled by documented test/train record counts and max task depth ratio; no test values')
Path('clutrr_phase68_frozen.json').write_text(json.dumps(M,indent=2));print('frozen',sha('clutrr_phase68_frozen.json'),len(M['source_sha']),list(models),cap)
