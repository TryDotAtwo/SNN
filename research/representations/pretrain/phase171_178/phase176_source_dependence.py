"""Source-only matched perturbations; not heldout generalization.
Same learned CP applied to actual query with original/empty/cyclic source;
structural source reliance vs query-only, no label-dependent perturbation.
"""
from pathlib import Path
from raw_lexical_odds import read_frames
from raw_typed_answer import Model,Bare,verify
from raw_typed_grammar import Scheme
from phase171_joint_answer_train import read_joint
from predictive_state_operations import Work
import sys,json,time,resource
I,Y=read_frames(sys.argv[1],sys.argv[2]);X=tuple((r['source'],r['query'],a)for r,a in zip(I,Y));P,gate,G,M=read_joint(Path(sys.argv[3]).read_bytes());b=(len(X)*128).bit_length()+1;s=1<<b;W=Work(sys.maxsize,2000000,30);t=time.perf_counter();K=M.effects.K;R={}
for name,F in [('original',X),('empty_source',tuple((b'',q,y)for a,q,y in X)),('cyclic_source_swap',tuple((X[(i+1)%len(X)][0],q,y)for i,(a,q,y)in enumerate(X)))]:
 q=verify(M,F,b,W);R[name]=dict(hits=q['hits'],NLL=[-q['raw'][1]/s,-q['raw'][0]/s])
S=M.scheme;Q=Scheme(G,0,S.max_nodes,S.max_scope,S.value_mode,S.core_map);V=Model(Q,M.value_types,M.op_types,M.effects,M.esigs,M.answers,M.default,M.readouts);q=verify(V,X,b,W);R['same_weight_query_only']=dict(hits=q['hits'],NLL=[-q['raw'][1]/s,-q['raw'][0]/s]);out=dict(scope='same learned fixed answer CP TRAIN source perturbations; no heldout or causal truth claim',types=K,values_overrides=len(M.value_types.rows),op_overrides=len(M.op_types.rows),results=R,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase176_source_dependence.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
