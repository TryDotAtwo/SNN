"""Single fresh conditional score after all actual fit arms were frozen."""
import sys,hashlib,json,subprocess,time
from pathlib import Path
from coupled_bank_data import docs,docsha
from global_context_data import write
exe=str(Path(sys.argv[1])/'wctx');arms=['global_context_dp','global_context_greedy','global_context_hybrid'];M=[]
for a in arms:
 p=Path(a+'.bin');M.append(dict(name=a,wire=p.stat().st_size,sha=hashlib.sha256(p.read_bytes()).hexdigest()))
P=Path('global_context_eval_freeze.json');P.write_text(json.dumps(M,indent=2));print('FROZEN',M,flush=True)
D,V=docs();C=write(V,'global_context_conditional');F=json.loads(Path('global_context_split.json').read_text());assert C['docsha']==F['conditional_docsha']
for a in M:
 r=json.loads(subprocess.check_output([exe,'score','global_context_conditional.raw',a['name']+'.bin','global_context_conditional.pos']));a['conditional']=r
out=dict(conditional=C,arms=M,scope='new disjoint whole-doc conditional, bank never scored, no earlier backbone diagnostic reopened')
Path('global_context_eval_result.json').write_text(json.dumps(out,indent=2));print({a['name']:(a['wire'],a['conditional']['bpb'],a['conditional']['bits'])for a in M},flush=True)
