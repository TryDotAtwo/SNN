from pathlib import Path
from learned_joint_shared import SharedJoint
from nested_expr_parser import Parser
from learned_quantile_version_cert import run
from learned_isotone_encoding import profile
import json,hashlib
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=json.load(open('learned_quantile_version_cert.json'));V=J['clipped']['classes'];assert len(V)==2;M=SharedJoint.read(Path('learned_joint_phase67.bin').read_bytes());C=len(M.ranks);r=json.load(open('learned_constraint_phase66_private.json'));R=[(tuple(n),y)for n,y in r['profiles']];pairs={(min(a['u'],a['v']),max(a['u'],a['v'])):tuple(a['values'])for c in V for a in c['ambiguous']};assert len(pairs)==1;u,v=next(iter(pairs));ys=pairs[u,v];p=profile(C,[u,v]);out={}
for y in ys:
 Q=run(C,R+[(p,y)]);out[str(y)]={k:dict(feasible_classes=v['feasible_classes'],remaining_ambiguities=sum(len(z['ambiguous'])for z in v['classes']))for k,v in Q.items()};assert all(x['remaining_ambiguities']==0 and x['feasible_classes']>0 for x in out[str(y)].values())
# Unique non-singleton pair, arity2 minimal in this feature class.
G=Parser.read(M.parser);a=[M.atoms_bank[M.ranks.index(u)],M.atoms_bank[M.ranks.index(v)]];n=len(a)+1;j=G.grammar.operator if G.grammar.operator>=0 else n+G.grammar.operator;op=M.ops[M.modes.index(4)];a.insert(j,op);query=G.grammar.opener+G.grammar.sep.join(a)+G.grammar.closer+G.suffix;Path('learned_quantile_active_private.prompt').write_bytes(query)
paths=['learned_quantile_version_cert.py','learned_quantile_version_cert.json','learned_quantile_active_plan.py','prereg_quantile_active_identification.md','learned_constraint_phase66_private.json','learned_joint_phase67.bin','learned_quantile_active_private.prompt'];O=dict(scope='prospective active identification training query from source-only version space, all outcomes resolve',pair=[u,v],possible_rank_answers=list(ys),counterfactual_resolutions=out,arity=2,query_bytes=len(query),source_sha={p:sha(p)for p in paths},oracle_not_called=True);Path('learned_quantile_active_frozen.json').write_text(json.dumps(O,indent=2));print(O)
