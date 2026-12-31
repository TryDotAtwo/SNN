from nested_expr_parser import fit
from pathlib import Path
from time import perf_counter
import json
raw=Path('nested_raw_fit.raw').read_bytes()
t=perf_counter()
def observe(q):
 print(json.dumps(dict(grammar=q.grammar.pack().hex(),price=q.price,roots=q.roots,nodes=q.nodes,coverage=q.coverage,events=q.complete_events,seconds=perf_counter()-t)),flush=True)
 return False
Q,L=fit([raw],len(raw),1,t+129.039,on_offer=observe)
L['offers']=[dict(grammar=q.grammar.pack().hex(),price=q.price,roots=q.roots,nodes=q.nodes,coverage=q.coverage,events=q.complete_events) for q in Q]
Path('nested_phase65_grammar.json').write_text(json.dumps(L,indent=2));print({k:v for k,v in L.items()if k!='offers'},flush=True)
