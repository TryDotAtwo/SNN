"""Single structural screen on already-authorized COGS TRAIN. No heldout."""
import json, pathlib, resource, time
from residual_coordinate_compiler import fit
from selector_onward_transducer import wire
a=json.loads(pathlib.Path('cogs_address_grid.json').read_text())
G={(z['prefix'],z['suffix']):z for z in a['families']}
P=[]
with open('cogs_official_train.tsv',encoding='utf-8')as f:
 for l in f:
  x,y,*_=l.rstrip('\n').split('\t');P.append((tuple(x.split()),tuple(y.split())))
assert len(P)==a['rows']
start=time.perf_counter()
model,r=fit(P,120,G)
r.update(peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,total_after_read_seconds=time.perf_counter()-start,source='official TRAIN only',train_sha256=a['train_sha256'],selected_wire=None if model is None else len(wire(*model)))
print(json.dumps(r,indent=2))
