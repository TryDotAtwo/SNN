"""Existing official SCAN length TRAIN only, no test/GEN reread or scoring."""
from pathlib import Path
from observed_priority_grammar import *
import json,hashlib,resource,time
P=[]
raw=Path('scan_official_train.txt').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='b034212dc7cf87ce62f3a067dd6ad49c4d5cd18d51d615d13825516bcb1ebbc2'
for l in raw.decode().splitlines():
 x,y=l[4:].split(' OUT: ',1);P.append((tuple(x.split()),tuple(y.split())))
M,r=fit(P,120);b=checkpoint(M.V,M.L,M.R)
Path('scan_priority_train_model.bin').write_bytes(b)
r.update(rows=len(P),sha256=hashlib.sha256(b).hexdigest(),train_sha256=hashlib.sha256(raw).hexdigest(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='existing TRAIN only; no heldout reread; new grammar')
print(json.dumps(r,indent=2))
