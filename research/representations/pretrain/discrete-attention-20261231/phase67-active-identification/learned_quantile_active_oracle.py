"""Evaluator-only active training observation, not learner or heldout.
Verify prospective frozen query, emit only raw continuation."""
from pathlib import Path
from time import perf_counter
import json,hashlib
from nested_listops_generate import tokens,reducer
J=json.load(open('learned_quantile_active_frozen.json'));assert J['oracle_not_called']
for p,h in J['source_sha'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
x=Path('learned_quantile_active_private.prompt').read_bytes();assert x[:1]==b'('and x[-2:]==b')=';a=x[1:-2].split();k=tokens().index(a[0]);t=perf_counter();y=str(reducer(k,[int(v)for v in a[1:]])).encode()+b'\n';sec=perf_counter()-t;Path('learned_quantile_active_private.answer').write_bytes(y);Path('learned_quantile_active_oracle_receipt.json').write_text(json.dumps(dict(scope='new active training observation by private evaluator, not previous heldout',input_bytes=len(x),output_bytes=len(y),input_sha=hashlib.sha256(x).hexdigest(),output_sha=hashlib.sha256(y).hexdigest(),seconds=sec),indent=2));print('raw continuation emitted, bytes',len(y))
