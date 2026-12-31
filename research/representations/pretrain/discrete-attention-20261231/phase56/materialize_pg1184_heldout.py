"""Run ONLY after all FIT heads/comparators and evaluator freeze."""
import sys,json,hashlib
from pathlib import Path
m=json.loads(Path('pg1184_fit_metadata.json').read_text());raw=sys.stdin.buffer.read()
assert len(raw)==m['source_bytes'] and hashlib.sha256(raw).hexdigest()==m['source_sha256'], 'official edition mismatch'
body=raw[m['body_start']:m['body_end']];a=m['midpoint'];n=m['fit_bytes'];hold=body[a:a+n];assert len(hold)==n
assert not Path('pg1184_holdout.raw').exists()
Path('pg1184_holdout.raw').write_bytes(hold)
z=dict(source_sha256=m['source_sha256'],body_offset=a,bytes=n,sha256=hashlib.sha256(hold).hexdigest(),scope='single frozen heldout, no training')
Path('pg1184_holdout_metadata.json').write_text(json.dumps(z,indent=2));print(json.dumps(z))
