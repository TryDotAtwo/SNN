"""Regenerate the frozen segment comparison on previously used TRAIN only."""
import json
from segment_adapter_bench import bench,test
import clutrr_driver as c
import factorfit as f
from pathlib import Path
def get(path):return json.loads(Path(path).read_text())
rows,_=c.get('train');clutrr=[p+y for p,y in rows]
factor=[e.raw for group in f.groups('train',2,65536) for e in group]
extra=get('supplementary_heads.json')
print(json.dumps(dict(control=test(),clutrr=bench(clutrr,[get('../phase2/clutrr_trained_head.json'),extra[0]['head']]),factor=bench(factor,[get('../phase2/factorfit_checkpoint.json')['relation'],extra[1]['head']])),default=str))
