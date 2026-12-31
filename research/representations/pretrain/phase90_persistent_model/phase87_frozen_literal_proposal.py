from pathlib import Path
import json,time,hashlib,math,numpy as np
from phase87_frozen_literal import FrozenTable,learn,LiteralModel
def run():
 t=time.monotonic();raw=Path('phase79_pg244_fit.raw').read_bytes();w=np.frombuffer(raw,dtype=np.uint8)
 cl=json.load(open('phase82_feature_proposal.json'));maps=[('unigram',tuple((i,256)for i in range(256))),('identity',()),('MDL context classes',tuple(tuple(x)for x in cl['mapping']))]
 rows=[]
 for i,(name,mapping) in enumerate(maps):
  q=learn(raw,mapping);code=q.wire();Path(f'phase87_table_{i}.bin').write_bytes(code);n,d=q.probs(raw)
  rows.append({'index':i,'name':name,'physical_bytes':len(code),'plain_bytes':len(q.plain()),'rows':len(q.rows),'nonzero_weights':sum(len(x)for s,x in q.rows),'FIT_categorical_NLL':float(np.log2(d/n).sum()),'sha':hashlib.sha256(code).hexdigest()})
 out={'scope':'FIT only persistent finite categorical weights, actual physical sparse/zlib code, no raw test adaptation or whole likelihood result','source_sha':hashlib.sha256(raw).hexdigest(),'tables':rows,'seconds':time.monotonic()-t};Path('phase87_literal_proposal.json').write_text(json.dumps(out,indent=2));print(rows)
if __name__=='__main__':run()
