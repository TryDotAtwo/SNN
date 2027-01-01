"""Natural-text TRAIN source transfer, no validation/test access.
Preserve original stored row framing and raw chronological bytes; pair
adjacent rows as two generic fields, not semantic question/answer tags.
Resource source prefix selected before model score from previous actual
pilot byte allowance, complete row pairs only.
"""
from pathlib import Path
import json,base64,hashlib,sys,time
import pyarrow.parquet as pq
p=Path('phase123_wikitext_train.parquet');meta=json.load(open('phase123_wikitext_train_meta.json'));assert meta['split']=='train' and hashlib.sha256(p.read_bytes()).hexdigest()==meta['parquet_sha256'];budget=int(sys.argv[1]);R=pq.read_table(p,columns=['text']).column('text').to_pylist();out=[];n=0;raw=bytearray()
for i in range(0,len(R)-1,2):
 a,b=R[i].encode('utf-8'),R[i+1].encode('utf-8');m=len(a)+len(b)
 if n+m>budget:break
 out.append(dict(id=i//2,source=base64.b64encode(a).decode(),query=base64.b64encode(b).decode()));n+=m;raw.extend(a);raw.extend(b)
assert bytes(raw)==Path('phase123_wikitext_train.raw').read_bytes()[:n];Path('phase183_wikitext_inputs.private.jsonl').write_text(''.join(json.dumps(q)+'\n'for q in out));Path('phase183_wikitext_input.private.raw').write_bytes(raw);r=dict(scope='pinned official WikiText TRAIN chronological prefix using original adjacent stored-row framing, no TEST',frames=len(out),fields=2*len(out),bytes=n,source_byte_allowance=budget,sha256=hashlib.sha256(raw).hexdigest());Path('phase183_wikitext_source.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items()if k!='sha256'})
