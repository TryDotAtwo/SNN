import json,hashlib,sys,struct
from coupled_bank_data import docs,docsha
from pathlib import Path

def write(D,prefix):
 raw=b''.join(D);pos=b''.join(bytes(min(255,i)for i in range(len(d)))for d in D);Path(prefix+'.raw').write_bytes(raw);Path(prefix+'.pos').write_bytes(pos)
 return dict(docs=len(D),bytes=len(raw),docsha=docsha(D),rawsha=hashlib.sha256(raw).hexdigest(),possha=hashlib.sha256(pos).hexdigest())
if __name__=='__main__':
 D,V=docs();r=write(D,'global_context_fit');Path('global_context_weights.bin').write_bytes(struct.pack('<Q',1)*r['bytes']);Path('global_context_split.json').write_text(json.dumps(dict(fit=r,conditional_docs=len(V),conditional_bytes=sum(map(len,V)),conditional_docsha=docsha(V)),indent=2));print(r)
