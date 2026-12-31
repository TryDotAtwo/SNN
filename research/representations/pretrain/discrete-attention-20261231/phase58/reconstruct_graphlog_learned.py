import json,hashlib,base64
from pathlib import Path
D=json.load(open('graphlog_learned_checkpoint_transport.json'))['checkpoints']
for name in ('rule0','rule1','rule10'):
 for k,m in json.load(open('graphlog_'+name+'_frozen.json'))['models'].items():
  if m['path'] not in D:continue
  w=base64.b64decode(D[m['path']]);assert len(w)==m['bytes']and hashlib.sha256(w).hexdigest()==m['sha256'];p=Path(m['path']);assert not p.exists() or p.read_bytes()==w
  if not p.exists():p.write_bytes(w)
print('All supplied learned checkpoints exact; rebuild descriptor lookup/bag under original TRAIN protocol and verify separately')
