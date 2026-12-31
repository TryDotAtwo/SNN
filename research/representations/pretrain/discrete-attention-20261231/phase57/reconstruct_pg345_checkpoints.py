import base64,zlib,hashlib,json
from pathlib import Path
D=json.loads(Path('pg345_frozen_panel.json').read_text())['models']
B=zlib.decompress(base64.b64decode(Path('pg345_base.zlib.b64').read_text()));E=zlib.decompress(base64.b64decode(Path('pg345_expanded.zlib.b64').read_text()));R=B+bytes.fromhex(Path('pg345_recurrent.hex').read_text());Z={'base':B,'expanded':E,'static':B,'recurrent':R}
for a in D:
 x=Z[a['name']];assert len(x)==a['bytes'] and hashlib.sha256(x).hexdigest()==a['sha256'];p=Path(a['path'])
 if p.exists():assert p.read_bytes()==x
 else:p.write_bytes(x)
print('All four exact frozen checkpoints reconstructed and verified')
