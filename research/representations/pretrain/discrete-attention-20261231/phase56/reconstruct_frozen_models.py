from pathlib import Path
import base64,zlib,hashlib,json
P=Path(__file__).parent
for n in ('pg1184_ctp.bin','pg1184_ctp_expand299_final.bin'):
 x=zlib.decompress(base64.b64decode((P/(n+'.zlib.b64')).read_text()));(P/n).write_bytes(x)
b=(P/'pg1184_ctp.bin').read_bytes()
for n in ('static','recurrent'):
 h=bytes.fromhex((P/f'pg1184_rfa.{n}.head.hex').read_text());(P/f'pg1184_rfa.{n}.bin').write_bytes(b+h)
f=json.loads((P/'pg1184_frozen_panel.json').read_text())
for m in f['models']:
 x=(P/Path(m['path']).name).read_bytes();assert len(x)==m['bytes'] and hashlib.sha256(x).hexdigest()==m['sha256']
print('All reconstructed frozen checkpoints match exact declared bytes and SHA256.')
