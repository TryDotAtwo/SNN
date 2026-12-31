from pathlib import Path
import hashlib, json,struct,sys
from joint_native import initbase
r=Path('warpeace_source.txt').read_bytes();a=r.index(b'*** START OF');a=r.index(b'\n',a)+1;b=r.index(b'*** END OF',a);d=r[a:b]
N=262144;parts={'base':d[:N],'memory':d[N:2*N],'combined':d[:2*N]}
assert len(d)>=2*N+65536
for k,v in parts.items():
 Path('warpeace_'+k+'.raw').write_bytes(v)
 pos=(bytes(range(256))+bytes([255])*(len(v)-256)) if k!='combined' else (bytes(range(256))+bytes([255])*(N-256))*2
 Path('warpeace_'+k+'.pos').write_bytes(pos)
 Path('warpeace_'+k+'.weights').write_bytes(struct.pack('<Q',1)*len(v))
Path('warpeace_base_init.bin').write_bytes(initbase([parts['base']]))
Path('warpeace_combined_init.bin').write_bytes(initbase([parts['base'],parts['memory']]))
print(json.dumps(dict(source_sha=hashlib.sha256(r).hexdigest(),body_bytes=len(d),base_sha=hashlib.sha256(parts['base']).hexdigest(),memory_sha=hashlib.sha256(parts['memory']).hexdigest(),conditional_length=65536,split='exact raw slices; no conditional body extracted')))
