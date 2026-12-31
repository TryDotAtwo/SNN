from pathlib import Path
import hashlib, json,struct,sys
import collections,shared_decode as C
def initbase(D):
 n=collections.defaultdict(lambda:[0,0])
 for d in D:
  for y in d:
   for p,b in C.PATH[y]:n[p][b]+=1
 root=bytearray([128]*255)
 for p,(a,b) in n.items():
  z=max(1,min(255,256*b//(a+b)));r=min(255,z+1);root[p]=z if (256-z)**a*z**b >= (256-r)**a*r**b else r
 return b'CGM1'+bytes(root)+bytes(4)
r=Path('mobydick_source.txt').read_bytes();a=r.index(b'*** START OF');a=r.index(b'\n',a)+1;b=r.index(b'*** END OF',a);d=r[a:b]
N=262144;parts={'base':d[:N],'memory':d[N:2*N],'combined':d[:2*N]}
assert len(d)>=2*N+65536
for k,v in parts.items():
 Path('mobydick_'+k+'.raw').write_bytes(v)
 pos=(bytes(range(256))+bytes([255])*(len(v)-256)) if k!='combined' else (bytes(range(256))+bytes([255])*(N-256))*2
 Path('mobydick_'+k+'.pos').write_bytes(pos)
 Path('mobydick_'+k+'.weights').write_bytes(struct.pack('<Q',1)*len(v))
Path('mobydick_base_init.bin').write_bytes(initbase([parts['base']]))
Path('mobydick_combined_init.bin').write_bytes(initbase([parts['base'],parts['memory']]))
print(json.dumps(dict(source_sha=hashlib.sha256(r).hexdigest(),body_bytes=len(d),base_sha=hashlib.sha256(parts['base']).hexdigest(),memory_sha=hashlib.sha256(parts['memory']).hexdigest(),conditional_length=65536,split='exact raw slices; no conditional body extracted')))
