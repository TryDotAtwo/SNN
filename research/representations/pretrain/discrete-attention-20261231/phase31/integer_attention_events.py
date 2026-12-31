"""Exact causal CGM state and raw-byte base numerator; no future access."""
import sys, struct, hashlib, json
from pathlib import Path
import shared_decode as C
def events(cp,raw,out):
 root,g=C.parse(cp);a,st=C.compile_ac(root,g);K=len(a['go'])+1;assert K<=65536
 s=a['root'];r=bytearray()
 for t,y in enumerate(raw):
  q=a['bos'] if t==0 else a['oq'][a['out'][s]];z=1
  for p,b in C.PATH[y]:z*=int(q[p]) if b else 256-int(q[p])
  assert 0<z<2**64
  r+=struct.pack('<HBQ',K-1 if t==0 else s,y,z);s=int(a['go'][s,y])
 Path(out).write_bytes(struct.pack('<II',K,len(raw))+r)
 return dict(states=K,events=len(raw),sha=hashlib.sha256(r).hexdigest(),compiled=st)
if __name__=='__main__':
 print(json.dumps(events(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2]).read_bytes(),sys.argv[3])))
