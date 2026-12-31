"""Evaluator-only source interleaving, unannotated raw tape for learner."""
from pathlib import Path
from hashlib import sha256
import json,random,re
SRC={'arithmetic':'dm_math_phase69_fit.raw','composition':'dm_math_phase70_fit.raw','natural':'clutrr_phase72_fit.raw','text':'pg1727_fit.raw'}
DOMAIN=b'astra-unannotated-mixed-source-20261231-v1'
def h(x):return sha256(x).hexdigest()
def chunks(raw):
 # Keep raw separators; preserve exact concatenation and source order.
 V=re.findall(rb'.*?(?:\r\n\r\n|\n\n|\Z)',raw,re.S);V=[x for x in V if x];assert b''.join(V)==raw;return V
if __name__=='__main__':
 assert not Path('mixed_frame_phase73_fit.raw').exists();A={k:Path(p).read_bytes()for k,p in SRC.items()};cap=min(map(len,A.values()));Q={};D={}
 for k,a in A.items():
  u=0;V=[]
  for b in chunks(a[:cap] if k=='text' else a):
   if u+len(b)>cap:break
   V.append(b);u+=len(b)
  Q[k]=V;D[k]=dict(source_sha=h(a),offered_bytes=u,chunks=len(V))
 rng=random.Random(int.from_bytes(sha256(DOMAIN).digest(),'big'));I={k:0 for k in Q};U=bytearray();oracle=[]
 while (keys:=[k for k,V in Q.items()if I[k]<len(V)]):
  k=rng.choice(keys);x=Q[k][I[k]];I[k]+=1;offset=len(U);U+=x
  # Evaluator diagnostic only, never supplied to learner or published.
  onset=None
  if k in ('arithmetic','composition'):onset=offset+x.index(b'\n')+1
  elif k=='natural':onset=offset+x.index(b'\n',x.index(b'\n')+1)+1
  oracle.append((offset,len(x),k,onset))
 Path('mixed_frame_phase73_fit.raw').write_bytes(U);Path('mixed_frame_phase73_oracle.json').write_text(json.dumps(oracle));J=dict(scope='unannotated artificial source mixture, original bytes, prior learned module transfer, no heldout',raw_bytes=len(U),raw_sha=h(U),cap_per_domain=cap,domains=D,source_chunks=len(oracle),oracle_sha=h(Path('mixed_frame_phase73_oracle.json').read_bytes()));Path('mixed_frame_phase73_fit_meta.json').write_text(json.dumps(J,indent=2));print(J)
