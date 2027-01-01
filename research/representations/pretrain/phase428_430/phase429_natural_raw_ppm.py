"""Generic raw ordered-field source tape and actual inherited PPM byte
baseline. No grammar, response semantics, or frozen validation. Clock
arity and STOP hazards from actual source framing. All raw symbols
including field STOP recorded prospectively in actual source order.
"""
from pathlib import Path
import base64
def fields():
 return tuple(tuple(base64.b64decode(x,validate=True)for x in q["fields"])for q in map(json.loads,Path("phase428_natural_train.private.jsonl").read_text().splitlines()))
from recovered_source_base import u,dy
from fractions import Fraction as F
from math import gcd
from collections import Counter
from directed_source_score import ticks
import subprocess,sys,time,json,struct,hashlib,resource

def main():
 t=time.monotonic();I=fields();K=max(map(len,I));assert all(len(f)==K for f in I);A=[sum(len(f[j])for f in I)for j in range(K)];h=[F(len(I),len(I)+n)for n in A];raw=b''.join(x for f in I for x in f);depth=8;cap=12*(2+len(raw)*(3*depth+1));cp=b'JPK1'+u(K)+u(depth)+u(cap)+b''.join(u(q.numerator)+u(q.denominator-q.numerator)for q in h);Path('phase429_raw_sequence.private.bin').write_bytes(raw);Path('phase429_ppm_cp.private.bin').write_bytes(cp);z=subprocess.run(['./ppm170_recovered','phase429_raw_sequence.private.bin',str(depth),str(cap),'phase429_ppm_byte.private.bin'],capture_output=True,check=True);B=Path('phase429_ppm_byte.private.bin').read_bytes();assert B[:4]==b'PBI1'and struct.unpack_from('<Q',B,4)[0]==len(raw)and len(B)==12+32*len(raw);pos=12;S=1<<24;N=[[0,0]for _ in h];tape=bytearray(b'RQT1'+struct.pack('<QQ',K,len(raw)+K*len(I)));C=Counter();symbols=set()
 for f in I:
  for j,w in enumerate(f):
   for k,y in enumerate(w):
    m,e,n,d=struct.unpack_from('<QqQq',B,pos);pos+=32;lo=(1-h[j])/dy(n,d);hi=min(F(1),(1-h[j])/dy(m,e));a,b=ticks(hi,24);N[j][0]-=b;a,b=ticks(lo,24);N[j][1]-=a;flags=(1 if j==0 and k==0 else 0)|(2 if k==0 else 0);tape.extend(struct.pack('<HHBQQqq',y,j,flags,m,n,e,d));symbols.add(y)
   # STOP observed, no PPM bytes written. Empty field frame/start flags
   # on STOP itself to preserve generic arbitrary raw fields.
   a,b=ticks(h[j],24);N[j][0]-=b;N[j][1]-=a;flags=(4 if j==K-1 else 0)|(2 if not w else 0)|(1 if j==0 and not w else 0);tape.extend(struct.pack('<HHBQQqq',256,j,flags,1,1,0,0));symbols.add(256)
 assert pos==len(B);Path('phase429_raw_event_tape.private.bin').write_bytes(tape);R=dict(scope='actual fresh TRAIN all raw ordered fields, no grammar; inherited previous source-selected PPM depth8, generic field clock and STOP from actual source; no output semantics or validation',frames=len(I),fields=K*len(I),arity=K,raw_bytes=len(raw),symbols=len(raw)+K*len(I),observed_symbol_types=len(symbols),bytes_per_field=A,stop_hazards=[[q.numerator,q.denominator]for q in h],depth=depth,cap=cap,cp_bytes=len(cp),ppm_nll_by_field=[[v/S for v in x]for x in N],ppm_nll_total=[sum(v[i]for v in N)/S for i in (0,1)],tape_bytes=len(tape),raw_sha256=hashlib.sha256(raw).hexdigest(),pbi_sha256=hashlib.sha256(B).hexdigest(),event_tape_sha256=hashlib.sha256(tape).hexdigest(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase429_raw_sequence_ppm.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
