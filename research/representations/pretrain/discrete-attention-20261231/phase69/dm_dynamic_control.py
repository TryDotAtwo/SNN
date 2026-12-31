"""Source-only exact dynamic bank parity against frozen common-bank core."""
from pathlib import Path
from tempfile import TemporaryDirectory
from fractions import Fraction as F
import subprocess,json
from raw_record_schema import field
from raw_lexical_odds import put
from semantic_prompt_packet import encq
from raw_semantic_prompt_affine_assay import exact_native
B=Path('dm_math_phase69_raw_ppm_copy.bin').read_bytes();gate=(1,127);C=[(b'abc abc\n',b'123\n\n',b'123\n\n'),(b'ab ab\n',b'8\n\n',b'91\n\n'),(b'xyz xyz\n',b'x\n\n',b'')];w=b'DMP1'+field(B)+put(gate[0])+put(gate[1])+put(len(C))+b''.join(field(p)+field(y)+field(h)for p,y,h in C)
def overlap(a,b):a=exact_native(a);b=exact_native(b);return max(a[0],b[0])<=min(a[1],b[1])
with TemporaryDirectory()as tmp:
 p=Path(tmp)/'d';p.write_bytes(w);D=[json.loads(x)for x in subprocess.check_output(['./semantic_prompt_dynamic',str(p),'4175235072','20'],text=True).splitlines()];assert D[-1]['completed']==len(C)
 for i,(p0,y,h)in enumerate(C):
  native=(h,)if h else(y,);A=(y,h)if h and h!=y else(y,);z=b'SPA1'+field(B)+put(gate[0])+put(gate[1])+put(len(native))+b''.join(field(x)for x in native)+put(len(A))+b''.join(field(x)for x in A)+put(1)+field(p0)+put(0)+put(int(bool(h)))
  if h:z+=put(0)+encq(F(1))
  p.write_bytes(z);r=json.loads(subprocess.check_output(['./semantic_prompt_affine',str(p),'4175235072','0','10000','20','1'],text=True).splitlines()[0]);q=D[i];assert overlap(q['base_correct'],r['scores'][0]['base'])and overlap(q['semantic_correct'],r['scores'][0]['semantic'])and overlap(q['launch_boundary'],r['exposures']['launch_boundary']);
  if h:assert overlap(q['semantic_predicted'],r['scores'][0 if h==y else 1]['semantic'])
print('PASS dynamic raw cylinder control',D[-1])
