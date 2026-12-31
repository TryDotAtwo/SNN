"""Evaluator-only independent data adapter, reuse same opaque alphabet for transfer."""
from pathlib import Path
from hashlib import sha256
import random,json,sys
import numpy as np
from mathematics_dataset.modules import arithmetic
from dm_math_phase69_generate import encoder
TASK='astra-opaque-composition-20261231-v1'
def make(mode,out,cap,hashfiles=()):
 assert mode in ('fit','test','extra');s=int.from_bytes(sha256((TASK+'/'+mode).encode()).digest(),'big');random.seed(s);np.random.seed(s%2**32);r=random.Random(s^0x5a);E=encoder();M=arithmetic.train(lambda x:x)if mode=='fit'else arithmetic.test()if mode=='test'else arithmetic.test_extra();keys=('add_sub_multiple_longer','mul_div_multiple_longer','mixed_longer','div_big')if mode=='extra'else('add_sub_multiple','mul_div_multiple','mixed','div');seen=set();
 for f in hashfiles:seen.update(json.load(open(f)))
 U=bytearray();H=[];N=attempts=du=0;mods={}
 while mode=='fit' or N<int(cap):
  k=r.choice(keys);p=M[k]();q=E(p.question);a=E(p.answer);attempts+=1
  if b'\n'in q or b'\n'in a:continue
  h=sha256(q).hexdigest()
  if h in seen:du+=1;continue
  z=q+b'\n'+a+b'\n\n'
  if mode=='fit' and len(U)+len(z)>int(cap):break
  seen.add(h);H.append(h);U+=z;N+=1;mods[k]=mods.get(k,0)+1
 Path(out+'.raw').write_bytes(U);Path(out+'_prompt_hashes.json').write_text(json.dumps(H));J=dict(scope='independent official generator sample; opaque glyphs, no official score',mode=mode,records=N,raw_bytes=len(U),raw_sha=sha256(U).hexdigest(),attempts=attempts,duplicates=du,module_counts=mods,source_commit='427f45075f84b8b9774950196ad63867ca20ffb3',seed_domain=mode);Path(out+'_meta.json').write_text(json.dumps(J,indent=2));print(J)
if __name__=='__main__':make(*sys.argv[1:4],sys.argv[4:])
