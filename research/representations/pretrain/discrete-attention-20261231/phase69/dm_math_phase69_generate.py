"""Independent evaluator/data adapter for pinned official generator.
Learner must not import this file or read evaluator digit mapping."""
from pathlib import Path
from hashlib import sha256
import random,json,sys
import numpy as np
from mathematics_dataset.modules import arithmetic
TASK='astra-opaque-positional-grounding-20261231-v1'
def rng(domain):return random.Random(int.from_bytes(sha256((TASK+'/'+domain).encode()).digest(),'big'))
def encoder():
 q=list(range(245,255));rng('opaque-symbol-bijection').shuffle(q);T=bytes.maketrans(b'0123456789',bytes(q));return lambda s:str(s).encode().translate(T)
def make(mode,out,cap,train_hashes=None):
 assert mode in ('fit','test','extra');seed=int.from_bytes(sha256((TASK+'/'+mode).encode()).digest(),'big');random.seed(seed);np.random.seed(seed%2**32);r=rng(mode+'/module-order');E=encoder();M=arithmetic.train(lambda x:x)if mode=='fit'else arithmetic.test()if mode=='test'else arithmetic.test_extra();keys=tuple(k for k in (('add_or_sub_big','mul_big')if mode=='extra'else('add_or_sub','mul'))if k in M);assert keys;seen=set(json.load(open(train_hashes)))if train_hashes else set();H=[];U=bytearray();N=0;attempts=0;du=0;mods={}
 while True:
  if mode!='fit'and N>=1000:break
  k=r.choice(keys);p=M[k]();q=E(p.question);a=E(p.answer);attempts+=1
  if b'\n'in q or b'\n'in a:continue
  h=sha256(q).hexdigest()
  if h in seen:du+=1;continue
  z=q+b'\n'+a+b'\n\n'
  if mode=='fit'and len(U)+len(z)>int(cap):break
  seen.add(h);H.append(h);U+=z;N+=1;mods[k]=mods.get(k,0)+1
 Path(out+'.raw').write_bytes(U);Path(out+'_prompt_hashes.json').write_text(json.dumps(H));J=dict(scope='independent official generator sample; opaque digit glyph bijection evaluator-only; no official score',mode=mode,records=N,raw_bytes=len(U),raw_sha=sha256(U).hexdigest(),attempts=attempts,duplicates=du,module_counts=mods,source_commit='427f45075f84b8b9774950196ad63867ca20ffb3',seed_domain=mode);Path(out+'_meta.json').write_text(json.dumps(J,indent=2));print(J)
if __name__=='__main__':make(*sys.argv[1:])
