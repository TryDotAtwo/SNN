"""Evaluator-only new official prompts, no model runtime access to gold."""
from pathlib import Path
from hashlib import sha256
import random,json,sys
import numpy as np
from mathematics_dataset.modules import arithmetic
from dm_math_phase69_generate import encoder,rng
DOMAIN=b'astra-phase78-paired-barrier-deployment-v1/'
def h(z):return sha256(z).hexdigest()
def seed(tag):s=int.from_bytes(sha256(DOMAIN+tag.encode()).digest(),'big');random.seed(s);np.random.seed(s%2**32);return random.Random(s^0x51)
def canon(q):
 # Canonical original glyph identity under the declared bijection, whitespace
 # normalized; no claim of full symbolic/algebraic equivalence.
 E=encoder();T=bytes.maketrans(E('0123456789'),b'0123456789');return h(b' '.join(q.translate(T).split()))
def exclusions():
 R=set();C=set();n=0
 for phase in (69,70):
  for mode in ('fit','test','extra'):
   p=Path(f'dm_math_phase{phase}_{mode}.raw')
   for w in p.read_bytes().split(b'\n\n'):
    if not w:continue
    q=w.split(b'\n',1)[0];R.add(h(q));C.add(canon(q));n+=1
 for tag in ('mixed_frame_phase73_fit','mixed_frame_phase73_test','phase74_context_test'):
  f='mixed_frame_phase73_oracle.json'if tag=='mixed_frame_phase73_fit'else tag+'_oracle.json';b=Path(tag+'.raw').read_bytes();O=json.load(open(f))
  for i,n0,k,o,*_ in O:
   if k not in ('arithmetic','composition')or o is None:continue
   q=b[i:o-1];R.add(h(q));C.add(canon(q));n+=1
 for p in Path('.').glob('dm_math_phase*prompt_hashes.json'):R.update(json.load(open(p)))
 return R,C,n

def main(manifest):
 J=json.load(open(manifest));assert J['test_not_generated'] and not Path('phase78_deploy_prompts.json').exists()
 for f,s in J['generator_sha'].items():assert h(Path(f).read_bytes())==s
 R,C,n0=exclusions();
 # Phase77 all offered prompts are prior exposure, including unattempted.
 for v in json.load(open('phase77_deploy_prompts.json')):
  q=bytes.fromhex(v);R.add(h(q));C.add(canon(q))
 E=encoder();B={};M={};attempts={};seen0=len(R);canon0=len(C)
 S=[('arithmetic_test',('add_or_sub','mul'),'test'),('arithmetic_extra',('add_or_sub_big','mul_big'),'extra'),('composition_test',('add_sub_multiple','mul_div_multiple','mixed','div'),'test'),('composition_extra',('add_sub_multiple_longer','mul_div_multiple_longer','mixed_longer','div_big'),'extra')]
 for tag,keys,mode in S:
  r=seed(tag);G=arithmetic.test()if mode=='test'else arithmetic.test_extra();A=[];u=0
  while len(A)<1000:
   p=G[r.choice(keys)]();q=E(p.question);a=E(p.answer);u+=1
   if b'\n'in q or b'\n'in a or h(q)in R or canon(q)in C:continue
   R.add(h(q));C.add(canon(q));A.append((q,a+b'\n\n',tag))
  B[tag]=A;attempts[tag]=u
 r=seed('interleave');I={k:0 for k in B};V=[]
 while (K:=[k for k,A in B.items()if I[k]<len(A)]):k=r.choice(K);V.append(B[k][I[k]]);I[k]+=1
 P=[q.hex()for q,a,k in V];Y=[dict(answer=a.hex(),stratum=k,prompt_hash=h(q),canonical=canon(q))for q,a,k in V];z=json.dumps(P);g=json.dumps(Y);Path('phase78_deploy_prompts.json').write_text(z);Path('phase78_deploy_gold.json').write_text(g);M=dict(scope='new independent generator sample, external prompts only, separate gold',records=len(V),prior_exact_ids=seen0,prior_canonical_ids=canon0,prior_raw_records=n0,strata=I,attempts=attempts,prompts_sha=h(z.encode()),gold_sha=h(g.encode()),canonical_exclusion='original glyph decoded and whitespace normalized; not algebraic equivalence');Path('phase78_deploy_meta.json').write_text(json.dumps(M,indent=2));print(M)
if __name__=='__main__':main(sys.argv[1])
