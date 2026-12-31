"""Evaluator-only one-shot fresh mixed raw tape. Never imported by learner.
Independent official arithmetic seeds; official CLUTRR built-in synthetic
phrasing (AMT URL 404); different public-domain Gutenberg ebook. No old
heldout body used except natural prompt-ID exclusion hashing.
"""
from pathlib import Path
from hashlib import sha256
import random,json,csv,sys,subprocess,re
import numpy as np
from mathematics_dataset.modules import arithmetic
from dm_math_phase69_generate import encoder
from mixed_frame_phase73_clutrr_generate import make as make_natural
DOMAIN=b'astra-phase74-fresh-context-route-v1/'
def h(z):return sha256(z).hexdigest()
def seed(tag):s=int.from_bytes(sha256(DOMAIN+tag.encode()).digest(),'big');random.seed(s);np.random.seed(s%2**32);return random.Random(s^0x51)
def pid(a,b):return h(len(a).to_bytes(8,'little')+a+b)
def arithmetic_rows(tag,keys,mode,n,seen):
 r=seed(tag);E=encoder();M=arithmetic.test()if mode=='test'else arithmetic.test_extra();A=[];attempt=0
 while len(A)<n:
  k=r.choice(keys);p=M[k]();q=E(p.question);a=E(p.answer);attempt+=1
  if b'\n'in q or b'\n'in a or h(q)in seen:continue
  seen.add(h(q));A.append((q+b'\n'+a+b'\n\n',len(q)+1,mode))
 return A,attempt

def natural_rows(k,n,seen):
 A=[];i=0;attempt=0
 while len(A)<n:
  R=make_natural('phase74-heldout-'+str(k)+'-'+str(i),k,n-len(A));i+=1
  for w,q,y in R:
   attempt+=1;v=pid(w,q)
   if v in seen:continue
   seen.add(v);A.append((w+b'\n'+q+b'\n'+y+b'\n\n',len(w)+len(q)+2,'default_template_length_'+str(k)))
   if len(A)==n:break
 return A,attempt

def weave(A,B):
 # Preserve generator order inside both offered strata, alternating.
 out=[]
 for i in range(max(len(A),len(B))):
  if i<len(A):out.append(A[i])
  if i<len(B):out.append(B[i])
 return out

def main(manifest):
 C=json.load(open(manifest));assert C['test_not_generated'];assert not Path('phase74_context_test.raw').exists()
 for f,s in C['source_sha'].items():assert h(Path(f).read_bytes())==s,(f,s)
 old=set()
 for f in ('dm_math_phase69_combined_prompt_hashes.json','dm_math_phase69_extra_prompt_hashes.json','dm_math_phase70_fit_prompt_hashes.json','dm_math_phase70_test_prompt_hashes.json','dm_math_phase70_extra_prompt_hashes.json'):old.update(json.load(open(f)))
 # Previous Phase73 heldout used only to exclude its prompt identities.
 prior=Path('mixed_frame_phase73_test.raw').read_bytes();j=json.load(open('mixed_frame_phase73_test_meta.json'));assert h(prior)==j['raw_sha'];oldO=json.load(open('mixed_frame_phase73_test_oracle.json'));extraN=set()
 for i,n,k,o,*_ in oldO:
  if o is None:continue
  p=prior[i:o-1]
  if k in ('arithmetic','composition'):old.add(h(p))
  elif k=='natural':w,q=p.rsplit(b'\n',1);extraN.add(pid(w,q))
 a,ta=arithmetic_rows('arithmetic-interp',('add_or_sub','mul'),'test',1000,old);b,tb=arithmetic_rows('arithmetic-extra',('add_or_sub_big','mul_big'),'extra',1000,old);c,tc=arithmetic_rows('composition-interp',('add_sub_multiple','mul_div_multiple','mixed','div'),'test',1000,old);d,td=arithmetic_rows('composition-extra',('add_sub_multiple_longer','mul_div_multiple_longer','mixed_longer','div_big'),'extra',1000,old)
 # Natural old prompt identities only, not target labels or prior scores.
 N=set(json.load(open('clutrr_phase73_generator_control.json'))['prompt_ids'])|extraN
 for f in ('clutrr_train_only.csv','clutrr_phase68_test_only.csv'):
  with open(f,newline='',encoding='utf-8-sig')as z:
   for x in csv.DictReader(z):N.add(pid(x['story'].encode(),x['query'].encode()))
 e,te=natural_rows(2,500,N);f,tf=natural_rows(3,500,N);Q={'arithmetic':weave(a,b),'composition':weave(c,d),'natural':weave(e,f)};cap=min(sum(len(x[0])for x in V)for V in Q.values());plain_path='phase74_pg98_official.txt';url='https://www.gutenberg.org/cache/epub/98/pg98.txt';subprocess.run(['curl','--fail','-L','--max-time','90','-sS',url,'-o',plain_path],check=True);g=Path(plain_path).read_bytes();a0=g.find(b'*** START OF');b0=g.rfind(b'*** END OF');assert 0<=a0<b0;start=g.index(b'\n',a0)+1;txt=g[start:b0];assert len(txt)>=cap;V=re.findall(rb'.*?(?:\r\n\r\n|\n\n|\Z)',txt[:cap],re.S);Q['text']=[(w,None,'plain_public_domain')for w in V if w];assert b''.join(x[0]for x in Q['text'])==txt[:cap]
 R={};D={}
 for k,V in Q.items():
  u=0;W=[];S={}
  for w,o,gp in V:
   if u+len(w)>cap:break
   W.append((w,o,gp));u+=len(w);S[gp]=S.get(gp,0)+1
  R[k]=W;D[k]=dict(bytes=u,chunks=len(W),strata=S)
 r=seed('mixed-permutation');U=bytearray();O=[];I={k:0 for k in R}
 while (keys:=[k for k,V in R.items()if I[k]<len(V)]):
  k=r.choice(keys);w,o,gp=R[k][I[k]];I[k]+=1;i=len(U);U+=w;O.append((i,len(w),k,None if o is None else i+o,gp))
 Path('phase74_context_test.raw').write_bytes(U);Path('phase74_context_test_oracle.json').write_text(json.dumps(O));J=dict(scope='new independently generated official arithmetic samples, official CLUTRR built-in template shift (AMT URL unavailable), different public-domain raw text; evaluator-only unannotated tape, all Phase73 prompt IDs excluded',raw_bytes=len(U),raw_sha=h(U),domains=D,cap_per_domain=cap,attempts=[ta,tb,tc,td,te,tf],text_source=url,text_sha=h(g),oracle_sha=h(Path('phase74_context_test_oracle.json').read_bytes()),prior_data_not_reused=True);Path('phase74_context_test_meta.json').write_text(json.dumps(J,indent=2));print(J,flush=True)
if __name__=='__main__':main(sys.argv[1])
