"""Independent FIT candidate scoring; generic frozen head ABI, shared
PPM/COPY state, actual bytes and safe renewal gate upper bounds."""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
from time import perf_counter
from dataclasses import replace,is_dataclass
import importlib,json,hashlib,sys
from clutrr_phase68_heads import contexts,table
from semantic_shared_renewal_io import Prepared,Unresolved,nsl_counts
from raw_semantic_gate_select_world import logR,logS
from raw_semantic_prompt_affine_assay import logb
from raw_lexical_odds import put

def setgate(M,a,b):
 try:M.gate=(a,b);return M
 except (AttributeError,TypeError):return replace(M,gate=(a,b))
def main(manifest,out):
 t=perf_counter();C=json.load(open(manifest));raw=Path('clutrr_phase68_fit.raw').read_bytes();Z=list(contexts(raw));P=json.load(open('clutrr_phase68_raw_ppm_result.json'));B=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();assert hashlib.sha256(raw).hexdigest()==C.get('raw_sha','88e6b46a18ba624d3f36f5d131901e3f35f057a93b4d0ca951cc3121981d8dd6')and hashlib.sha256(B).hexdigest()==C.get('base_sha','43ff66f6aba496765393a8786a12168d913888713dac3662cf36fc7145702e14');d=P['base'];k=P['best'];A=[];cache={};rows=[];bounds=[];excluded=[];best={}
 for v in C['candidates']:
  cls=getattr(importlib.import_module(v['module']),v['class']);w=Path(v['path']).read_bytes();assert hashlib.sha256(w).hexdigest()==v['sha'];m=cls.read(w);assert m.wire()==w and m.base==B
  if 'nsl' in v:ns=Path(v['nsl']).read_bytes();assert hashlib.sha256(ns).hexdigest()==v['nsl_sha']
  else:ns,_=table(raw,Z,m)
  A.append((v,m,ns))
 prep=Prepared('./libsemantic_shared_renewal_io.so',raw,d['depth'],d['capacity'],k['K'],k['a'],k['b'],4175235072,83.846);end=perf_counter()+83.846;new=0;status='complete offered source candidate gates';
 # Existing strongest actual root gate values + cheapest extremes.
 G=[(1,127),(1,16383),(1,1),(127,1)]
 def ratio_upper(q,a,b,cp,N):
  g=F(b,a+b);h=F(q['gate'][1],sum(q['gate']));R=max(g/h,(1-g)/(1-h),F(1));return F(q['paid_exact'][1])+8*(q['bytes']-len(cp))+N*logb(R)[1]
 # Interleave complete architecture candidates by source proxy rank.
 S=defaultdict(list)
 for v,m,ns in A:S[v['arm']].append((v,m,ns))
 while any(S.values())and perf_counter()<end:
  for arm,J in S.items():
   if not J or perf_counter()>=end:continue
   v,m,ns=J.pop(0);M=setgate(m,1,1);minfee=len(M.wire())-len(B);N,_=nsl_counts(ns);sh=hashlib.sha256(ns).hexdigest();anchors=[]
   try:b0=prep.oracle(ns,minfee,max(.001,end-perf_counter()));up=logS(b0['relative_paid_upper'],True)
   except Unresolved:status='unresolved resource';break
   bounds.append(dict(arm=arm,id=v['id'],upper=str(up)))
   if arm in best and up<=F(best[arm]['paid_exact'][0]):excluded.append(dict(arm=arm,id=v['id'],kind='all gate oracle',upper=str(up)));continue
   for a,b in G:
    if perf_counter()>=end:status='unresolved resource';break
    M=setgate(M,a,b);cp=M.wire();fee=len(cp)-len(B);p=up-8*(fee-minfee);key=(ns,F(b,a+b))
    if anchors:p=min([p]+[ratio_upper(x,a,b,cp,N)for x in anchors])
    if arm in best and p<=F(best[arm]['paid_exact'][0]):excluded.append(dict(arm=arm,id=v['id'],gate=[a,b],kind='ratio or oracle',upper=str(p)));continue
    if key in cache:
     g,oldfee,sec=cache[key];iv=[z+8*(oldfee-fee)for z in g];reuse=True
    else:
     try:z=prep.score(ns,a,b,fee,max(.001,end-perf_counter()));iv=logR(z['relative_paid']);sec=z['seconds'];cache[key]=(iv,fee,sec);new+=1;reuse=False
     except Unresolved:status='unresolved resource';break
    y=dict(arm=arm,id=v['id'],gate=[a,b],bytes=len(cp),paid_exact=list(map(str,iv)),paid_gain=list(map(float,iv)),seconds=sec,reused=reuse,sha=hashlib.sha256(cp).hexdigest(),module=v['module'],class_name=v['class']);rows.append(y);anchors.append(y);print(y,flush=True)
    if arm not in best or iv[0]>F(best[arm]['paid_exact'][1]):best[arm]=y;Path(f'clutrr_phase68_{arm}_newselected.bin').write_bytes(cp)
   if status!='complete offered source candidate gates':break
  if status!='complete offered source candidate gates':break
 if any(S.values()):status='unresolved resource'
 prep.close();J=dict(scope='source-only all provided candidate arms; exact native paid and positive path ratio bounds; no global optimum',status=status,best=best,rows=rows,bounds=bounds,excluded=excluded,actual_new_scores=new,seconds=perf_counter()-t);Path(out).write_text(json.dumps(J,indent=2));print({k:v['paid_gain']for k,v in best.items()},status,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
