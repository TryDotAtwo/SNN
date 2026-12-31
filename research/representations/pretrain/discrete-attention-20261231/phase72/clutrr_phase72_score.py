"""Actual whole raw expanded FIT candidate selection. All semantic training
placeholders replaced by one independently trained strong literal baseline.
Old frozen controls retain old gate; native exact source score, no holdout.
"""
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
from collections import defaultdict
import json,hashlib
from dataclasses import replace as dc_replace
def attr(m,**kwargs):
 try:
  for k,v in kwargs.items():setattr(m,k,v)
  return m
 except (AttributeError,TypeError):return dc_replace(m,**kwargs)
from clutrr_phase68_heads import Head,contexts,table
from clutrr_phase68_compact import Compact
from clutrr_phase68_additive import Head as Additive
from clutrr_phase71_sparse_edges import SparseEdge
from clutrr_phase72_pac import PACHead
from semantic_shared_renewal_io import Prepared,Unresolved,nsl_counts
from raw_semantic_gate_select_world import logR,logS
from raw_semantic_prompt_affine_assay import logb

def H(z):return hashlib.sha256(z).hexdigest()
def main():
 t=perf_counter();raw=Path('clutrr_phase72_fit.raw').read_bytes();meta=json.load(open('clutrr_phase72_fit_meta.json'));assert H(raw)==meta['raw_sha'];Z=list(contexts(raw));J=json.load(open('clutrr_phase72_raw_ppm_result.json'));d=J['base'];k=J.get('best');bp='clutrr_phase72_raw_ppm_copy.bin'if J['accepted']else'clutrr_phase72_raw_ppm_base.bin';B=Path(bp).read_bytes();A=[]
 proxy={}
 def append(arm,id,m,nsl=None,fix=False,rank=None):
  if isinstance(m,PACHead):m=m.replace_base(B)
  else:m=attr(m,base=B)
  ns=Path(nsl).read_bytes()if nsl else table(raw,Z,m)[0];A.append((arm,id,m,ns,fix));proxy[arm,id]=rank if rank is not None else 0
 R=json.load(open('clutrr_phase72_heads_result.json'))
 for arm,q in R.items():
  for r in q['stages']:
   p='clutrr_phase72_'+arm+'_'+str(r['stage']);m=Compact.from_head(Head.read(Path(p+'.head').read_bytes()));append(arm,r['stage'],m,p+'.nsl',rank=r['conditional_nll']+8*len(m.wire()))
 Q=json.load(open('clutrr_phase72_additive_result.json'))
 for arm,r in Q['arms'].items():append('additive',arm,Additive.read(Path(r['path']).read_bytes()),r['nsl'],rank=r['conditional_nll_display'][1]+8*r['actual_bytes'])
 if Path('clutrr_phase72_sparse_selected.head').exists():append('sparse',0,SparseEdge.read(Path('clutrr_phase72_sparse_selected.head').read_bytes()),'clutrr_phase72_sparse_selected.nsl')
 for arm in ('pac','pair','pair_stream'):
  p='clutrr_phase72_'+arm+'_selected.head'
  if Path(p).exists():append(arm,0,PACHead.read(Path(p).read_bytes()),p.replace('.head','.nsl'))
 append('transfer_path',0,Compact.read(Path('clutrr_phase68_path_compact_selected.bin').read_bytes()),fix=True)
 append('transfer_additive',0,Additive.read(Path('clutrr_phase68_additive_newselected.bin').read_bytes()),fix=True)
 assert all(x[2].A==A[0][2].A for x in A);scale=len(raw)/Path('clutrr_phase68_fit.raw').stat().st_size;budget=83.846*scale;mem=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2;K=k['K']if J['accepted']else 1;a=k['a']if J['accepted']else 1;b=k['b']if J['accepted']else 0;P=Prepared('./libsemantic_shared_renewal_io.so',raw,d['depth'],d['capacity'],K,a,b,mem,budget);end=perf_counter()+budget;best={};rows=[];ex=[];cache={};S=defaultdict(list);new=0
 for x in A:S[x[0]].append(x)
 for arm,V in S.items():V.sort(key=lambda x:(proxy[x[0],x[1]],len(x[2].wire()),str(x[1])))
 gates=[(1,127),(1,16383),(1,1),(127,1)];status='complete offered source candidate stage/gate menu'
 while any(S.values())and perf_counter()<end:
  for arm,V in S.items():
   if not V or perf_counter()>=end:continue
   _,id,m,ns,fix=V.pop(0);g0=m.gate;G=[g0]if fix else gates;m=attr(m,gate=g0 if fix else (1,1));fee0=len(m.wire())-len(B);N,_=nsl_counts(ns)
   try:U=logS(P.oracle(ns,fee0,max(.001,end-perf_counter()))['relative_paid_upper'],True)
   except Unresolved:status='unresolved source oracle';break
   anchors=[]
   for a,b in G:
    if perf_counter()>=end:status='unresolved source score';break
    m=attr(m,gate=(a,b));cp=m.wire();fee=len(cp)-len(B);g=F(b,a+b);u=U-8*(fee-fee0)
    for v in anchors:
     h=F(v['gate'][1],sum(v['gate']));c=max(g/h,(1-g)/(1-h),F(1));u=min(u,F(v['paid_exact'][1])+8*(v['bytes']-len(cp))+N*logb(c)[1])
    if arm in best and u<=F(best[arm]['paid_exact'][0]):ex.append(dict(arm=arm,id=id,gate=[a,b],upper=str(u)));continue
    key=(ns,g)
    if key in cache:iv,oldfee,sec=cache[key];iv=[v+8*(oldfee-fee)for v in iv];reuse=True
    else:
     try:q=P.score(ns,a,b,fee,max(.001,end-perf_counter()));iv=logR(q['relative_paid']);sec=q['seconds'];cache[key]=(iv,fee,sec);new+=1;reuse=False
     except Unresolved:status='unresolved source score';break
    r=dict(arm=arm,id=id,gate=[a,b],bytes=len(cp),paid_exact=list(map(str,iv)),paid_gain=list(map(float,iv)),raw_gain_before_fee=list(map(float,[v+8*fee for v in iv])),seconds=sec,reused=reuse,sha=H(cp),module=type(m).__module__,class_name=type(m).__name__,path='clutrr_phase72_'+arm+'_rawselected.bin');rows.append(r);anchors.append(r);print(r,flush=True)
    if arm not in best or iv[0]>F(best[arm]['paid_exact'][1]):best[arm]=r;Path(r['path']).write_bytes(cp)
   if status!='complete offered source candidate stage/gate menu':break
  if status!='complete offered source candidate stage/gate menu':break
 if any(S.values()):status='unresolved source candidate tail'
 P.close();O=dict(scope='expanded source actual raw code-paid; old transfer fixed gate; no heldout',status=status,best=best,rows=rows,excluded=ex,actual_native_scores=new,seconds=perf_counter()-t,baseline=dict(path=bp,sha=H(B),depth=d['depth'],capacity=d['capacity'],K=K,a=k['a']if J['accepted']else 1,b=k['b']if J['accepted']else 0),memory=mem,native_seconds=budget);Path('clutrr_phase72_score_result.json').write_text(json.dumps(O,indent=2));print('complete',status,[(k,r['paid_gain'])for k,r in best.items()],flush=True)
if __name__=='__main__':main()
