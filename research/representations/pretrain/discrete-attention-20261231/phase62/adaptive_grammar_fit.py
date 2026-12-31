from pathlib import Path
import sys,json,hashlib,math,struct,subprocess,resource
from time import perf_counter
from dataclasses import replace
from fractions import Fraction as F
from collections import Counter
from scipy.cluster.hierarchy import linkage,cut_tree
import numpy as np
from binary_composition_learning import Model,normalize
from weighted_composition_chart import Weighted,canonical_weight
from adaptive_grammar_codec import AdaptiveGrammar
from raw_lexical_odds import put
from weighted_grammar_recover import bound
def main(raw,out,seconds):
 t=perf_counter();end=t+float(seconds);x=Path(raw).read_bytes();n=len(x);assert hashlib.sha256(x).hexdigest()=='53ebfcbc85db1181bc5f15edfb00682148080ec846714f28e66431bda55f6b46'
 old=json.load(open('pg1727_ppm_copy_result.json'));static=json.load(open('pg1727_wgr_result.json'));base=old['base'];d,cap=base['depth'],base['capacity'];copy=old['best'];copycp=Path('pg1727_ppm_copy_copy.bin').read_bytes();assert len(copycp)==copy['bytes']
 z=np.frombuffer(x,dtype=np.uint8).astype(np.int64);counts=np.bincount(z,minlength=256);matrix=np.bincount(z[:-1]*256+z[1:],minlength=65536).reshape(256,256);P=matrix.astype(float)+.5;L=P/P.sum(axis=1,keepdims=True);R=P.T/P.T.sum(axis=1,keepdims=True);tree=linkage(np.concatenate([np.sqrt(L),np.sqrt(R)],axis=1),method='ward')
 avail=int(next(s.split()[1]for s in open('/proc/meminfo')if s.startswith('MemAvailable:')))*1024//2;resource.setrlimit(resource.RLIMIT_AS,(avail,avail));max_table=max(0,avail-cap-64*n)
 tmp=Path(out+'_tables');tmp.mkdir(exist_ok=True);rows=[];prep=[];offers=[];gates=sorted(set(r['gate']for r in static['rows']),key=lambda g:(abs(math.log2(g/512)),g))
 def register(A,kind,c,k):
  # Compiled once then patch gate only, learned AWG portable wire charged.
  s=perf_counter();data,h=A.compile(max_table)
  if data is None:return
  prep.append(dict(C=c,K=k,kind=kind,compiler=h,seconds=perf_counter()-s))
  for g in gates:
   p=tmp/f'c{c}_k{k}_{kind}_g{g}.bin';a=replace(A,gate=(g-1,1));w=a.pack();q=bytearray(data);q[20:36]=struct.pack('<QQ',g-1,1);p.write_bytes(q);offers.append((p,w,c,k,kind,g))
 for c in sorted({r['C']for r in static['rows']}):
  s=perf_counter()
  if c==1:types=(0,)*256
  else:
   aa=cut_tree(tree,n_clusters=[c]).reshape(-1);order={v:i for i,v in enumerate(sorted(set(aa),key=lambda j:int(np.where(aa==j)[0][0])))};types=tuple(order[v]for v in aa)
  zz=np.asarray(types)[z];Q=np.bincount(zz[:-1]*c+zz[1:],minlength=c*c).reshape(c,c);e={(i,j):int(round(math.log2((2*int(Q[i,j])+1))))for i in range(c)for j in range(c)}
  M=Model(tuple(bytes([i])for i in range(c)),normalize((1,)*c),{});W=canonical_weight(Weighted(M,{p:v for p,v in e.items()if v}))
  for k in (2,3):register(AdaptiveGrammar(W,types,{k:1},(511,1)),'rowless',c,k)
  if c==1:continue
  # Proposal only: all observed overlapping type triples, every pair and
  # output target minimum positive dyadic spike. Fitted raw likelihood
  # is later the entire renewal sequence with original COPY and censor.
  Y=np.bincount((zz[:-2]*c+zz[1:-1])*c+zz[2:],minlength=c**3)
  def proposal_score(X):
   D,h=AdaptiveGrammar(X,types,{3:1},(511,1)).compile(max_table)
   if D is None:return -float('inf')
   off=4+32+256*40+64*(c+c*c);v=0.
   for i,k in enumerate(Y):
    if k:
     m,e=struct.unpack_from('<Qq',D,off+64*i);v+=int(k)*(math.log2(m)+e)
   return v
  v0=proposal_score(W);best=(-float('inf'),None);num=0;sc=perf_counter()
  for i in range(c):
   for j in range(c):
    for y in range(c):
     if perf_counter()+old['copy_seconds']/2>end:break
     X=Weighted(Model(M.symbols,M.base,{(i,j):(0,1,(y,1))}),W.exponents);v=proposal_score(X);num+=1
     if v>best[0]:best=(v,X)
  prep.append(dict(C=c,kind='all single dyadic row proposal',completed=num,possible=c**3,surrogate_gain=best[0]-v0,seconds=perf_counter()-sc))
  if best[1] is not None:register(AdaptiveGrammar(best[1],types,{3:1},(511,1)),'row',c,3)
 # All offers compete by actual gate evidence, with nontrivial semantic
 # row offer front of same gate tier, baseline already known. No test.
 order={g:i for i,g in enumerate(gates)};offers.sort(key=lambda r:(order[r[-1]],0 if r[4]=='row'else 1,r[2],r[3]))
 J0=dict(scope='FIT-only exact grammar with adaptive raw emissions, original COPY comparator; row proposals from typed triples, full paid raw replay',prep=prep,generated=len(offers),start_hash=hashlib.sha256(x).hexdigest(),copy_checkpoint_sha=hashlib.sha256(copycp).hexdigest(),base=base,copy=copy)
 # Store metadata before native run, no loss of actual elapsed preparation
 # if postprocess errors. Artifacts here only contain aggregate and codes.
 J0['preparation_seconds']=perf_counter()-t;Path(out+'_prep.json').write_text(json.dumps(J0,indent=2))
 for p,w,*_ in offers:Path(str(p)+'.cp').write_bytes(w)
 remain=end-perf_counter()
 if remain<=0:raise RuntimeError('no score budget')
 rawlog=subprocess.check_output(['./weighted_grammar_adaptive',raw,str(d),str(cap),str(copy['K']),str(copy['a']),str(copy['b']),str(remain),*[str(p)for p,*_ in offers]],text=True,timeout=max(.001,remain+2))
 Path(out+'_native.jsonl').write_text(rawlog);J=[json.loads(s)for s in rawlog.splitlines()];a,b=bound(J[0]);assert max(a,F(base['raw_NLL'][0]))<=min(b,F(base['raw_NLL'][1]))
 aa,bb=bound(J[2]);assert max(aa-8*(copy['bytes']-base['bytes']),F(copy['paid_gain'][0]))<=min(bb-8*(copy['bytes']-base['bytes']),F(copy['paid_gain'][1]))
 E={str(p):(w,c,k,kind,g)for p,w,c,k,kind,g in offers};best=None
 for o in J:
  if o.get('kind')not in E:continue
  w,c,k,kind,g=E[o['kind']];cp=b'AWPP'+put(len(copycp))+copycp+put(len(w))+w;l,u=bound(o);fee=8*(len(cp)-len(copycp));iv=(l-bb-fee,u-aa-fee)
  r=dict(C=c,K=k,kind=kind,gate=g,bytes=len(cp),gain=list(map(str,iv)),display=list(map(float,iv)),seconds=o['seconds']);rows.append(r)
  if best is None or iv[0]>best[0][1]:best=(iv,r,cp)
 J0.update(completed=len(rows),rows=rows,best=best[1]if best else None,qualifies=bool(best and best[0][0]>0),seconds=perf_counter()-t,native=J[-1],copy_reference=list(map(str,(aa,bb))))
 if J0['qualifies']:Path(out+'_best.bin').write_bytes(best[2])
 Path(out+'_result.json').write_text(json.dumps(J0,indent=2));print({k:v for k,v in J0.items()if k not in ('prep','rows','base','copy')})
if __name__=='__main__':main(*sys.argv[1:])
