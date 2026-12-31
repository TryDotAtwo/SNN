"""Prospective full length refinement from the same authorized TRAIN-only
portable full descriptor count control. No raw member reopening, no test.
"""
import json,sys,hashlib,resource
from pathlib import Path
from time import perf_counter
from collections import Counter
from fractions import Fraction as F
from graphlog_assay import Lookup,sha
from binary_composition_learning import Model,decode,normalize,canonical
from grouped_composition_learner import exact_laws,gain_bag,certified_sign,fit,words
from partial_proof_composition import ProofModel,proof_mass
from big_factor_log_intervals import bounded

def fit_partial_grouped(M,D,seconds):
 start=perf_counter();deadline=start+seconds;P={};C=len(M.symbols)
 for w in words(D):
  if perf_counter()>=deadline:return ProofModel(M,0,0),dict(status='unresolved partial prep')
  e=tuple((i,i+1,a)for i,a in enumerate(w));z,meta=proof_mass(M,e,0,len(w));N=meta.get('structural_mass',1)*meta.get('denominator',1);P[w]=tuple(F(x,N)for x in z)
 L={}
 for d,c in D.items():
  z=[F(0)]*C;N=sum(n for w,n in d)
  for w,n in d:
   for j,x in enumerate(P[w]):z[j]+=x*F(n,N)
  L[d]=normalize(z)if sum(z)else M.base
 # Exact weighted affine likelihood with one common learned dyadic gate.
 def laws(g):return {d:tuple((1-g)*a+g*b for a,b in zip(M.base,L[d]))for d in D}
 base=ProofModel(M,0,0);A=laws(F(0));best=();Y=base;checked=0
 for k in range(1,9):
  n=1<<k;a=1;b=n-1
  while a<b and perf_counter()<deadline:
   m=(a+b)//2;X=laws(F(m+1,n));Z=laws(F(m,n));s,v=certified_sign(gain_bag(D,X,Z,0),deadline)
   if s is None:return Y,dict(status='unresolved gate sign',checked=checked)
   if s>0:a=m+1
   else:b=m
  if perf_counter()>=deadline:break
  for j in {a,b}:
   X=ProofModel(M,k,j);V=laws(X.g);R=gain_bag(D,V,A,len(X.wire())-len(base.wire()));s,v=certified_sign(canonical((*R,*((n,-c)for n,c in best))),deadline);checked+=1
   if s==1:Y=X;best=R
 X=ProofModel.read(Y.wire());l,u,meta=bounded(best,F(1));return X,dict(status='complete fixed bank gate'if perf_counter()<deadline else'unresolved partial budget',checked=checked,paid_gain_bits=[str(l),str(u)],gate=str(X.g),bytes=len(X.wire()),seconds=perf_counter()-start,successful_descriptors=sum(any(P[w][c]>0 for w,n in d for c in range(C))for d in D))

def main(seed_prefix,out,budget):
 start=perf_counter();Z=json.loads(Path(seed_prefix+'.json').read_text());assert Z['qualifies'];deadline=start+max(0.,budget-Z['times']['total']);C=Z['models'];M=decode(Path(C['composition']['path']).read_bytes());L=Lookup.read(Path(C['full_lookup']['path']).read_bytes());assert M.symbols==L.S
 D={d:tuple(c)for d,c in L.rows.items()};assert sum(sum(c)for c in D.values())==Z['train_rows']-Z['descriptor_refused']
 fullprior=Model(M.symbols,L.base,{});X=M;P,base=exact_laws(M,D,deadline);R=dict(scope='full authorized TRAIN descriptor aggregates only; no raw reopening/test',world=Z['world'],seed_train_sha256=Z['train_sha256'],seed_total=Z['times']['total'],budget=budget,descriptors=len(D),train_rows=sum(sum(c)for c in D.values()),seed_exact_replay=base)
 if Z['descriptor_refused'] or P is None:raise RuntimeError('full exact TRAIN descriptor admission failed')
 # Base-prior change is a whole-use candidate: every default/spike row
 # changes. Strict actual score+code gate.
 Y=Model(M.symbols,L.base,dict(M.rows));Q,h=exact_laws(Y,D,deadline)
 R['full_prior_candidate']=h
 if Q is not None:
  g,v=certified_sign(gain_bag(D,Q,P,len(Y.wire())-len(M.wire())),deadline);R['full_prior_candidate'].update(sign=g,paid_gain_bits=[str(a)for a in v]);
  if g==1:X=Y
 # Reserve actual previous complete grouped score cost for a partial bank
 # prep opportunity, no assumed wall bound. Partial fit only if remaining.
 remain=max(0.,deadline-perf_counter());reserve=base.get('seconds',0.)
 X,H=fit(X,D,max(0.,remain-reserve),8);R['full_train']=H
 t=perf_counter();P0,k0=exact_laws(M,D,deadline);P1,k1=exact_laws(X,D,deadline);R['final_exact_scores']=dict(seed=k0,full=k1)
 if P0 is not None and P1 is not None:
  a,b,q=bounded(gain_bag(D,P1,P0,len(X.wire())-len(M.wire())),F(1));R['full_vs_seed_paid_gain_bits']=[str(a),str(b)]
 # Only a same-bank partial inference semantic candidate; no hidden rule
 # refit. If time unavailable, OFF explicit, not a forced positive.
 V,K=fit_partial_grouped(X,D,max(0.,deadline-perf_counter()));R['partial']=K
 models=dict(C)
 for name,w in [('full_composition',X.wire()),('full_prior',fullprior.wire()),('partial_proof',V.wire())]:
  p=f'{out}.{name}.bin';Path(p).write_bytes(w);models[name]=dict(path=p,bytes=len(w),sha256=sha(w))
 R.update(models=models,total_seconds=Z['times']['total']+perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path(out+'.json').write_text(json.dumps(R,indent=2));print(json.dumps(R,sort_keys=True))
if __name__=='__main__':main(*sys.argv[1:3],float(sys.argv[3]))
