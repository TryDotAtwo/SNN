"""One frozen GraphLog TEST evaluation. No fit, no source/model selection.
Raw official test member stays unopened until caller verifies freeze manifest.
"""
import json,hashlib,resource,sys
from pathlib import Path
from time import perf_counter
from collections import Counter,defaultdict
from fractions import Fraction as F
from graphlog_assay import member_rows,mapping,path_stats,flat,Lookup,bag_read,features,sha
from binary_composition_learning import decode,canonical
from integer_composition_chart import IntegerRules
from partial_proof_composition import ProofModel
from big_factor_log_intervals import bounded
class Stats:
 def __init__(self):self.n=self.correct=self.unknown=self.zero=self.ties=0;self.fac=Counter()
 def add(self,p,y):
  assert min(p)>=0 and sum(p)==1
  self.n+=1;v=max(p);w=next(j for j,x in enumerate(p)if x==v);self.correct+=w==y;self.ties+=sum(x==v for x in p)>1
  if y<0:self.unknown+=1;return
  q=p[y]
  if q==0:self.zero+=1;return
  self.fac[q.numerator]-=1;self.fac[q.denominator]+=1
 def counts(self):
  return dict(rows=self.n,correct=self.correct,accuracy=self.correct/self.n if self.n else None,unknown_answers=self.unknown,zero_prob_answers=self.zero,tied_argmax=self.ties,finite_NLL_rows=self.n-self.unknown-self.zero,known_NLL_infinite=bool(self.zero),complete_known_vocab=not self.unknown)
 def report(self):
  R=self.counts();n=R['finite_NLL_rows'];a,b,z=bounded(canonical(self.fac.items()),F(1)) if n else (F(0),F(0),{})
  R.update(finite_NLL_bits_interval=[float(a),float(b)],exact_NLL_interval=[str(a),str(b)],log_certificate=z,nll_per_finite_answer=[float(a/n),float(b/n)]if n else None);return R

def main(archive,selected,freeze,out):
 start=perf_counter();D=json.loads(Path(selected).read_text());F0=json.loads(Path(freeze).read_text());assert D['world']==F0['world']
 for p,h in F0['evaluator_sha256'].items():assert sha(Path(p).read_bytes())==h
 ts=perf_counter();V={}
 for name,m in F0['models'].items():
  w=Path(m['path']).read_bytes();assert len(w)==m['bytes']and sha(w)==m['sha256'];V[name]=w
 C=decode(V['composition']);FC=decode(V['full_composition']);P=decode(V['prior']);FP=decode(V['full_prior']);PR=ProofModel.read(V['partial_proof']);L=Lookup.read(V['full_lookup']);B=bag_read(V['full_bag']);B2=bag_read(V['matched_bag']);IC=IntegerRules(C);IF=IntegerRules(FC);assert C.symbols==FC.symbols==P.symbols==FP.symbols==PR.M.symbols==L.S==B.S==B2.S

 compile_s=perf_counter()-ts
 # All CP and evaluator verified BEFORE actual TEST member access.
 names=('depth2_composition','full_composition','full_same_code_flat','partial_proof','matched_prior','full_prior','matched_bag','full_lookup','full_bag');R={x:defaultdict(Stats)for x in names};A=Counter();Routes=Counter();T=Counter();input_load=0.;record_n=0
 ts=perf_counter();raw=list(member_rows(archive,D['members']['test.jsonl']));test_sha=member_rows.last_sha;assert test_sha!=F0['train_sha256'];X=mapping(raw,C.symbols);del raw;input_load=perf_counter()-ts
 for e,s,t,y in X:
  q=perf_counter();depth,E,one,pair,desc=path_stats(e,s,t,D['mem_cap']);f=features(e,depth,pair);T['common_input_features']+=perf_counter()-q
  groups=('all','depth_'+str(depth),'longer_than_seed'if depth is not None and depth>2 else'not_longer_than_seed','full_descriptor_seen'if desc in L.rows else'full_descriptor_unseen','all_seed_adjacent_pairs_learned'if pair and all(p in C.rows for p in pair)else'partial_seed_support','all_full_adjacent_pairs_learned'if pair and all(p in FC.rows for p in pair)else'partial_full_support');A[str(depth)]+=1;record_n+=1
  q=perf_counter();p,z=IC.law(e,s,t);T['depth2_composition']+=perf_counter()-q;Routes['seed:'+z['route']]+=1
  laws={'depth2_composition':p}
  q=perf_counter();p,z=IF.law(e,s,t);T['full_composition']+=perf_counter()-q;Routes['full:'+z['route']]+=1;laws['full_composition']=p
  q=perf_counter();p,z=PR.predict(e,s,t);T['partial_proof']+=perf_counter()-q;Routes['proof:'+z['route']]+=1;laws['partial_proof']=p
  for name,fn in [('full_same_code_flat',lambda:flat(FC,depth,one,pair)),('matched_prior',lambda:P.base),('full_prior',lambda:FP.base),('full_lookup',lambda:L.predict(desc)),('full_bag',lambda:B.predict(f)),('matched_bag',lambda:B2.predict(f))]:
   q=perf_counter();laws[name]=fn();T[name]+=perf_counter()-q
  for name,law in laws.items():
   for g in groups:R[name][g].add(law,y)
 # Durable immutable counts once all frozen predictions completed, before
 # expensive scoring. This is not model selection and contains no raw rows.
 Count={a:{g:r.counts()for g,r in v.items()}for a,v in R.items()}
 preliminary=dict(scope='all frozen test predictions completed; immutable counts, certified NLL pending',world=D['world'],test_sha256=test_sha,test_rows=record_n,test_depths=dict(A),results=Count,routes=dict(Routes),times=dict(compile_and_model_read=compile_s,source_parse=input_load,per_model_and_common=dict(T),before_score=perf_counter()-start))
 with open(out+'.counts.json','x')as f:json.dump(preliminary,f,indent=2)
 ts=perf_counter();Q={a:{g:r.report()for g,r in v.items()}for a,v in R.items()};score_s=perf_counter()-ts
 Z=dict(scope='single heldout official TEST, no fit/adaptation/selection; depth from input only, structured task',world=D['world'],test_sha256=test_sha,test_rows=record_n,test_depths=dict(A),models=F0['models'],results=Q,routes=dict(Routes),times=dict(compile_and_model_read=compile_s,source_parse=input_load,per_model_and_common=dict(T),exact_aggregate_score=score_s,total=perf_counter()-start),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 with open(out,'x')as f:json.dump(Z,f,indent=2)
 print(json.dumps({k:v['all']for k,v in Q.items()},sort_keys=True))
if __name__=='__main__':main(*sys.argv[1:])
