"""Decode portable SMP1 head, compile causal prefix semantic launch law.
No data fit, suffix discovery or unknown output labels at deployment."""
from fractions import Fraction as F
from collections import defaultdict,Counter
from pathlib import Path
from time import perf_counter
from raw_semantic_context import ContextModel,fast_contexts
from raw_semantic_launch_world import KINDS,launch_rows,wire
from raw_record_schema import readfield,field
from raw_lexical_odds import get,put
from raw_graph_controls import RawBag,RawLookup,desc_key,feat_key
from binary_composition_learning import decode
from weighted_composition_chart import Weighted,WeightedRules
from weighted_success_composition import WSC,WSCChart
from grouped_composition_learner import exact_laws
from graphlog_assay import path_stats,features
class Semantic:
 def __init__(self,z):
  assert z[:4]==b'SMP1';p=4;B,p=readfield(z,p);C,p=readfield(z,p);s,p=readfield(z,p);self.kind={v:k for k,v in KINDS.items()}[z[p]];p+=1;h,p=readfield(z,p);a,p=get(z,p);b,p=get(z,p);assert p==len(z)and a>0 and b>0
  self.base=B;self.C=ContextModel.read(C);self.s=s;self.head=h;self.gate=a,b;self.bytes=len(z)
  if self.kind in ('prior','rowless','unweighted'):
   self.M=decode(h);self.S=self.M.symbols
  elif self.kind=='weighted':
   self.M=Weighted.read(h);self.S=self.M.model.symbols
  elif self.kind=='weighted_success':
   self.M=WSC.read(h);self.S=self.M.W.model.symbols
  elif self.kind=='bag':
   self.M=RawBag.read(h);self.S=tuple(y[:-len(s)]if s else y for y in self.M.Y)
  elif self.kind=='lookup':
   self.M=RawLookup.read(h);self.S=tuple(y[:-len(s)]if s else y for y in self.M.Y)
  self.A=tuple(y+s for y in self.S);assert len(set(self.A))==len(self.A)
  self.sid={s:i for i,s in enumerate(self.S)}
 def contexts(self,raw,deadline=float('inf')):
  E,complete=fast_contexts(raw,self.C,self.C.gap,deadline)
  if not complete:return None,dict(status='unresolved context compile')
  Z=[];counts=Counter()
  for i,(e,a,b)in E:
   if perf_counter()>=deadline:return None,dict(status='unresolved descriptor compile')
   G=tuple((u,v,self.sid.get(l,-1))for u,v,l in e);L,_,one,pair,d=path_stats(G,a,b,None);counts['relation_OOV_context']+=int(any(j<0 for u,v,j in G))
   if d is None:counts['no_nonempty_path']+=1;continue
   Z.append((i,d,feat_key(features(G,L,pair),self.S)));counts['depth_'+str(L)]+=1
  return Z,dict(status='complete',contexts=len(E),admitted=len(Z),counts=dict(counts))
 def laws(self,Z):
  if self.kind=='prior':return [self.M.base]*len(Z)
  if self.kind in ('rowless','unweighted','weighted','weighted_success'):
   D={d:tuple([1]*len(self.S))for i,d,f in Z}
   if not D:return []
   if self.kind=='weighted':P=WeightedRules(self.M).laws(D)
   elif self.kind=='weighted_success':P={d:q[0]for d,q in WSCChart(self.M).laws(D).items()}
   else:P,_=exact_laws(self.M,D)
   return [P[d]for i,d,f in Z]
  if self.kind=='bag':return [self.M.predict(f)for i,d,f in Z]
  return [self.M.predict(desc_key(d,self.S))for i,d,f in Z]
 def compile(self,raw,deadline=float('inf')):
  Z,meta=self.contexts(raw,deadline)
  if Z is None:return None,meta
  Q=self.laws(Z);R=launch_rows(raw,Z,self.A,Q);return wire(R),dict(meta,active=len(R),matched=sum(bool(T)for i,T in R),events=sum(len(T)for i,T in R))
def base_params(B):
 assert B[:4]==b'AIPC';p=4;w,p=readfield(B,p);K,p=get(B,p);a,p=get(B,p);b,p=get(B,p);assert p==len(B)and w[:4]==b'PPM2';d,q=get(w,4);c,q=get(w,q);assert q==len(w);return d,c,K,a,b
