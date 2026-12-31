"""Frozen RGC1 raw schema/role/head consumer, no official graph parser."""
from raw_graph_role_fit import Role,raw_base,offprob,rawlaw
from raw_record_schema import readfield,field
from raw_lexical_odds import get,put
from graphlog_assay import path_stats,Lookup,bag_read,features,flat
from binary_composition_learning import decode,predict
from integer_composition_chart import IntegerRules
from fractions import Fraction as F
from collections import Counter
from raw_graph_controls import RawLookup,RawBag,desc_key,feat_key
class RawGraph:
 def __init__(self,z):
  assert z[:4]==b'RGC1';p=4;r,p=readfield(z,p);self.role=Role.read(r);o,p=readfield(z,p);h,p=readfield(z,p);assert p==len(z)
  self.off=o;assert o[:4]==b'OFF1';n,k=get(o,4);C={}
  for _ in range(n):y,k=readfield(o,k);c,k=get(o,k);assert y not in C and c>0;C[y]=c
  assert k==len(o);self.C=C;self.N=sum(C.values());self.h=h
  if h[:4]==b'BCA2':self.M=decode(h);self.S=self.M.symbols;self.kind='compose';self.IC=IntegerRules(self.M)
  elif h[:4]==b'FLC1':self.M=Lookup.read(h);self.S=self.M.S;self.kind='lookup'
  elif h[:4]==b'BAG1':self.M=bag_read(h);self.S=self.M.S;self.kind='bag'
  elif h[:4]==b'RFL1':self.M=RawLookup.read(h);self.S=self.M.Y;self.kind='raw_lookup'
  elif h[:4]==b'RBG1':self.M=RawBag.read(h);self.S=self.M.Y;self.kind='raw_bag'
  else:raise ValueError('head')
  self.sid={w:i for i,w in enumerate(self.S)}
  self.oh,self.ot=self.role.A.get((2,0,0),(b'',b''));assert z==b'RGC1'+field(r)+field(o)+field(h)
 def law(self,source,query,kind=None,cap=None):
  z=self.role.parse(self.role.S.split(source),self.role.Q.split(query));kind=kind or self.kind
  if z is None:return None,dict(route='parse fallback',depth=None)
  e,s,t=z
  if kind in ('raw_lookup','raw_bag'):
   S=tuple(sorted({l for u,v,l in e}));I={w:j for j,w in enumerate(S)};e=tuple((u,v,I[l])for u,v,l in e);L,_,one,pair,d=path_stats(e,s,t,cap)
   if kind=='raw_lookup':q=self.M.predict(desc_key(d,S))if d is not None else None
   else:q=self.M.predict(feat_key(features(e,L,pair),S))
   return q,dict(route='head'if q is not None else'fallback',depth=L,descriptor=d)
  e=tuple((u,v,self.sid.get(l,-1))for u,v,l in e);L,_,one,pair,d=path_stats(e,s,t,cap)
  if kind in ('compose','flat','lookup')and d is None:return None,dict(route='no path/descriptor fallback',depth=L)
  if kind=='compose':q,_=self.IC.law(e,s,t)
  elif kind=='flat':q=flat(self.M,L,one,pair)
  elif kind=='lookup':q=self.M.predict(d)
  elif kind=='bag':q=self.M.predict(features(e,L,pair))
  else:raise ValueError(kind)
  assert sum(q)==1
  return q,dict(route='head',depth=L,descriptor=d)
 def prob(self,q,y):
  if q is None:return offprob(self.C,y,self.N)
  w=y if self.kind in ('raw_lookup','raw_bag')else self.role.label(y);j=self.sid.get(w,-1);return rawlaw(q[j]if j>=0 else F(0),y,self.N)
 def map_known(self,q):
  return max(sorted(self.C),key=lambda y:self.prob(q,y))
