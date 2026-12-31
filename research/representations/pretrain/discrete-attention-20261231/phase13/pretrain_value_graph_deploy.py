"""Streaming deployment for two learned memory layers over canonical frozen arithmetic/base model. Every predictor sees raw prefix only; result and operand handles have to be observed before adding a verified record. Frozen ablations return proper laws too."""
import math
from gsm_arithmetic_deploy import unpackbase,unpackgrammar
from pretrain_value_graph import Records,Types,History,Graph
from pretrain_value_selector import action
from pretrain_value_graph_select import tree,label
from pretrain_value_deploy import Memory,bounds
from pretrain_value_run_law import DIG,Run
def demands(root):
 out=[set(),set()]
 def visit(node):
  if isinstance(node,dict):
   for kid in node.values():visit(kid)
  elif node is not None:
   typ,k,_=node;t=k//2;out[typ-1].add(((t%6)//2,t//6))
 visit(root);return out
class LimitedGraph(Graph):
 def __init__(self,labels,need):
  super().__init__(labels);self.need=need
 def insert(self,rec,rawtype,serial):
  self.serial=serial
  if not self.need:return
  tag=self.labels(rawtype)
  for i,x in enumerate(rec):
   for key in (0,tag):
    if (i,key) in self.need:self.by.setdefault((i,x),{})[key]=(rec,serial)
class Model:
 def __init__(self,background,grammar,previous,graph,mode='trained'):
  if mode not in ('trained','replace_verified_with_raw','suppress_older_verified'):raise ValueError('mode')
  b,o=unpackbase(background);t,self.rules=unpackgrammar(grammar);assert t==o
  self.prev=previous;self.tree=tree(graph);self.p=Records(b,o,self.rules);self.labels=Types(self.rules);self.mode=mode;self.need=demands(self.tree)
  if mode=='replace_verified_with_raw':self.need=[self.need[0]|self.need[1],set()]
  self.reset()
 def reset(self):
  self.p.reset();self.m=Memory(self.prev);self.r=Run();self.g=History(self.labels);self.g.graphs=[LimitedGraph(self.labels,n) for n in self.need];self.gap=bytearray();self.val=bytearray();self.last_raw=b'';self.last_produced=b'';self.cache=None;self.current=None
 def source(self):
  if self.current is not None:return self.current
  q=label(self.tree,self.gap)
  if q is None:self.current=(b'',0.);return self.current
  code,j=q;b=code&1;k=code>>1
  if self.mode=='replace_verified_with_raw':b=0
  w,step=self.g.graphs[b].lookup((self.last_raw,self.last_produced),k)
  if self.mode=='suppress_older_verified' and b==1 and step>=0 and step!=self.g.prodid:w=b''
  self.current=(w,j/256 if w else 0.);return self.current
 def _v(self):
  if self.cache is None:
   b=self.p.vec();old=self.m.vec(b);w,a=self.source();self.cache=(b,old,self.r.vec(old,w,a))
  return self.cache
 def probabilities(self):return list(self._v()[2])
 def greedy(self):return max(range(256),key=self._v()[2].__getitem__)
 def observe(self,x):
  if not isinstance(x,int) or not 0<=x<=255:raise ValueError('byte expected')
  if self.cache is None:b=self.p.vec();old=self.m.vec(b)
  else:b,old,z=self.cache
  w,a=self.source();p=self.r.observe(x,old,w,a);self.m.observe(x,b)
  if x in DIG:self.val.append(x)
  else:
   if self.val:
    self.last_raw=bytes(self.val);self.g.raw(self.last_raw,bytes(self.gap));self.val.clear();self.gap.clear()
   self.gap.append(x)
  self.p.observe(x)
  if self.p.ready is not None:
   self.last_produced=self.p.ready
   if self.m.nop:self.m.ops.append(self.p.ready)
   _,token=self.p.recordlog.pop();self.g.producer(token)
  self.p.events.clear();self.cache=None;self.current=None
  return math.log(p)
 def logp(self,raw):self.reset();return math.fsum(self.observe(x) for x in raw)
