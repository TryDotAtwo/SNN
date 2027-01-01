"""Exact free byte/STOP observer for actual JQG2 whole-query mixture.
The old causal JML observer advances on EVERY observed symbol. Query
providers use strictly prior completed raw source; finite witness law
has actual prefix/STOP counts, no target length/answer. Chooses bounded
trie when actual support/output geometry admits, exact prefix count or
complete binding replay otherwise. JXQ1 preserves actual old JXS1 state.
"""
from contextlib import closing
from fractions import Fraction as F
from causal_native_package import Reader as Code,u,blob,finish
from phase234_query_library import decode as decode_query
from phase194_joint_local import read_local
from role_capture_local import LocalReader,STOP
from joint_latent_parse import Limits as ProviderLimits,Refused as ProviderRefused
from predictive_state_operations import Refused
from causal_join_emitter import View
from query_prefix_count import pref_inverse,restricted_count

class Node:
 def __init__(self):self.n=0;self.stop=0;self.child={}

class Expert:
 def __init__(self,R,V):
  self.R=R;self.V=V;self.L=V.L;self.n=R.count(V);self.root=None;self.cells=0
  if not self.n:return
  # Certified upper on materialized prefix geometry for anchored
  # render. Arbitrary operation uses exact on-demand binding replay.
  if R.render.op is None:
   M={}
   for a in R.atoms:
    with V.projected(a.route,tuple(r for r,v in a.columns))as Q:
     for row in Q:
      for (_,v),w in zip(a.columns,row):M[v]=max(M.get(v,0),len(w))
   nmax=sum(map(len,R.render.anchors))+sum(M.get(v,0)for v in R.render.variables)
   need=4+4*self.n*(nmax+1)
   if need<=self.L.cells-self.L.live:
    self.L.take(need);self.cells=need;root=Node();count=0
    try:
     with closing(R.assignments(V)) as Z:
      for z in Z:
       w=R.render.apply(z,V.bank,V.L);node=root;node.n+=1
       self.L.charge(1+len(w))
       for b in w:
        if b not in node.child:node.child[b]=Node()
        node=node.child[b];node.n+=1
       node.stop+=1;count+=1
     if count!=self.n:raise ArithmeticError('actual complete binding extent')
     self.root=root
    except ProviderRefused as ex:
     self.L.release(self.cells);self.cells=0
     if str(ex)!="retained vector cells":raise
    except BaseException:
     self.L.release(self.cells);self.cells=0;raise
 def close(self):
  if self.cells:self.L.release(self.cells);self.cells=0
  self.root=None
 def prefix(self,p,stop=False):
  if not self.n:return 0
  if self.root is not None:
   self.L.charge();q=self.root
   for b in p:
    self.L.charge();q=q.child.get(b)
    if q is None:return 0
   return q.stop if stop else q.n
  if stop:return self.R.counts(self.V,p)[1]
  if self.R.render.op is None:
   try:return sum(restricted_count(self.R,self.V,E,P)for E,P in pref_inverse(self.R.render,p,self.L))
   except ProviderRefused as ex:
    if str(ex)!="retained vector cells":raise
  # Exact general fallback, not a partial prefix probability.
  n=0
  with closing(self.R.assignments(self.V)) as Z:
   for z in Z:n+=self.R.render.apply(z,self.V.bank,self.L).startswith(p)
  return n
 def next(self,p,y):return self.prefix(p,True)if y==STOP else self.prefix(p+bytes((y,)))

class QueryLibraryReader:
 def __init__(self,cp,L,*,old=None,provider_cells=4000000):
  self.cp=bytes(cp);self.oldcp,self.bank,self.G,self.recipes,self.w=decode_query(cp);jml,self.answer=read_local(self.oldcp);self.L=L;self.old=LocalReader(jml,L,external=len(cp))if old is None else old;self.source=bytearray();self.qprefix=bytearray();self.experts=();self.V=None;self.provider_cells=provider_cells;self.oldmass=F(0);self.trie_routes=0;self.direct_routes=0;self.provider_frames=0;self.poison=False;self.provider_work=0
  if not isinstance(self.old,LocalReader) or self.old.cp!=jml or self.old.L is not L:raise ValueError("actual same old input reader")
  if self.old.phase!=0:raise ValueError('complete source boundary reader initialization')
  self.external=self.old.R.external+(0 if old is None else len(cp));self.old.R.external=self.external
 @property
 def phase(self):return self.old.phase
 def open_query(self):
  from time import perf_counter
  self.L.check();remaining=self.L.end-perf_counter()
  if remaining<=0:raise Refused("actual query provider deadline")
  L0=ProviderLimits(self.L.work-self.L.n,self.provider_cells,remaining,bits=self.L.bits);E=[];c=self.w[0];V=None
  self.old.R.ready();self.L.check(0,len(self.source),"actual provider source copy");self.old.R.external+=len(self.source)
  try:
   V=View(self.G,self.bank,((0,bytes(self.source)),),1,L0,cache_cells=self.provider_cells);
   for r,t in zip(self.recipes,self.w[1:]):
    e=Expert(r,V)
    if e.n:E.append((e,t));self.trie_routes+=e.root is not None;self.direct_routes+=e.root is None
    else:e.close();c+=t
  except BaseException:
   for e,t in E:e.close()
   if V is not None:V.close()
   self.provider_work+=L0.used;self.L.check(L0.used,kind="actual rejected provider build");raise
  try:self.L.check(L0.used,kind="actual query provider build")
  except BaseException:
   for e,t in E:e.close()
   V.close();raise
  self.provider_work+=L0.used;self.V=V;self.experts=tuple(E);self.oldmass=F(c);self.qprefix.clear();self.provider_frames+=1
 def close_query(self):
  for e,t in self.experts:e.close()
  if self.V is not None:self.V.close()
  self.experts=();self.V=None;self.oldmass=F(0);self.qprefix.clear();self.source.clear();self.old.R.external=self.external
 def provider(self,f):
  if self.poison:raise Refused("actual query library fail-stop")
  if self.V is None:return f()
  L0=self.V.L;n=L0.used;L0.work=n+self.L.work-self.L.n
  try:return f()
  finally:
   d=L0.used-n;self.provider_work+=d;self.L.check(d,kind="actual query provider evaluation")
 def denominator(self):
  p=bytes(self.qprefix);z=self.oldmass
  for e,t in self.experts:z+=F(t*self.provider(lambda:e.prefix(p)),e.n)
  if z<=0:raise ArithmeticError('positive old whole-query reserve')
  return z
 def dynamic(self,y):
  p=bytes(self.qprefix);return sum((F(t*self.provider(lambda:e.next(p,y)),e.n)for e,t in self.experts),F(0))
 def close(self):
  """Release provider; wrapper and owned old observer become unusable."""
  self.close_query();self.poison=True;self.old.R.poison=True
 def probability(self,y):
  if type(y)is not int or not 0<=y<=STOP:raise ValueError("actual byte or STOP")
  if self.poison:raise Refused("actual query library fail-stop")
  if self.phase==0:return self.old.probability(y)
  z=self.denominator();return self.L.q((self.oldmass*self.old.probability(y)+self.dynamic(y))/z)
 def law(self):
  if self.poison:raise Refused("actual query library fail-stop")
  if self.phase==0:return self.old.law()
  z=self.denominator();A=self.old.law();Q=tuple(self.L.q((self.oldmass*p+self.dynamic(y))/z)for y,p in enumerate(A))
  if sum(Q)!=1 or min(Q)<0:raise ArithmeticError('actual normalized query library row')
  return Q
 def observe(self,y):
  if type(y)is not int or not 0<=y<=STOP:raise ValueError("actual byte or STOP")
  if self.poison:raise Refused("actual query library fail-stop")
  try:return self._observe(y)
  except BaseException:self.poison=True;raise
 def _observe(self,y):
  self.old.R.ready();self.L.check(0,1,"actual query library raw history")
  self.old.R.external=self.external+len(self.source)+len(self.qprefix)+(len(self.source)if self.V is not None else 0)+(y!=STOP)
  if self.phase==0:
   p=self.old.observe(y)
   if y==STOP:self.open_query()
   else:self.source.append(y)
   return p
  z=self.denominator();d=self.dynamic(y);b=self.old.probability(y);p=self.L.q((self.oldmass*b+d)/z);m=self.L.mul(self.oldmass,b)if y!=STOP else F(0)
  if self.old.observe(y)!=b:raise ArithmeticError("actual old next probability mismatch")
  if y==STOP:self.close_query()
  else:self.oldmass=m;self.qprefix.append(y)
  return p

def reframe(cp,old_state):
 old,_,_,_,_=decode_query(cp);R=Code(old_state)
 if R.raw(4)!=b'JXS1'or R.blob()!=old:raise ValueError('actual matching old checkpoint')
 n=R.uint();p=R.blob();r=R.blob();finish(R,b'JXS1'+blob(old)+u(n)+blob(p)+blob(r));return b'JXQ1'+blob(cp)+u(n)+blob(p)+blob(r)
def restore(w,L,provider_cells=4000000):
 R=Code(w)
 if R.raw(4)!=b'JXQ1':raise ValueError('actual query library trained checkpoint')
 cp=R.blob();old,_,_,_,_=decode_query(cp);n=R.uint();p=R.blob();r=R.blob();s=b'JXS1'+blob(old)+u(n)+blob(p)+blob(r);finish(R,reframe(cp,s))
 from joint_trained_state import decode,restore_input
 S=decode(s,L);X,A=restore_input(S,L);return QueryLibraryReader(cp,L,old=X,provider_cells=provider_cells),S,A,s
