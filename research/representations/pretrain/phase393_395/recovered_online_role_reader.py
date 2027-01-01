"""Exact reference autoregressive reader of the RCR1 positive grammar.
Single field mixture posterior; finite epsilon closure, raw fresh byte
law and private END probability, pending literal/atom and delimiter
cursor, causal raw-completed-block provider. No future target required.
A reference, not a claim of native throughput.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from recovered_portable_role_checkpoint import restore,advance
from recovered_causal_role_grammar import Bank,Adaptive,Grammar
from recovered_ppm_reader import STOP,Reader as PPMReader,Model as PPMModel
from causal_native_package import Reader,blob,finish
from pathlib import Path

class Online:
 def __init__(self,cp,P,g,C,ri,ro):
  self.valid=True;self.cp=cp;self.P=P;self.M=Adaptive(g.G);self.M.rows=g.rows;self.M.atoms=g.atoms;self.M.reserve=g.reserve;self.M.total=g.total;self.M.trie=g.trie;self.M.counts=Counter(dict(g.atoms));self.B=Bank(g.G,ri,ro,0);self.B.C=defaultdict(Counter,{x:Counter(v)for x,v in C.items()});self.B.N=Counter({x:sum(v.values())for x,v in C.items()});r=Reader(cp);r.raw(4);old=r.blob();mode=r.uint();assert mode==0 and (r.uint(),r.uint())==ri and(r.uint(),r.uint())==ro;finish(r,cp);r=Reader(old);r.raw(4);r.blob();r.blob();self.lam=F(r.uint(),r.uint());finish(r,old);self.ro=ro;self.start()
 @classmethod
 def read(cls,z):return cls(*restore(z))
 def start(self):
  self.j=self.P.phase;self.raw=bytearray();self.partial=bytearray();self.ds={self.M.G.tok.words[x][0]for x in(self.M.G.source_delims if self.j==0 else self.M.G.query_delims)};assert not self.M.G.tok.merges
  if self.j==0:self.B.frame()
  self.W={('old',):1-self.lam,('start',):self.lam};self.ops=[]
  for T in self.M.G.templates:
   A=[]
   for k,a in enumerate(T.anchors):
    if k:A.append(None)
    A.append(a)
   self.ops.append(tuple(A))
 def _closure(self):
  Q=defaultdict(F);t,d=self.M.rows[self.j];den=sum(t);sd=sum(d)
  DW=tuple(self.M.G.tok.words[x]for x in (self.M.G.source_delims if self.j==0 else self.M.G.query_delims));ctx=self.B.context();R=self.B.C.get(ctx,Counter());N=self.B.N[ctx] if ctx is not None else 0
  # Epsilon edges terminate: every empty output advances op; a second
  # root start comes only after the nonempty structural delimiter.
  def add(s,p):
   if not p:return
   tag=s[0]
   if tag=='start':
    for k,n in enumerate(t):add(('op',k,0),p*F(n,den))
   elif tag=='op':
    _,k,h=s;A=self.ops[k]
    if h==len(A):
     Q[('stop',)]+=p*F(d[0],sd)
     for a,n in zip(DW,d[1:]):add(('lit',a,('start',)),p*F(n,sd))
    elif A[h] is not None:add(('lit',A[h],('op',k,h+1)),p)
    else:
     # Each actual capture launch freezes its selected distribution.
     # Fresh ongoing state has no reweight on later observed cuts.
     extra=(k,h//2)==self.ro and N>0;scale=F(1,N+1)if extra else F(1)
     add(('fresh',k,h),p*scale*F(self.M.reserve,self.M.total))
     for w,n in self.M.atoms:add(('lit',w,('op',k,h+1)),p*scale*F(n,self.M.total))
     if extra:
      for w,n in R.items():add(('lit',w,('op',k,h+1)),p*F(n,N+1))
   elif tag=='fresh':
    _,k,h=s;add(('op',k,h+1),p/2);Q[('femit',k,h)]+=p/2
   elif tag=='lit' and not s[1]:add(s[2],p)
   else:Q[s]+=p
  for s,p in self.W.items():add(s,p)
  assert sum(Q.values())==1;return Q
 def prepare(self):
  if not self.valid:raise RuntimeError("invalidated online state")
  Q=self._closure();P=self.P.law();h=P[STOP];q=tuple(a/(1-h)for a in P[:STOP]);law=[F(0)]*257
  for s,p in Q.items():
   if s[0]=='old':
    for i,a in enumerate(P):law[i]+=p*a
   elif s[0]=='femit':
    for i,a in enumerate(q):law[i]+=p*a
   elif s[0]=='stop':law[STOP]+=p
   elif s[0]=='lit':law[s[1][0]]+=p
   else:raise ArithmeticError('invalid emitting state')
  assert all(p>0 for p in law) and sum(law)==1;return Q,P,q,tuple(law)
 def law(self):return self.prepare()[-1]
 def observe(self,y):
  if not self.valid or type(y)is not int or not 0<=y<=STOP:raise ValueError("actual valid raw byte/STOP")
  try:return self._observe(y)
  except BaseException:self.valid=False;raise
 def _observe(self,y):
  Q,P,q,L=self.prepare();z=L[y];W=defaultdict(F)
  for s,p in Q.items():
   if s[0]=='old':
    if y!=STOP:W[s]+=p*P[y]/z
   elif s[0]=='femit':
    if y!=STOP:W[('fresh',s[1],s[2])]+=p*q[y]/z
   elif s[0]=='lit' and y==s[1][0]:W[('lit',s[1][1:],s[2])]+=p/z
  assert self.P.observe(y)==P[y]
  if y==STOP:
   self.B.complete(bytes(self.partial));self.M.update(bytes(self.raw),self.j);self.start()
  else:
   assert sum(W.values())==1;self.W=dict(W);self.raw.append(y)
   if y in self.ds:self.B.complete(bytes(self.partial));self.partial.clear()
   else:self.partial.append(y)
  return z
