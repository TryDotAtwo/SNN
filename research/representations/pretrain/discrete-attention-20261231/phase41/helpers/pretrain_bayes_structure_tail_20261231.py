"""Lazy exact prefix-free architectural Bayes grammar and robust consumer.

Finite pre-data bit parser, invalid/cap leaves use declared fallback law.
Fair bitstream prior is proper without data-dependent library normalization.
Unknown architecture subtrees retain exact Kraft mass and certified evidence
upper; activating one model always replays the observed history.
"""
from fractions import Fraction as F
from collections import defaultdict
from bayes_structure_equiv import View,Work,Limit
from bayes_structure_mix import tail_greedy

def mass(prefix):return F(1,1<<len(prefix))
def valid_prefix(prefix):return isinstance(prefix,str)and all(x in"01"for x in prefix)

def conditional_box(active_joint,tail_upper):
 a=tuple(map(F,active_joint));E=sum(a);T=F(tail_upper)
 if not a or min(a)<0 or T<0 or not E+T:raise ValueError("nonempty evidence")
 # Exact sharp for arbitrary unknown tail joint vector, nonnegative sum<=T.
 if len(a)==1:return dict(lower=(F(1),),upper=(F(1),),envelope=(F(1),),regret_ratio=F(1),known=E,tail=T,greedy=0)
 lo=tuple(x/(E+T)for x in a)
 hi=tuple((x+T)/(E+T)for x in a)
 C=sum(hi);q=tuple(x/C for x in hi)
 return dict(lower=lo,upper=hi,envelope=q,regret_ratio=C,known=E,tail=T,
             greedy=tail_greedy(a,T))
def min_cover(cells,target,*,max_units=None):
 """Minimum sum declared full-resolution costs to guarantee *residual
 upper mass* <= target. Each cell (ID, nonnegative mass_upper, cost).
 No prior over observations. Cost units caller-defined/additive serial
 resolution; shared preparation requires joint cost model, not this DP.
 """
 c=tuple((i,F(u),F(w))for i,u,w in cells);T=sum(u for i,u,w in c);a=F(target)
 if a<0 or any(u<0 or w<0 for i,u,w in c)or len({i for i,u,w in c})!=len(c):raise ValueError("cover")
 need=max(F(0),T-a);W=Work(max_units);P=[(F(0),F(0),())];complete=True
 try:
  for i,u,w in c:
   W.spend(len(P));cand=P+[(x+w,min(need,m+u),p+(i,))for x,m,p in P]
   # At no larger cost, no smaller resolved upper mass dominates.
   cand.sort(key=lambda v:(v[0],-v[1]));Q=[];best=F(-1)
   for x,m,p in cand:
    if m>best:Q.append((x,m,p));best=m
   P=Q
 except Limit:complete=False
 z=next(((x,p)for x,m,p in P if m>=need),None)
 return dict(plan=None if z is None else z[1],cost=None if z is None else z[0],complete=complete,
  frontier=len(P),work=W.used,required=need)

class LazyPrior:
 """Callback parser(prefix)-> ('branch',None) or ('leaf', key, fresh View)
 or ('invalid',None). Domain defined before any observations.
 Reusing key requires exact SAME initial law, not current q equivalence.
 upper(prefix, history) bounds likelihood of EVERY architecture under prefix,
 including fallback. Raw history/tape retention charged separately.
 """
 def __init__(self,A,max_depth,parser,fallback,upper=None):
  if A<1 or max_depth<0:raise ValueError("grammar")
  self.A=A;self.depth=max_depth;self.parser=parser;self.fallback=fallback
  self.upper=upper or(lambda p,h:F(1));self.history=[]
  self.pending={""};self.active={};self.ledger=defaultdict(int)
 def invariant(self):
  p=tuple(sorted(self.pending))
  if any(not valid_prefix(x)or len(x)>self.depth for x in p)or any(b.startswith(a)for a,b in zip(p,p[1:])):raise AssertionError("prefix cells")
  z=sum(mass(x)for x in p)+sum(w for w,v,e in self.active.values())
  if z!=1:raise AssertionError("Kraft partition")
 def expand(self,prefix,*,max_units=None):
  if prefix not in self.pending:raise ValueError("not pending")
  W=Work(max_units)
  try:
   W.spend(1);z=self.parser(prefix)
   if z[0]=="branch"and len(prefix)<self.depth:
    self.pending.remove(prefix);self.pending.update((prefix+"0",prefix+"1"));self.invariant();self.ledger["split"]+=1
    return dict(status="split",work=W.used)
   if z[0]=="leaf":_,key,v=z
   elif z[0] in("invalid","branch"):key,v=self.fallback()
   else:raise ValueError("parser")
   # Existing identical INITIAL code law has same full-prefix evidence,
   # not just matching current state; combine exact prior mass.
   if key in self.active:
    w,u,e=self.active[key];self.active[key]=(w+mass(prefix),u,e)
   else:
    if v.A!=self.A:raise ValueError("alphabet")
    # Abstract per-component full alphabet vector replay cells; caller
    # charges construction/provider state, exact limb costs, parser itself.
    W.spend(len(self.history)*self.A)
    u=v.copy();e=F(1)
    for y in self.history:e*=u.law()[y];u.observe(y)
    self.active[key]=(mass(prefix),u,e);self.ledger["replayed_bytes"]+=len(self.history)
   self.pending.remove(prefix);self.invariant();self.ledger["activated_leaves"]+=1
   return dict(status="activated",work=W.used)
  except Limit:return dict(status="deferred",work=W.used)
 def observe(self,y):
  if not 0<=y<self.A:raise ValueError("symbol")
  for k,(w,v,e)in self.active.items():
   a=v.law()[y];v.observe(y);self.active[k]=(w,v,e*a)
  self.ledger["active_updates"]+=len(self.active);self.history.append(y)
 def bounds(self):
  a=[F(0)]*self.A
  for w,v,e in self.active.values():
   for y,p in enumerate(v.law()):a[y]+=w*e*p
  u={}
  h=tuple(self.history)
  for p in self.pending:
   q=F(self.upper(p,h))
   if not 0<=q<=1:raise ValueError("likelihood cap")
   u[p]=mass(p)*q
  T=sum(u.values());E=sum(a)
  # If a proved zero has exhausted all possible evidence, actual observed
  # history is impossible. Positive providers avoid this on legal stream.
  z=conditional_box(a,T);z.update(active_joint=tuple(a),tail_cells=u,
    active_prior=sum(w for w,v,e in self.active.values()),pending_prior=sum(mass(p)for p in self.pending))
  return z
