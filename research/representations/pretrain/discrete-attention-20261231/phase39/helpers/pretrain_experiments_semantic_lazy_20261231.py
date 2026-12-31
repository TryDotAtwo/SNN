"""General exact-prefix fallback for any computable semantic projection.
No finite-state projection assumption, anytime class bounds, no target oracle
at deployment. Exact mode only when certified; tied infinite tails unknown.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from heapq import heappush,heappop
from math import prod
import time
UNRESOLVED=object()
class ProjectionLimit(Exception):pass
def mass(v):return sum(v.values(),F(0))
def enumerate_classes(oracle,project,*,beta=F(1),boost=None,cap=None,deadline=None,key=lambda x:x,constant=None):
 """oracle.initial/children exact joint raw prefix masses as Projected.
 project complete raw string -> declared class, or UNRESOLVED if its
 computation_resource limit is hit. constant(prefix,state) optional
 externally proven all-positive-continuations same-class certificate.
 """
 beta=F(beta);L=defaultdict(F,{y:F(p)for y,p in (boost or {}).items()if p})
 assert beta>=0 and all(p>0 for p in L.values())and beta+sum(L.values(),F(0))==1
 H=[];seq=0;front=beta;unknown=F(0);steps=0;peak=0
 if beta:
  v=oracle.initial();assert mass(v)==1;heappush(H,(-beta,b'',seq,v));peak=1
 def snapshot():
  R=front+unknown;assert R+sum(L.values(),F(0))==1
  if not L:return dict(status='unresolved semantic mode',word=None,lower=F(0),winner_upper=R,other_upper=R,unresolved=R,expanded=steps,peak_frontier=peak,class_lower=dict(L))
  y=min(L,key=lambda y:(-L[y],key(y)));v=L[y]
  other=max([F(0)]+[p for z,p in L.items()if z!=y])+R
  done=R==0 or v>other
  return dict(status='certified semantic mode'if done else'unresolved semantic mode',word=y,lower=v,winner_upper=v+R,other_upper=other,unresolved=R,expanded=steps,peak_frontier=peak,class_lower=dict(L))
 while True:
  z=snapshot()
  if z['status']=='certified semantic mode' or not H:return z
  if cap is not None and steps>=cap or deadline is not None and time.perf_counter()>=deadline:return z
  q,w,_,v=heappop(H);m=-q;assert m==beta*mass(v);front-=m
  if constant is not None:
   c=constant(w,v)
   if c is not None:
    assert c is not UNRESOLVED;L[c]+=m;steps+=1;continue
  stop,D=oracle.children(v);assert stop+sum((mass(s)for s in D.values()),F(0))==mass(v)
  if stop:
   try:y=project(w)
   except ProjectionLimit:y=UNRESOLVED
   if y is UNRESOLVED:unknown+=beta*stop
   else:L[y]+=beta*stop
  for x,s in D.items():
   a=beta*mass(s)
   if a:
    seq+=1;heappush(H,(-a,w+bytes([x]),seq,s));front+=a
  steps+=1;peak=max(peak,len(H))
def class_interval(z,y):
 l=z['class_lower'].get(y,F(0));return l,l+z['unresolved']
def semantic_ratio_bounds(beta,boost,Zlo,Zhi):
 """P(raw)/B(raw)=beta+boost/Z, fixed positive raw reserve.
 Zero lower class mass => unbounded upper, not fabricated finite epsilon."""
 b=F(beta);a=F(boost);lo=F(Zlo);hi=F(Zhi);assert b>0 and a>=0 and 0<=lo<=hi<=1
 if not a:return b,b
 if not hi:raise ValueError('unsupported semantic class needs declared fallback')
 return b+a/hi,b+a/lo if lo else None
def paid_interval(old,new,price_bits):
 """Independent per-row positive ratio enclosures. Exact rational product
 reference; large physical implementation can reuse signed-factor ledger.
 """
 assert len(old)==len(new)and price_bits>=0
 lo=F(1);hi=F(1)
 for (a,b),(c,d) in zip(old,new):
  assert a>0 and c>0
  lo*=c/b if b is not None else F(0)
  if hi is not None:hi=hi*d/a if d is not None else None
 fee=1<<price_bits
 return 'accept certified'if lo>fee else'reject certified'if hi is not None and hi<=fee else'unresolved',lo,hi
def selftest():
 from semantic_bayes import finite_source,Projected,reference
 import pretrain_native_fresh_lexical_20261231 as L
 D={b'x 3':F(2,5),b'long +002 ':F(3,10),b'y 2\n':F(3,10)}
 S=finite_source(D)
 def O(S):return Projected(S.alpha,S.stop,tuple(tuple((bytes([x]),j,p)for x,j,p in row)for row in S.edges))
 T=O(S);C=Counter()
 z=enumerate_classes(T,reference,cap=1000);assert z['status']=='certified semantic mode'and z['word']==b'2'and z['lower']>=F(3,5)-z['unresolved'];C['finite_mode']=1
 for k in range(10):
  z=enumerate_classes(T,reference,cap=k)
  for y,p in ((b'2',F(3,5)),(b'3',F(2,5))):
   lo,hi=class_interval(z,y);assert lo<=p<=hi;C['finite_partial_bounds']+=1
  if z['status']=='certified semantic mode':assert z['word']==b'2'
 S=L.Source((F(1),),(F(3,4),),(((ord('a'),0,F(1,8)),(ord('b'),0,F(1,8))),));T=O(S)
 # Arbitrary computable palindrome membership is not regular for this
 # alphabet; a certificate can still close without a finite transducer.
 z=enumerate_classes(T,lambda w:b'pal'if w==w[::-1]else b'other',cap=1)
 assert z['status']=='certified semantic mode'and z['word']==b'pal'and z['lower']==F(3,4);C['nonregular_projection']=1
 z=enumerate_classes(T,lambda w:UNRESOLVED,cap=1);assert z['unresolved']==1 and z['status']=='unresolved semantic mode';C['projection_resource_unknown']=1
 z=enumerate_classes(T,lambda w:w,beta=F(1,5),boost={b'x':F(4,5)},cap=0)
 assert z['status']=='certified semantic mode'and z['word']==b'x';C['native_boost_bound']=1
 a=semantic_ratio_bounds(F(1,2),F(1,2),F(1,8),F(1,4));assert a==(F(5,2),F(9,2))
 assert paid_interval([(F(1),F(1))],[a],1)[0]=='accept certified'
 assert paid_interval([(F(1),F(1))],[a],3)[0]=='reject certified'
 assert paid_interval([(F(1),F(1))],[a],2)[0]=='unresolved';C['paid_interval']=3
 return dict(C)
if __name__=='__main__':print(selftest())
