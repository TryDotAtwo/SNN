"""Exact semantic reweighting bridge: Q-only native answer-class source,
proper raw surface conditioned on declared computable class.
Uses finite stopped transducer projection and exact raw conditional source.
No task target or answer supplied to the deployed native source.
"""
from fractions import Fraction as F
from collections import defaultdict,deque,Counter
import pretrain_native_fresh_lexical_20261231 as L
import pretrain_native_lexical_resolvent_20261231 as R
from semantic_bayes import normalize,aggregate,reverse,compose,Limit,signed_integer_observer

def restrict_forward(S,T,y,max_states=None,max_scc=None,validated=False):
 """Raw source conditioned on T(raw)==y, preserving RAW edge label.
 T is total unique-run finite transducer, output may be chunks/epsilon.
 Accepted raw path weights are B probabilities, not semantic heuristics.
 """
 y=bytes(y)
 if not validated:T.validate(max_states)
 K={};A=[];D=[];stop=[];todo=deque()
 def state(k):
  if k not in K:
   if max_states is not None and len(K)>=max_states:raise Limit('class product cap')
   K[k]=len(K);A.append(F(0));D.append([]);stop.append(F(0));todo.append(k)
  return K[k]
 for s,a in enumerate(S.alpha):
  if a:
   for t in T.starts:A[state((s,t,0))]+=a
 while todo:
  s,t,k=todo.popleft();i=K[s,t,k]
  if t in T.final and y[k:]==T.final[t]:stop[i]+=S.stop[s]
  for x,j,p in S.edges[s]:
   if p:
    for u,w in T.rows[t].get(x,()):
     if y.startswith(w,k):
      z=k+len(w)
      D[i].append((bytes([x]),state((j,u,z)),p))
 G=aggregate(D)
 if not (R.reachable(G,A)&R.productive(G,stop)):return F(0),None,dict(product_states=len(K))
 alpha,e,rows,Z,meta=normalize(A,stop,D,max_scc);assert 0<Z<=1
 Q=L.Source(alpha,e,tuple(tuple((w[0],j,p)for w,j,p in row)for row in rows))
 return Z,Q,dict(product_states=len(K),**meta)
def condition(S,T,y,*,reversed_input=False,max_states=None,max_scc=None,validated=False,reverse_B=None):
 """Exact full raw law conditioned on one chosen semantic class.
 If transducer reads reversal, condition reverse source then reverse
 accepted RAW byte source back. Zero-support returns explicit None.
 """
 X=reverse_B if reverse_B is not None else(S if not reversed_input else reverse(S,max_scc)[0])
 Z,Q,m=restrict_forward(X,T,y,max_states,max_scc,validated)
 if Q is not None and reversed_input:Q,_=reverse(Q,max_scc)
 return Z,Q,m
def mixture(parts):
 """Direct sum of proper raw sources with positive rational priors."""
 assert sum((p for p,S in parts),F(0))==1 and all(p>=0 for p,S in parts)
 A=[];E=[];S0=[]
 for p,S in parts:
  if not p:continue
  k=len(A);A.extend(p*x for x in S.alpha);E.extend(S.stop)
  S0.extend(tuple((x,j+k,w)for x,j,w in row)for row in S.edges)
 return L.Source(tuple(A),tuple(E),tuple(S0))
class Reweighted:
 def __init__(self,B,T,base,classes,*,reversed_input=False,max_states=None,max_scc=None):
  """class weights are Q-only prior mass, not observed target weights.
  Invalid/impossible desired class explicitly routes its prior to raw B.
  """
  base=F(base);classes={bytes(y):F(p)for y,p in classes.items()if p}
  assert base>=0 and all(x>0 for x in classes.values()) and base+sum(classes.values(),F(0))==1
  T.validate(max_states);self.B=B;self.T=T;self.reversed_input=reversed_input
  self.base=base;self.weights={};self.Z={};self.stats={};self.fallback={};parts=[]
  X=reverse(B,max_scc)[0]if reversed_input else B
  for y,p in classes.items():
   z,Q,meta=condition(B,T,y,reversed_input=reversed_input,max_states=max_states,max_scc=max_scc,validated=True,reverse_B=X)
   self.stats[y]=meta
   if not z:self.base+=p;self.fallback[y]=p;continue
   self.Z[y]=z;self.weights[y]=p;parts.append((p,Q))
  parts.insert(0,(self.base,B));self.raw=mixture(parts)
 def ratio(self,y):
  # Valid for every raw w in class y with B(w)>0.
  return self.base+self.weights.get(y,F(0))/self.Z.get(y,F(1))
 def class_mass(self,y,base_projection):
  return self.base*base_projection.word(y)+self.weights.get(y,F(0))
def semantic_mode(base_projection,beta,boost,*,cap=None,deadline=None,key=lambda w:w):
 """Bayes mode for beta*projected_B + finite Q-only class point masses.
 Even bounded base mode can certify a boosted winner strictly above its
 unresolved outside upper; tie equality needs certified baseline mode.
 """
 beta=F(beta);boost={bytes(y):F(p)for y,p in boost.items()if p};assert beta>=0 and all(x>0 for x in boost.values())and beta+sum(boost.values(),F(0))==1
 if beta:
  b=base_projection.mode(cap=cap,deadline=deadline,key=key)
 else:b=dict(status='certified semantic mode',word=None,lower=F(0),upper=F(0),expanded=0)
 C=set(boost)
 if b['word']is not None:C.add(b['word'])
 if not C:return dict(status='unresolved semantic mixture',word=None,lower=F(0),upper=beta*b['upper'],base=b)
 def p(y):return beta*base_projection.word(y)+boost.get(y,F(0))
 y=min(C,key=lambda s:(-p(s),key(s)));v=p(y);U=beta*b['upper']
 done=b['status']=='certified semantic mode' or v>U
 return dict(status='certified semantic mixture'if done else'unresolved semantic mixture',word=y,lower=v,upper=v if done else max(v,U),base=b)
def selftest():
 from semantic_bayes import finite_source,reference
 import itertools
 T=signed_integer_observer();C=Counter()
 D={b'x 3':F(8,10),b'long +002 ':F(1,10),b'y 2\n':F(1,10)}
 B=finite_source(D);V,_=reverse(B);Z,_=compose(V,T)
 # Actual Q-only computation of selected class, no target reference input.
 q=(1,1);y=str(q[0]+q[1]).encode()[::-1]
 M=Reweighted(B,T,F(1,2),{y:F(1,2)},reversed_input=True)
 assert M.Z[y]==F(1,5)and M.class_mass(y,Z)==F(3,5)
 for w,p in D.items():assert M.raw.word(w)==p*M.ratio(reference(w));C['full_raw_ratio']+=1
 assert M.raw.word(b'long +002 ')/M.raw.word(b'y 2\n')==1
 C['surface_invariance']=1
 P=semantic_mode(Z,M.base,M.weights,key=lambda w:w[::-1]);assert P['word']==y and P['lower']==F(3,5);C['semantic_mode']=1
 U=Reweighted(B,T,F(1,2),{b'9':F(1,2)},reversed_input=True)
 assert U.fallback=={b'9':F(1,2)}and U.base==1 and all(U.raw.word(w)==p for w,p in D.items());C['unsupported_fallback']=1
 # Native prior point alone can dominate unresolved raw base mode upper,
 # avoid the full baseline search if strictly certified.
 P=semantic_mode(Z,F(1,4),{y:F(3,4)},cap=0);assert P['status']=='certified semantic mixture'and P['word']==y;C['bounded_base_decision']=1
 P=semantic_mode(Z,F(9,10),{y:F(1,10)},cap=0);assert P['status']=='unresolved semantic mixture';C['unknown_mode']=1
 # Infinite raw source exact class-conditioned prefix conservation and
 # ratio identities, not finite raw output enumeration at deployment.
 X=b'01 -+';S=L.Source((F(1),),(F(1,3),),(tuple((x,0,F(2,15))for x in X),))
 V,_=reverse(S);B0,_=compose(V,T);R=Reweighted(S,T,F(3,4),{b'1':F(1,4)},reversed_input=True)
 assert R.Z[b'1']==B0.word(b'1')>0
 for n in range(4):
  for w in (bytes(x)for x in itertools.product(X,repeat=n)):
   p=S.word(w);assert R.raw.word(w)==p*R.ratio(reference(w));C['infinite_raw_ratio']+=1
 # Semantic pushforward of deployed full raw source equals prescribed mix.
 V,_=reverse(R.raw);P,_=compose(V,T)
 for y in (b'?',b'0',b'1',b'1-',b'01',b'11'):
  assert P.word(y)==R.class_mass(y,B0);C['deployed_pushforward']+=1
 return dict(C)
if __name__=='__main__':print(selftest())
