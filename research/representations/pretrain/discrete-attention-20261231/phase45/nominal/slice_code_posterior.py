"""Exact countably infinite slice-program code-prior mass for a fixed query.
This is a declared prefix-payload prior, not empirical confidence or byte-MDL.
"""
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache
from nominal_slice import emit,inside,bitcode,execute
import time

def gamma_mass(k):
 return F(1,1<<(2*((k+1).bit_length()-1)+1))
def gamma_tail(M):
 u=M+1;b=u.bit_length()-1
 return F((1<<(b+1))-u,1<<(2*b+1))+F(1,1<<(b+1))

class ResourceStop(Exception):pass
def posterior(instances,query,ref,deadline=None,state_cap=None):
 X=tuple((tuple(y),tuple(C))for y,C in instances);Q=tuple(query);ref=tuple(ref)
 assert X and all(len(C)==len(Q)for y,C in X)
 goal=tuple(len(y)for y,C in X);M={};offered=0;states=0;transitions=0
 def check():
  if deadline is not None and time.perf_counter()>=deadline:raise ResourceStop()
 try:
  for c in range(len(Q)):
   m=max(len(Q[c]),*(len(C[c])for y,C in X))
   ep=tuple((base,k,gamma_mass(k)if k<m else gamma_tail(m))for base in range(2)for k in range(m+1))
   assert sum(w for b,k,w in ep)==2
   for ab,ak,w in ep:
    for bb,bk,z in ep:
     for rev in (0,1):
      check();offered+=1;a=(1,c,rev,ab,ak,bb,bk);E=[]
      for y,C in X:
       e=emit(a,C)
       if not inside(e,y):break
       E.append(e)
      else:
       key=(tuple(E),emit(a,Q));M[key]=M.get(key,F())+F(1,32)*gamma_mass(c)*w*z
  atoms=tuple(M.items());assert sum(w for e,w in atoms)<=F(1,4)
  @lru_cache(None)
  def visit(p,j):
   nonlocal states,transitions
   check()
   if state_cap is not None and states>=state_cap:raise ResourceStop()
   states+=1;stop=F(1,2) if p==goal else F()
   A=stop if j==len(ref)else F();B=stop if j!=len(ref)else F();loop=F()
   opts=list(atoms)
   if all(i<len(y)for i,(y,C)in zip(p,X)):
    a=X[0][0][p[0]]
    if all(y[i]==a for i,(y,C)in zip(p,X)):
     opts.append(((((a,),)*len(X),(a,)),F(1,4)*gamma_mass(a)))
   for (E,q),w in opts:
    if any(y[i:i+len(z)]!=z for i,z,(y,C)in zip(p,E,X)):continue
    t=tuple(i+len(z)for i,z in zip(p,E))
    h=-1 if j<0 or ref[j:j+len(q)]!=q else j+len(q)
    transitions+=1
    if (t,h)==(p,j):loop+=w;continue
    a,b=visit(t,h);A+=w*a;B+=w*b
   assert loop<=F(1,2)
   return A/(1-loop),B/(1-loop)
  a,b=visit((0,)*len(X),0)
  assert 0<=a+b<=1
  return dict(status='complete',agree=a,disagree=b,compatible=a+b,conditional_agree=None if a+b==0 else a/(a+b),states=states,transitions=transitions,offered=offered,emission_classes=len(M))
 except ResourceStop:return dict(status='unresolved',states=states,transitions=transitions,offered=offered)

def selftest():
 # Exact tail checks via partial sums + analytic dyadic block.
 for m in range(40):
  assert sum((gamma_mass(k)for k in range(m)),F())+gamma_tail(m)==1
 # One empty training output and same empty query: no alternative output.
 r=posterior([((),((7,),))],((7,),),());assert r['status']=='complete'and r['conditional_agree']==1
 q=posterior([((),((7,),))],((7,8),),());assert 0<q['conditional_agree']<1
 # Independent analytic case: all inputs and target empty, one legal child
 # slice always empty; total slice mass 1/4*gamma(0)=1/8, STOP1/2.
 z=posterior([((),((),))],((),),());assert z['agree']==F(4,7) and z['disagree']==0
 # Fixed literal vs many training-equivalent slice descriptions.
 from nominal_slice import shortest_slices
 X=[(((4,3,2,1,7,8,1),((1,2,3,4),(6,7,8,9)))),(((12,11,10,15,16,17,10),((10,11,12),(14,15,16,17,18))))]
 Q=((21,22,23,24,25),(30,31,32,33,34,35));r=shortest_slices(X,encoding='gamma');Y=execute(r['template'],Q);p=posterior(X,Q,Y)
 assert p['status']=='complete'and 0<p['conditional_agree']<1
 return dict(analytic=str(z['agree']),zero_train_progress=str(q['conditional_agree']),fixture_p=float(p['conditional_agree']),fixture_exact=str(p['conditional_agree']),states=p['states'],transitions=p['transitions'])
if __name__=='__main__':print(selftest())
