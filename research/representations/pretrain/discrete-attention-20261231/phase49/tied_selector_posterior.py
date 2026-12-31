"""Exact full-output discrete version-space inference for fixed learned state graph/grid.

The code-weighted prior is explicitly conditional on the finite retained menu, not
a claim of Bayesian truth or a posterior over architectures. Undefined outputs
have one separate outcome, and are never silently renormalized away.
"""
from collections import defaultdict
from fractions import Fraction as F
from latent_hard_selector import atom_code,emits

def code_weights(A,mode):
 if not A:raise ValueError('empty candidate set')
 z={a:len(atom_code(a)) for a in A}
 if mode=='equal':W={a:1 for a in A}
 elif mode=='min_code':W={a:1 for a,c in z.items() if c==min(z.values())}
 elif mode=='code':
  m=max(z.values());W={a:1<<(8*(m-c))for a,c in z.items()}
 else:raise ValueError(mode)
 return W

def application(I,E,Fs,x):
 """Return fixed slots, menu and actual occurrence anchors; false for undefined path."""
 occ=defaultdict(list);menus={};slots=[(None,t)for t in I];q=0
 def add(key,T,i):
  for k,A in enumerate(T):
   v=key+(k,)
   if v in menus:assert menus[v]==A
   else:menus[v]=A
   j=len(occ[v]);occ[v].append(i);slots.append((v,j))
 for i,w in enumerate(x):
  if w not in E[q]:return None
  r,T=E[q][w];add((q,w),T,i);q=r
 if Fs[q] is None:return None
 add((q,None),Fs[q],len(x))
 return slots,menus,occ

class Posterior:
 def __init__(self,model,x,mode='code'):
  I,E,Fs,grid=model
  self.x=tuple(x);self.data=application(I,E,Fs,self.x)
  self.groups={};self.total={};self.valid=F(0)
  if self.data is None:return
  self.slots,menus,occ=self.data
  self.valid=F(1)
  for v,A in menus.items():
   W=code_weights(A,mode);self.total[v]=sum(W.values());G=defaultdict(int)
   for a,w in W.items():
    z=tuple(emits(a,self.x,i,grid)for i in occ[v])
    if None not in z:G[z]+=w
   self.groups[v]=dict(G);self.valid*=F(sum(G.values()),self.total[v])
 @property
 def undefined(self):return 1-self.valid
 def prefix(self,p):
  """Unconditional P(valid and output begins with p)."""
  if self.data is None or len(p)>len(self.slots):return F(0)
  if not p:return self.valid
  constraints=defaultdict(dict)
  for t,(v,j) in zip(p,self.slots):
   if v is None:
    if t!=j:return F(0)
   else:constraints[v][j]=t
  Z=F(1)
  for v,G in self.groups.items():
   C=constraints[v]
   Z*=F(sum(w for z,w in G.items()if all(z[j]==t for j,t in C.items())),self.total[v])
  return Z
 def stop(self,p):
  return self.prefix(p) if self.data is not None and len(p)==len(self.slots) else F(0)
 def map(self):
  """Return highest-probability valid complete string, and its unconditional mass."""
  if not self.valid:return None,F(0)
  sel={v:min(G,key=lambda z:(-G[z],z))for v,G in self.groups.items()}
  y=tuple(j if v is None else sel[v][j]for v,j in self.slots)
  return y,self.stop(y)
 def robust(self):
  """Unanimous all allowed parameter choices, including applicability."""
  if self.valid!=1:return None
  if any(len(G)!=1 for G in self.groups.values()):return None
  return self.map()[0]

def selftest():
 from selector_onward_transducer import fit
 from itertools import product
 from collections import Counter
 import time
 # Raw input/target pairs only; future/generalization is not used to fit.
 P=[(tuple(x),tuple(y))for x,y in [
  ('a',''),('b',''),('aq','x'),('bq','x'),('aaq','x'),('bbq','x'),
 ]]
 # Independent exact finite-menu test with coupled repeated occurrences, ambiguity,
 # and missing pointer. No source/target fit requisite for mathematical test.
 fam=('p','');grid={fam:(1,0)}
 C=frozenset({(0,'p0'),(1,fam,(0,-1)),(1,fam,(2,'a',0,0)),(1,fam,(1,0))})
 D=frozenset({(0,'x'),(1,fam,(2,'b',2,0))})
 I=('init',);E=[{'a':(0,()),'b':(0,()),'q':(0,(C,D))}];Fs=[()]
 model=(I,E,Fs,grid)
 checks=0
 for n in range(6):
  for x in product('abq',repeat=n):
   for mode in ('equal','min_code','code'):
    post=Posterior(model,x,mode);S,M,O=post.data;keys=list(M)
    W=[code_weights(M[v],mode)for v in keys];Z=1
    for w in W:Z*=sum(w.values())
    A=Counter()
    for cand in product(*(tuple(w)for w in W)):
     a=dict(zip(keys,cand));p=1
     for w,b in zip(W,cand):p*=w[b]
     y=tuple(j if v is None else emits(a[v],x,O[v][j],grid)for v,j in S)
     A[None if None in y else y]+=p
    assert post.undefined==F(A[None],Z)
    V={y:p for y,p in A.items()if y is not None}
    y,p=post.map()
    assert (y,p)==((min(V,key=lambda y:(-V[y],y)),F(max(V.values()),Z))if V else(None,F(0)))
    assert post.robust()==(next(iter(V))if len(V)==1 and not A[None]else None)
    for y in V:
     for i in range(len(y)+1):
      t=y[:i];assert post.prefix(t)==F(sum(p for z,p in V.items()if z[:i]==t),Z);checks+=1
     assert post.stop(y)==F(V[y],Z)
 # Existing learner returns full version sets (not all structural hypotheses).
 def target(x):
  y=[];s=0
  for i,w in enumerate(x):
   if w=='b':s^=1
   elif w=='q':
    if s:y.extend(('role1','p'+str(i),'extra'))
    else:y.extend(('role0','p'+str(max(j for j in range(i)if x[j]=='a'))))
  return tuple(y)
 A=[(x,target(x))for n in range(4)for z in product(('a','b','q'),repeat=n)for x in [('a',)+z]]
 model,r=fit(A,30,True,retain_versions=True);assert all(Posterior(model,x).stop(y)==1 for x,y in A)
 x=tuple('abbqbbabqbq');answer={}
 for m in ('equal','code','min_code'):
  p=Posterior(model,x,m);y,w=p.map()
  answer[m]=dict(map_correct=y==target(x),map_mass=str(w),undefined=str(p.undefined),robust=p.robust()==target(x),true_mass=str(p.stop(target(x))))
 return dict(prefix_checks=checks,learned_wire=r['wire'],unseen=answer)
if __name__=='__main__':
 import json;print(json.dumps(selftest()))
