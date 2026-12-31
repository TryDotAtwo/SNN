"""Resource-derived fixed-ticket exact integer inference with certified MAP
or probability error for proper compositional chart. Source-only controls.
"""
from fractions import Fraction as F
from collections import defaultdict
from math import isqrt
from binary_composition_learning import layer_dag,normalize
from integer_composition_chart import IntegerRules

def structural(E,V,L):
 W=defaultdict(int);Split=defaultdict(list)
 for u,v,a in E:W[u,v]+=1
 for k in range(2,L+1):
  for i in range(L-k+1):
   j=i+k
   for m in range(i+1,j):
    for u in V[i]:
     for v in V[j]:
      for w in V[m]:
       z=W.get((u,w),0)*W.get((w,v),0)
       if z:W[u,v]+=z;Split[u,v].append((w,z))
 return W,Split

def round_tickets(z,D):
 total=sum(z)
 if total<=0 or D<=0:raise ValueError('proper positive mass')
 Q=[divmod(x*D,total)for x in z];t=[a for a,b in Q];left=D-sum(t)
 for i in sorted(range(len(t)),key=lambda i:(-Q[i][1],i))[:left]:t[i]+=1
 err=F(sum(abs(a*total-x*D)for a,x in zip(t,z)),2*D*total)
 assert sum(t)==D and min(t)>=0
 return tuple(t),err

def approx(M,e,s,t,*,wordbits=64,goal='map',tol=None,allow_exact=True):
 L,E,V=layer_dag(e,s,t);I=IntegerRules(M);C=I.C
 if L is None or L==0:return M.base,dict(route='base',error=F(0),exact_map=True)
 W,Split=structural(E,V,L);Wmax=max(W.values());lim=(1<<wordbits)-1
 # Named integer contract: per-split QD² mass, weighted by structural
 # path/tree counts. Largest-remainder multiplication by D and dyadic
 # leaf scaling also charged. Need Q Wmax D³ <= word max in this simple
 # uint-word route (not just final probability denominator).
 cap=lim//(I.Q*Wmax)
 if cap<1:K=0
 else:
  # largest dyadic D whose cubic cost fits; integer comparison, not fp.
  k=max(0,(cap.bit_length()-1)//3);K=1<<k
  assert K**3<=cap and (K*2)**3>cap
 if K==0:
  if allow_exact:p,r=I.law(e,s,t);return p,dict(route='exact fallback: word',error=F(0),exact_map=True,details=r)
  return M.base,dict(route='unresolved word',error=F(1),exact_map=False)
 D=K;V0=defaultdict(lambda:[0]*C);T={};Err={};work=0
 for u,v,l in E:
  if 0<=l<C:V0[u,v][l]+=I.Q
  else:
   for j,b in enumerate(I.B):V0[u,v][j]+=b*I.G
 for q,z in V0.items():T[q],Err[q]=round_tickets(z,D)
 for k in range(2,L+1):
  for i in range(L-k+1):
   j=i+k
   for u in V[i]:
    for v in V[j]:
     if (u,v) not in Split:continue
     acc=[0]*C;err=F(0)
     for w,z in Split[u,v]:
      a=T[u,w];b=T[w,v];tmp=[0]*C;I.add_product(tmp,a,b)
      for q,m in enumerate(tmp):acc[q]+=z*m
      ea=Err[u,w];eb=Err[w,v];err+=F(z,W[u,v])*(ea+eb-ea*eb);work+=C+len(I.spike)+C*len(I.dense)
     assert sum(acc)==W[u,v]*I.Q*D*D
     T[u,v],r=round_tickets(acc,D);Err[u,v]=min(F(1),err+r)
 p=tuple(F(x,D)for x in T[s,t]);err=Err[s,t];q=sorted(p,reverse=True);margin=q[0]-q[1]if C>1 else F(1);exact_map=bool(margin>2*err or err==0)
 if goal not in ('map','distribution')or goal=='distribution'and (tol is None or F(tol)<0):raise ValueError('goal')
 ok=exact_map if goal=='map'else err<=F(tol)
 if not ok and allow_exact:
  x,z=I.law(e,s,t);return x,dict(route='exact fallback: uncertain',error=F(0),exact_map=True,proposed_error=err,proposed_D=D,details=z)
 return p,dict(route='ticket certified'if ok else'unresolved ticket',error=err,exact_map=exact_map,D=D,max_structural_mass=Wmax,wordbits=wordbits,word_guard_scope="probability/rounding kernel only; exact TV certificates use wider arithmetic",named_work=work,margin=margin)

def control():
 from random import Random
 from binary_composition_learning import Model,normalize
 r=Random(17);S=(b'a',b'b',b'c');M=Model(S,normalize((2,3,5)),{(0,1):(0,2,(2,3)),(1,2):(1,3,(1,3,4)),(2,0):(0,2,(0,1))});I=IntegerRules(M);N=cert=0;fallback=0
 for n in range(3,9):
  for _ in range(8):
   E=[]
   for j in range(n-1):
    E.append((j,j+1,r.randrange(-1,3)))
    if j+2<n and r.randrange(2):E.append((j,j+2,r.randrange(-1,3)))
   x,_=I.law(E,0,n-1)
   for b in (16,32,64):
    y,z=approx(M,E,0,n-1,wordbits=b,allow_exact=False);tv=sum(abs(a-b)for a,b in zip(x,y))/2;assert tv<=z['error']
    if z['exact_map']:assert max(range(len(x)),key=lambda i:x[i])==max(range(len(y)),key=lambda i:y[i]);cert+=1
    N+=1
   y,z=approx(M,E,0,n-1,wordbits=16,goal='distribution',tol=F(0));assert x==y;fallback+=z['route'].startswith('exact fallback')
 print(dict(status='PASS',bounded_controls=N,certified_MAP=cert,exact_fallback=fallback,scope='constructed only, no benchmark rerun'))
if __name__=='__main__':control()
