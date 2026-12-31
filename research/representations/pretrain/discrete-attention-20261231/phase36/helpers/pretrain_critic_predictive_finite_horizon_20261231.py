"""Exact bounded-horizon predictive dominance: reusable dual ray hull
or direct signed/ratio DFS with honest budget fallback.
Rational nonnegative proper labeled Markov kernels. No corpus."""
from fractions import Fraction as F
from itertools import combinations,product
from math import prod
from pretrain_critic_predictive_convex_hull import lin_solution

class Limit(Exception):pass
def check(T):
 n=len(T);Y=len(T[0]);assert n>0 and Y>0
 assert all(len(r)==Y and all(len(v)==n for v in r)and
            all(x>=0 for v in r for x in v)and sum(x for v in r for x in v)==1 for r in T)

def Tcol(T,y,v):
 return tuple(sum(x*z for x,z in zip(r[y],v))for r in T)
def rowT(T,y,p):
 return tuple(sum(p[i]*T[i][y][j]for i in range(len(T)))for j in range(len(T)))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def norm(v):
 z=sum(v);return tuple(F(x)/z for x in v)if z else None

class Budget:
 def __init__(self,max_columns=None,max_support_tests=None):
  self.mc=max_columns;self.ms=max_support_tests;self.columns=0;self.tests=0
 def column(self):
  if self.mc is not None and self.columns>=self.mc:raise Limit("column budget")
  self.columns+=1
 def support(self):
  if self.ms is not None and self.tests>=self.ms:raise Limit("support budget")
  self.tests+=1

def contained(v,V,B):
 # v,V normalized nonnegative rays; constant first coordinate for affine
 # decomposition. Independent supports suffice (Caratheodory).
 q=(F(1),)+tuple(v);W=tuple((F(1),)+tuple(x)for x in V)
 d=len(v) # affine dim <=d-1 via sum coordinates=1
 for k in range(1,min(d,len(W))+1):
  for I in combinations(range(len(W)),k):
   B.support();a=lin_solution([W[i]for i in I],q)
   if a is not None and min(a)>=0:return True
 return False

def hull(T,H,*,max_columns=None,max_support_tests=None):
 """Exact convex hull of normalized nonzero likelihood columns at length H.
 Reuse across any asked initial p,q. If capped, last complete level only;
 NOT a bound on deeper requested horizon without further certificate."""
 check(T);assert isinstance(H,int)and H>=0
 n=len(T);Y=len(T[0]);B=Budget(max_columns,max_support_tests)
 V={tuple([F(1,n)]*n):()};level=0;counts=[1]
 try:
  for h in range(1,H+1):
   C={}
   for v,w in V.items():
    for y in range(Y):
     B.column();a=norm(Tcol(T,y,v))
     if a is not None:
      z=(y,)+w
      if a not in C or z<C[a]:C[a]=z
   assert C
   # Each vertex has an actual witness. Remove interior points; exact
   # simultaneous non-vertex test on complete set.
   W=tuple(sorted(C));N={}
   for i,v in enumerate(W):
    if not contained(v,W[:i]+W[i+1:],B):N[v]=C[v]
   assert N
   V=N;level=h;counts.append(len(V))
  status="exact"
 except Limit as e:status="unresolved"
 return dict(status=status,H=H,complete_level=level,rays=V,counts=counts,columns=B.columns,support_tests=B.tests)

def ratio_hull(out,p,q):
 assert out['status']=="exact"
 z=[(dot(q,v)/dot(p,v),w)for v,w in out['rays'].items()if dot(p,v)>0]
 assert z
 return min(z)

def sign_DFS(T,p,q,lam,H,max_nodes=None):
 """All-prefix dominance decision for fixed rational λ. A nonnegative
 signed row makes every future suffix nonnegative. Positive-scale
 normalized signed memo (remaining depth) exact. Capped is unresolved."""
 check(T);r=tuple(x-lam*y for x,y in zip(q,p));seen=set();n=0;prune=0;memo=0
 def f(r,k,w):
  nonlocal n,prune,memo
  if max_nodes is not None and n>=max_nodes:raise Limit("node budget")
  n+=1
  if sum(r)<0:return w
  if min(r)>=0 or not k:prune+=1;return None
  z=sum(abs(x)for x in r);key=(k,tuple(x/z for x in r))
  if key in seen:memo+=1;return None
  # All symbols exogenous; visit lower immediate signed mass first.
  R=sorted((sum(a:=rowT(T,y,r)),y,a)for y in range(len(T[0])))
  for _,y,a in R:
   z=f(a,k-1,w+(y,))
   if z is not None:return z
  seen.add(key);return None
 try:
  w=f(r,H,())
  return dict(status="violation"if w is not None else "certified",witness=w,nodes=n,prunes=prune,memo=memo)
 except Limit:return dict(status="unresolved",nodes=n,prunes=prune,memo=memo)

def lower(p,q):
 # Safe all-future ratio lower, ignore exact-zero P coords.
 return min(q[i]/x for i,x in enumerate(p)if x>0)

def direct_ratio(T,p,q,H,max_nodes=None):
 """Exact finite min ratio or [lower,upper] on cap, including all
 shorter prefixes (equivalent by proper suffix marginalization)."""
 check(T);assert H>=0 and sum(p)==sum(q)==1 and min(p)>=0 and min(q)>=0
 best=F(1);witness=();n=0;pr=0
 # Prioritize low bound branch (safe work order only).
 todo=[(lower(p,q),p,q,H,())]
 while todo:
  if max_nodes is not None and n>=max_nodes:break
  todo.sort(key=lambda z:(-z[0],-len(z[4]),z[4]))
  lo,p0,q0,k,w=todo.pop();n+=1
  if lo>=best:pr+=1;continue
  v=sum(q0)/sum(p0)
  if v<best:best=v;witness=w
  if not k:continue
  for y in range(len(T[0])):
   p1=rowT(T,y,p0)
   if not sum(p1):continue
   q1=rowT(T,y,q0);l=lower(p1,q1)
   if l<best:todo.append((l,p1,q1,k-1,w+(y,)))
   else:pr+=1
 lo=min([best]+[z[0]for z in todo])
 return dict(status="exact"if lo==best else "bounded",lower=lo,upper=best,witness=witness,
             nodes=n,prunes=pr,unresolved_nodes=len(todo))

def ticket_maximin(H,p,D,kmax=None):
 """Exact finite ticket menu over declared positive state supports; hull
 compiled once. Reference enumerates; code/candidate time separate."""
 assert H['status']=="exact"
 m=len(p);kmax=min(m,D,m if kmax is None else kmax);best=None;checks=0
 for k in range(1,kmax+1):
  for S in combinations(range(m),k):
   for b in combinations(range(1,D),k-1):
    z=(0,)+b+(D,);t=[0]*m
    for i,a,c in zip(S,z,z[1:]):t[i]=c-a
    q=tuple(F(x,D)for x in t);score,w=ratio_hull(H,p,q);v=(score,tuple(t))
    if best is None or v>best[:2]:best=(score,tuple(t),w)
    checks+=1
 return dict(score=best[0],tickets=best[1],witness=best[2],candidates=checks)

def test():
 # One nontrivial two-state iid-mixture control: successive T diagonal,
 # dual cone rays form interval, extreme words have actual witnesses.
 T=(((F(1,4),F(0)),(F(3,4),F(0))),((F(0),F(3,4)),(F(0),F(1,4))))
 p=(F(1,3),F(2,3));checks=0;res=[]
 for h in range(1,9):
  H=hull(T,h);assert H['status']=="exact"and len(H['rays'])==2
  for t in range(5):
   q=(F(t,4),F(4-t,4));z,w=ratio_hull(H,p,q)
   direct=min((dot(q,v)/dot(p,v),u)
       for u in product(range(2),repeat=h)
       for v in [word_col(T,u)])
   assert z==direct[0]
   r=direct_ratio(T,p,q,h);assert r['status']=="exact"and r['upper']==z
   assert sign_DFS(T,p,q,z,h)['status']=="certified"
   if z<1:assert sign_DFS(T,p,q,(z+1)/2,h)['status']=="violation"
   b=direct_ratio(T,p,q,h,max_nodes=1);assert b['lower']<=z<=b['upper'];checks+=5
  a=ticket_maximin(H,p,4)
  res.append(dict(h=h,exact_rays=len(H['rays']),columns=H['columns'],support_tests=H['support_tests'],
    candidates=a['candidates'],tickets=a['tickets'],factor=str(a['score']),componentwise=str(lower(p,tuple(F(x,4)for x in a['tickets'])))))
 assert hull(T,5,max_columns=1)['status']=="unresolved"
 assert sign_DFS(T,p,(F(1,4),F(3,4)),F(1),5,max_nodes=0)['status']=="unresolved"
 print(dict(checks=checks,results=res))
def word_col(T,w):
 v=(F(1),)*len(T)
 for y in reversed(w):v=Tcol(T,y,v)
 return v
if __name__=="__main__":test()
