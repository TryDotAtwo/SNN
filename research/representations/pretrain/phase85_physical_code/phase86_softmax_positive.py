"""Constructive positive-integer approximation of bounded rational dot attention.
No dataset; finite domain, explicit rational tolerance, no efficiency claim."""
from fractions import Fraction as F
from math import factorial,lcm
from itertools import product
from raw_lexical_odds import put
def expbounds(x,rel):
 x=F(x);rel=F(rel);assert rel>0
 if x<0:
  l,h=expbounds(-x,rel);return 1/h,1/l
 t=F(1);s=t;m=0
 while True:
  # after degree m, ratio of successive tail terms <=x/(m+2).
  if m+2>x:
   tail=t*x/(m+1)/(1-x/(m+2))
   if tail<=rel*s:return s,s+tail
  m+=1;t=t*x/m;s+=t
def multi(d,m):
 if d==0:yield ();return
 for a in range(m+1):
  for b in multi(d-1,m-a):yield (a,)+b
def mon(v,a):
 p=F(1)
 for x,k in zip(v,a):p*=x**k
 return p
def wireint(n):
 assert n>=0
 b=n.to_bytes(max(1,(n.bit_length()+7)//8),'little');return put(len(b))+b
def approximate(Q,K,tau,eps):
 Q=tuple(tuple(map(F,q))for q in Q);K=tuple(tuple(map(F,k))for k in K);tau=F(tau);eps=F(eps)
 d=len(Q[0]);assert tau>0 and 0<eps<1 and all(len(x)==d for x in Q+K)
 a=tuple(max(F(0),-min(q[j]for q in Q))for j in range(d));b=tuple(max(F(0),-min(k[j]for k in K))for j in range(d))
 X=tuple(tuple(q[j]+a[j]for j in range(d))for q in Q);Y=tuple(tuple(k[j]+b[j]for j in range(d))for k in K)
 theta=max(sum(x*y for x,y in zip(q,k))/tau for q in X for k in Y)
 # Split error by equal multiplicative contraction: each >=1-eps/2 suffices combined >=1-eps.
 e=eps/2;m=0;t=theta
 while t>e:m+=1;t=t*theta/(m+1)
 # column gauge exact positive rational lower exp(-a·Y/tau)
 c=tuple(expbounds(-sum(x*y for x,y in zip(a,k))/tau,e)[0]for k in Y)
 A=[];B=[];alphas=list(multi(d,m))
 for alpha in alphas:
  j=sum(alpha);den=F(tau**j)
  for k in alpha:den*=factorial(k)
  A.append(tuple(mon(q,alpha)for q in X));B.append(tuple(c[i]*mon(k,alpha)/den for i,k in enumerate(Y)))
 # Scale each rational lane to an integer then one global common scale.
 products=[];AA=[];BB=[]
 for u,v in zip(A,B):
  x=lcm(*(w.denominator for w in u));y=lcm(*(w.denominator for w in v))
  AA.append(tuple(int(z*x)for z in u));BB.append(tuple(int(z*y)for z in v));products.append(x*y)
 scale=lcm(*products)
 for j in range(len(AA)):BB[j]=tuple(z*(scale//products[j])for z in BB[j])
 # alpha all-zero is first. Split its integer positive constant term as reserve+column lane.
 assert alphas[0]==(0,)*d and set(AA[0])=={1} and min(BB[0])>=1
 BB[0]=tuple(z-1 for z in BB[0])
 W=tuple(tuple(1+sum(u[i]*v[j]for u,v in zip(AA,BB))for j in range(len(K)))for i in range(len(Q)))
 # Actual binary rectangle expansion, same weighted integer kernel; compact identical rectangles.
 rect={}
 for u,v in zip(AA,BB):
  for r in range(max(u).bit_length()):
   a=tuple(i for i,x in enumerate(u)if x>>r&1)
   if not a:continue
   for s in range(max(v).bit_length()):
    b=tuple(j for j,x in enumerate(v)if x>>s&1)
    if b:rect[(a,b)]=rect.get((a,b),0)+(1<<(r+s))
 assert all(W[i][j]==1+sum(t for (a,b),t in rect.items()if i in a and j in b)for i in range(len(Q))for j in range(len(K)))
 cp=b'PAX1'+put(len(Q))+put(len(K))+put(len(AA))+b''.join(wireint(n)for u,v in zip(AA,BB)for n in u+v)
 return W,{'degree':m,'theta':str(theta),'lanes':len(AA),'physical_table_bytes':len(cp),'scale_bits':scale.bit_length(),'rectangle_count':len(rect),'max_rectangle_ticket_bits':max(rect.values(),default=0).bit_length(),'eps':str(eps)},cp
def control():
 n=0;out=[]
 cases=[([[-1,0],[0,1],[1,-1]],[[-1,1],[0,0],[1,-1]],F(2),F(1,8)),
        ([[0],[1],[2]],[[-1],[1],[2]],F(1),F(1,16)),
        ([[F(-1,2),F(1,3)],[F(1,2),F(-1,3)]],[[F(1,3),F(1,2)],[F(-1,3),F(-1,2)],[0,0]],F(1),F(1,64))]
 for Q,K,tau,eps in cases:
  W,s,cp=approximate(Q,K,tau,eps);d=len(Q[0]);e=F(eps,128)
  for i,q in enumerate(Q):
   P=[expbounds(sum(F(x)*F(y)for x,y in zip(q,k))/tau,e)for k in K]
   for H in product(range(3),repeat=len(K)):
    if not sum(H):continue
    l=sum(h*p[0]for h,p in zip(H,P));u=sum(h*p[1]for h,p in zip(H,P));z=sum(h*x for h,x in zip(H,W[i]))
    for j,h in enumerate(H):
     if not h:continue
     p=F(h*W[i][j],z);lo=H[j]*P[j][0]/u;hi=H[j]*P[j][1]/l
     # Weight approximation >=(1-eps), <=1 after row gauge.
     assert p>=(1-eps)*hi and p<=lo/(1-eps),(s,H,p,lo,hi)
     n+=1
  out.append(s)
 return {'status':'PASS','exact_normalized_enclosures':n,'cases':out}
if __name__=='__main__':
 import json,time
 t=time.monotonic();r=control();r['seconds']=time.monotonic()-t;print(json.dumps(r))
