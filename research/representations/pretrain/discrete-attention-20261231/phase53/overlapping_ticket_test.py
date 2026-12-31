from overlapping_ticket_block import *
from random import Random
def alloc(n,t):
 if n==1:yield (t,);return
 for k in range(t+1):
  for x in alloc(n-1,t-k):yield (k,)+x
r=Random(33);N=0;nonopt=0;worst=F(1)
for m in range(1,6):
 for T in range(7):
  for _ in range(30):
   R=[(F(r.randrange(1,8)),tuple(F(r.randrange(7))for j in range(m)),r.randrange(1,4))for i in range(r.randrange(1,6))]
   x,q,u,_=greedy(R,T);o=max(objective(R,y)for y in alloc(m,T))
   assert q<=o<=u
   if q!=o:nonopt+=1
   # α = 1-(1-1/T)^T exact; log q >= α log optimum
   if T:
    a=F(1)-F(T-1,T)**T
    import math;assert math.log(q.numerator)-math.log(q.denominator)+1e-10>=float(a)*(math.log(o.numerator)-math.log(o.denominator))
   N+=1
print({'exact_controls':N,'greedy_nonoptimal':nonopt})

# Independent branch-and-bound oracle including zero search time.
r=Random(4);N=0;st=time.perf_counter()
for T in range(6):
 for m in range(1,6):
  for _ in range(12):
   R=[(F(r.randrange(1,8)),tuple(F(r.randrange(7))for j in range(m)),r.randrange(1,5))for i in range(r.randrange(1,6))]
   x,q,u,z=exact_allocate(R,T);o=max(objective(R,y)for y in alloc(m,T))
   assert q==o==u
   _,a,b,_=exact_allocate(R,T,0)
   assert a<=o<=b;N+=1
print({'branch_bound_controls':N,'seconds':time.perf_counter()-st})
