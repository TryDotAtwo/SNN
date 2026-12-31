from phase120_tied_rows import Ledger,F
from grouped_binary_rows import peak,qlower
from itertools import product
# Necessary cross-check of fast monotone-default pooled peak vs independent
# arbitrary-default exact sweep; integer endpoints plus uncertainty.
n=0
for values in product(((0,0,0,0),(1,2,3,5),(2,3,1,2),(0,1,4,4)),repeat=3):
 rows={d:tuple(map(F,v))for d,v in enumerate(values,2)};L=Ledger(rows)
 for a in range(2,5):
  for b in range(a,5):
   R=[(F(1,d),*rows[d])for d in range(a,b+1)];h=L.peak(a,b);q=peak(R)
   # Flat no-count region can choose different equally valid h.
   x=qlower(R,h,32);y=qlower(R,q,32)
   assert x is not None and y is not None and abs(x-y)<=F(1,2**20),(R,h,q,x,y)
   # Fast precomputed directed bound encloses independently evaluated robust objective.
   low=L.q(a,b,h,False);high=L.q(a,b,h,True);z0=qlower(R,h,32);z1=qlower(R,h,32,True)
   assert low<=z1 and z0<=high,(R,h,low,high,z0,z1);n+=1
print('General vs monotone grouped peak/interval controls',n)
